import logging
import uuid
from typing import Optional

import nibabel as nib
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.core.config import TMP_DIR
from app.models.tumor_segmentation import service
from app.schemas.tumor_segmentation import (
    SampleRequest,
    SegmentRequest,
    SegmentResponse,
    SliceResponse,
    VolumeInfo,
    VoxelCounts,
)
from app.utils.errors import ValidationError, log_and_sanitize
from app.utils.nifti import array_to_png_base64, label_array_to_png_base64, validate_nifti_size
from app.utils.uploads import UploadTooLargeError, nifti_suffix, save_upload_to_tmp
from app.utils.volume_store import StoreCapacityError, volume_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tumor-segmentation", tags=["tumor-segmentation"])


def _build_volume_entry(flair_path, t1ce_path, t1_path, t2_path, seg_path) -> dict:
    # mmap=False: get_fdata() below must return real owned arrays, not
    # memmaps into these files — the caller unlinks them right after this
    # returns, and the entry's arrays are kept in volume_store long after.
    paths = {"flair": flair_path, "t1ce": t1ce_path, "t1": t1_path, "t2": t2_path}
    images = {name: nib.load(str(path), mmap=False) for name, path in paths.items()}
    for image in images.values():
        validate_nifti_size(image)
    reference = images["t1ce"]
    if len(reference.shape) != 3:
        raise ValidationError("All BraTS modalities must be 3D NIfTI volumes")
    for name, image in images.items():
        if len(image.shape) != 3 or image.shape != reference.shape or not np.allclose(image.affine, reference.affine):
            raise ValidationError(f"{name} must match T1ce shape and affine")
    if seg_path:
        label_image = nib.load(str(seg_path), mmap=False)
        validate_nifti_size(label_image)
        if len(label_image.shape) != 3 or label_image.shape != reference.shape or not np.allclose(label_image.affine, reference.affine):
            raise ValidationError("seg must match T1ce shape and affine")

    image_tensor = service.preprocess_image(flair_path, t1ce_path, t1_path, t2_path)
    t1ce_raw = reference.get_fdata(dtype=np.float32)
    label_raw = label_image.get_fdata(dtype=np.float32) if seg_path else None
    return {
        "image_tensor": image_tensor,
        "t1ce_raw": t1ce_raw,
        "label_raw": label_raw,
        "affine": reference.affine,
        "pred": None,
        "voxel_counts": None,
    }


@router.post("/volume", response_model=VolumeInfo, summary="Upload the 4 BraTS modalities")
def upload_volume(
    flair: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t1: UploadFile = File(...),
    t2: UploadFile = File(...),
    seg: Optional[UploadFile] = File(None, description="Optional ground-truth segmentation for comparison"),
):
    """Upload FLAIR, T1ce, T1, T2 (and optionally a ground-truth segmentation) NIfTI files."""
    paths = {}
    try:
        paths["flair"] = save_upload_to_tmp(flair, nifti_suffix(flair.filename or "flair.nii.gz"))
        paths["t1ce"] = save_upload_to_tmp(t1ce, nifti_suffix(t1ce.filename or "t1ce.nii.gz"))
        paths["t1"] = save_upload_to_tmp(t1, nifti_suffix(t1.filename or "t1.nii.gz"))
        paths["t2"] = save_upload_to_tmp(t2, nifti_suffix(t2.filename or "t2.nii.gz"))
        paths["seg"] = save_upload_to_tmp(seg, nifti_suffix(seg.filename or "seg.nii.gz")) if seg else None

        entry = _build_volume_entry(paths["flair"], paths["t1ce"], paths["t1"], paths["t2"], paths["seg"])
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=log_and_sanitize(exc, "Could not read NIfTI files: invalid or corrupted file"),
        ) from exc
    finally:
        # Each temp file is cleaned up independently — one failing unlink
        # (e.g. a still-open handle on some filesystems) must not skip the
        # rest and strand them in TMP_DIR.
        for p in paths.values():
            if p:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Failed to remove temp upload %s", p)

    try:
        volume_id = volume_store.put(entry)
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    return VolumeInfo(volume_id=volume_id, shape=list(entry["t1ce_raw"].shape), num_slices=entry["t1ce_raw"].shape[-1])


@router.post("/sample", response_model=VolumeInfo, summary="Load a bundled BraTS sample case")
def load_sample(req: SampleRequest):
    try:
        paths = service.sample_case_paths(req.case)
        entry = _build_volume_entry(paths["flair"], paths["t1ce"], paths["t1"], paths["t2"], paths["seg"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=log_and_sanitize(exc, "Could not read bundled NIfTI files: invalid or corrupted file"),
        ) from exc

    try:
        volume_id = volume_store.put(entry)
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    return VolumeInfo(volume_id=volume_id, shape=list(entry["t1ce_raw"].shape), num_slices=entry["t1ce_raw"].shape[-1])


@router.post(
    "/segment",
    response_model=SegmentResponse,
    summary="Run SwinUNETR segmentation (slow: several minutes on CPU, no GPU)",
)
def segment(req: SegmentRequest):
    entry = volume_store.get(req.volume_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Volume not found or expired, re-upload it")

    # Fail fast if the prediction alone could never fit the cache, instead
    # of discovering that only after several minutes of CPU inference: the
    # label map is int8 at the same voxel count as t1ce_raw (float32), i.e.
    # 1 byte/voxel.
    estimated_pred_bytes = int(entry["t1ce_raw"].size)
    if volume_store.max_bytes is not None and estimated_pred_bytes > volume_store.max_bytes:
        raise HTTPException(
            status_code=507,
            detail="Segmentation result would exceed the in-memory volume cache limit on its own",
        )

    try:
        result = service.segment(entry["image_tensor"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    updated_entry = {
        **entry,
        "pred": result["label_map"],
        "voxel_counts": result["voxel_counts"],
    }
    try:
        updated = volume_store.update(req.volume_id, updated_entry)
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Volume expired while segmentation was running, re-upload it")

    return SegmentResponse(
        volume_id=req.volume_id,
        num_slices=entry["t1ce_raw"].shape[-1],
        voxel_counts=VoxelCounts(**result["voxel_counts"]),
    )


@router.get("/slice", response_model=SliceResponse, summary="Get a rendered slice (anatomy + label + prediction)")
def get_slice_view(volume_id: str, index: int):
    entry = volume_store.get(volume_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Volume not found or expired, re-upload it")

    max_index = entry["t1ce_raw"].shape[-1] - 1
    if index < 0 or index > max_index:
        raise HTTPException(status_code=400, detail=f"index out of range (0..{max_index})")

    t1ce_png = array_to_png_base64(entry["t1ce_raw"][:, :, index], cmap="gray", normalize=True)
    label_png = (
        label_array_to_png_base64(entry["label_raw"][:, :, index]) if entry["label_raw"] is not None else None
    )
    pred_png = label_array_to_png_base64(entry["pred"][:, :, index]) if entry["pred"] is not None else None

    return SliceResponse(t1ce_png=t1ce_png, label_png=label_png, pred_png=pred_png)


@router.get("/download", summary="Download the predicted segmentation mask (.nii.gz)")
def download_mask(volume_id: str):
    entry = volume_store.get(volume_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Volume not found or expired, re-upload it")
    if entry["pred"] is None:
        raise HTTPException(status_code=400, detail="Run segmentation first")

    # Built fresh from the in-memory prediction on every request (cheap —
    # unlike downgrader's resample, there's no expensive work to redo), so
    # unlinking the temp file right after serving is safe: nothing shared
    # gets consumed, repeat downloads just rebuild it again.
    mask_image = nib.Nifti1Image(entry["pred"], affine=entry["affine"])
    out_path = TMP_DIR / f"{uuid.uuid4().hex}.nii.gz"
    nib.save(mask_image, str(out_path))
    return FileResponse(
        path=out_path,
        filename="segmentation_mask.nii.gz",
        media_type="application/gzip",
        background=BackgroundTask(out_path.unlink, missing_ok=True),
    )
