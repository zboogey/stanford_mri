from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.tumor_segmentation import service
from app.schemas.tumor_segmentation import (
    SampleRequest,
    SegmentRequest,
    SegmentResponse,
    SliceResponse,
    VolumeInfo,
    VoxelCounts,
)
from app.utils.nifti import array_to_png_base64, label_array_to_png_base64, load_nifti
from app.utils.uploads import nifti_suffix, save_upload_to_tmp
from app.utils.volume_store import volume_store

router = APIRouter(prefix="/api/tumor-segmentation", tags=["tumor-segmentation"])


def _build_volume_entry(flair_path, t1ce_path, t1_path, t2_path, seg_path) -> dict:
    image_tensor = service.preprocess_image(flair_path, t1ce_path, t1_path, t2_path)
    t1ce_raw = load_nifti(t1ce_path)
    label_raw = load_nifti(seg_path) if seg_path else None
    return {
        "image_tensor": image_tensor,
        "t1ce_raw": t1ce_raw,
        "label_raw": label_raw,
        "pred": None,
        "voxel_counts": None,
    }


@router.post("/volume", response_model=VolumeInfo, summary="Upload the 4 BraTS modalities")
async def upload_volume(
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
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read NIfTI files: {exc}") from exc
    finally:
        for p in paths.values():
            if p:
                p.unlink(missing_ok=True)

    volume_id = volume_store.put(entry)
    return VolumeInfo(volume_id=volume_id, shape=list(entry["t1ce_raw"].shape), num_slices=entry["t1ce_raw"].shape[-1])


@router.post("/sample", response_model=VolumeInfo, summary="Load a bundled BraTS sample case")
def load_sample(req: SampleRequest):
    try:
        paths = service.sample_case_paths(req.case)
        entry = _build_volume_entry(paths["flair"], paths["t1ce"], paths["t1"], paths["t2"], paths["seg"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    volume_id = volume_store.put(entry)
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

    try:
        result = service.segment(entry["image_tensor"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    entry["pred"] = result["label_map"]
    entry["voxel_counts"] = result["voxel_counts"]
    volume_store.update(req.volume_id, entry)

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
