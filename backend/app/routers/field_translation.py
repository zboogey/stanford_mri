from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.field_translation import service
from app.schemas.field_translation import (
    CheckpointInfo,
    TranslateRequest,
    TranslateResponse,
    TranslationStats,
    VolumeInfo,
)
from app.utils.errors import log_and_sanitize
from app.utils.nifti import array_to_png_base64, get_slice, load_nifti, num_slices
from app.utils.uploads import UploadTooLargeError, nifti_suffix, save_upload_to_tmp
from app.utils.volume_store import StoreCapacityError, volume_store

router = APIRouter(prefix="/api/field-translation", tags=["field-translation"])


@router.get("/checkpoints", response_model=List[CheckpointInfo], summary="List available checkpoints")
def list_checkpoints():
    """List field-translation checkpoints bundled with the service.

    `placeholder: true` means the checkpoint file failed to parse (e.g.
    corrupted/truncated in transfer) and inference for it falls back to
    randomly-initialized weights — see `checkpoint_status` on `/translate`
    for the authoritative per-request outcome.
    """
    return service.list_checkpoints()


@router.post("/volume", response_model=VolumeInfo, summary="Upload a NIfTI volume")
def upload_volume(file: UploadFile = File(...)):
    """Upload a `.nii`/`.nii.gz` volume. Returns a `volume_id` to use with `/translate`."""
    try:
        path = save_upload_to_tmp(file, nifti_suffix(file.filename or "upload.nii"))
        volume = load_nifti(path)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=log_and_sanitize(exc, "Could not read NIfTI file: invalid or corrupted file"),
        ) from exc
    finally:
        if "path" in locals():
            path.unlink(missing_ok=True)

    if volume.ndim not in (2, 3):
        raise HTTPException(status_code=400, detail="Only 2D or 3D NIfTI volumes are supported")

    try:
        volume_id = volume_store.put(volume)
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    return VolumeInfo(volume_id=volume_id, shape=list(volume.shape), num_slices=num_slices(volume))


@router.post("/demo-volume", response_model=VolumeInfo, summary="Generate a synthetic demo brain slice")
def generate_demo_volume():
    """Generate the synthetic 256x256 brain phantom used for demoing without an upload."""
    volume = service.generate_synthetic_brain_slice()
    try:
        volume_id = volume_store.put(volume)
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    return VolumeInfo(volume_id=volume_id, shape=list(volume.shape), num_slices=1)


@router.post("/translate", response_model=TranslateResponse, summary="Translate a slice between field strengths")
def translate(req: TranslateRequest):
    """Translate a single axial slice from `field_in` to `field_out` using the given checkpoint."""
    volume = volume_store.get(req.volume_id)
    if volume is None:
        raise HTTPException(status_code=404, detail="Volume not found or expired, re-upload it")

    if req.slice_index >= num_slices(volume):
        raise HTTPException(status_code=400, detail=f"slice_index out of range (0..{num_slices(volume) - 1})")

    try:
        result = service.translate_slice(
            get_slice(volume, req.slice_index),
            field_in=req.field_in,
            field_out=req.field_out,
            checkpoint_name=req.checkpoint,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return TranslateResponse(
        input_png=array_to_png_base64(result["input"], cmap="gray", normalize=False),
        output_png=array_to_png_base64(result["output"], cmap="gray", normalize=False),
        diff_png=array_to_png_base64(result["diff"], cmap="hot", normalize=True),
        stats=TranslationStats(**result["stats"]),
        checkpoint_status=result["checkpoint_status"],
    )
