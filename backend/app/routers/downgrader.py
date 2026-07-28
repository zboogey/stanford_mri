import uuid
from typing import Optional

import nibabel as nib
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import MAX_SIMULATED_OUTPUT_BYTES, STANFORD_SAMPLE_DIR, TMP_DIR
from app.models.downgrader import service
from app.schemas.downgrader import SampleRequest, SimulateMetrics, SimulateResponse
from app.utils.errors import ValidationError, log_and_sanitize
from app.utils.nifti import array_to_png_base64, validate_nifti_size
from app.utils.uploads import UploadTooLargeError, nifti_suffix, save_upload_to_tmp, strip_nifti_ext
from app.utils.volume_store import StoreCapacityError, download_store

router = APIRouter(prefix="/api/downgrader", tags=["downgrader"])

SAMPLE_FILES = {
    "7T": STANFORD_SAMPLE_DIR / "7T_t2star_gre2d_tra_0.2x0.2x1mm3.nii",
    "11.7T": STANFORD_SAMPLE_DIR / "11.7T_t2star_gre2d_sag_0.2x0.2x1.0mm3.nii",
}


def _finalize(result: dict, out_basename: str) -> SimulateResponse:
    out_filename = f"simulated_3T_{result['used_modality']}_{out_basename}.nii.gz"
    out_path = TMP_DIR / f"{uuid.uuid4().hex}.nii.gz"
    try:
        result["simulated_subject"]["mri"].save(str(out_path))
        if out_path.stat().st_size > MAX_SIMULATED_OUTPUT_BYTES:
            raise service.OutputTooLargeError(
                f"Saved output exceeds the {MAX_SIMULATED_OUTPUT_BYTES // (1024 * 1024)} MB limit"
            )
        download_id = download_store.put({"path": out_path, "filename": out_filename})
    except Exception:
        out_path.unlink(missing_ok=True)
        raise

    z_mid = result["orig"].shape[-1] // 2

    return SimulateResponse(
        download_id=download_id,
        detected_modality=result["detected_modality"],
        used_modality=result["used_modality"],
        metrics=SimulateMetrics(**result["metrics"]),
        original_png=array_to_png_base64(result["orig"][:, :, z_mid], cmap="gray", normalize=True, rot90=True),
        simulated_png=array_to_png_base64(result["restored"][:, :, z_mid], cmap="gray", normalize=True, rot90=True),
    )


@router.post("/simulate", response_model=SimulateResponse, summary="Simulate a 3T-quality volume from a 7T/11.7T scan")
def simulate(
    file: UploadFile = File(...),
    modality: Optional[str] = Form(None, description="Override auto-detected modality (T1/T2/FLAIR/DWI)"),
    target_spacing: float = Form(1.0, gt=0, le=3.0, description="Target isotropic voxel spacing in mm"),
):
    try:
        path = save_upload_to_tmp(file, nifti_suffix(file.filename or "upload.nii"))
        validate_nifti_size(nib.load(str(path)))
        result = service.simulate(path, modality, target_spacing)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except service.OutputTooLargeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=log_and_sanitize(exc, "Could not process NIfTI file: invalid or corrupted file"),
        ) from exc
    finally:
        if "path" in locals():
            path.unlink(missing_ok=True)

    try:
        return _finalize(result, strip_nifti_ext(file.filename or "volume"))
    except service.OutputTooLargeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc


@router.post("/sample", response_model=SimulateResponse, summary="Simulate using a bundled Stanford sample volume")
def simulate_sample(req: SampleRequest):
    path = SAMPLE_FILES.get(req.field)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"No bundled sample for field: {req.field}")

    try:
        result = service.simulate(path, req.modality, req.target_spacing)
    except service.OutputTooLargeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=log_and_sanitize(exc, "Could not process NIfTI file: invalid or corrupted file"),
        ) from exc
    try:
        return _finalize(result, strip_nifti_ext(path.name))
    except service.OutputTooLargeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StoreCapacityError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc


@router.get("/download/{download_id}", summary="Download the simulated .nii.gz result")
def download(download_id: str):
    entry = download_store.get(download_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Download not found or expired, run /simulate again")
    return FileResponse(path=entry["path"], filename=entry["filename"], media_type="application/gzip")
