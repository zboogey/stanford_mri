import uuid
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import STANFORD_SAMPLE_DIR, TMP_DIR
from app.models.downgrader import service
from app.schemas.downgrader import SampleRequest, SimulateMetrics, SimulateResponse
from app.utils.nifti import array_to_png_base64
from app.utils.uploads import nifti_suffix, save_upload_to_tmp, strip_nifti_ext
from app.utils.volume_store import download_store

router = APIRouter(prefix="/api/downgrader", tags=["downgrader"])

SAMPLE_FILES = {
    "7T": STANFORD_SAMPLE_DIR / "7T_t2star_gre2d_tra_0.2x0.2x1mm3.nii",
    "11.7T": STANFORD_SAMPLE_DIR / "11.7T_t2star_gre2d_sag_0.2x0.2x1.0mm3.nii",
}


def _finalize(result: dict, out_basename: str) -> SimulateResponse:
    out_filename = f"simulated_3T_{result['used_modality']}_{out_basename}.nii.gz"
    out_path = TMP_DIR / f"{uuid.uuid4().hex}.nii.gz"
    result["simulated_subject"]["mri"].save(str(out_path))
    download_id = download_store.put({"path": out_path, "filename": out_filename})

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
async def simulate(
    file: UploadFile = File(...),
    modality: Optional[str] = Form(None, description="Override auto-detected modality (T1/T2/FLAIR/DWI)"),
    target_spacing: float = Form(1.0, gt=0, le=3.0, description="Target isotropic voxel spacing in mm"),
):
    path = save_upload_to_tmp(file, nifti_suffix(file.filename or "upload.nii"))
    try:
        result = service.simulate(path, modality, target_spacing)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process NIfTI file: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)

    return _finalize(result, strip_nifti_ext(file.filename or "volume"))


@router.post("/sample", response_model=SimulateResponse, summary="Simulate using a bundled Stanford sample volume")
def simulate_sample(req: SampleRequest):
    path = SAMPLE_FILES.get(req.field)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"No bundled sample for field: {req.field}")

    result = service.simulate(path, req.modality, req.target_spacing)
    return _finalize(result, strip_nifti_ext(path.name))


@router.get("/download/{download_id}", summary="Download the simulated .nii.gz result")
def download(download_id: str):
    entry = download_store.get(download_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Download not found or expired, run /simulate again")
    return FileResponse(path=entry["path"], filename=entry["filename"], media_type="application/gzip")
