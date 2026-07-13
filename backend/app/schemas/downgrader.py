from typing import Literal, Optional

from pydantic import BaseModel, Field


class SampleRequest(BaseModel):
    field: Literal["7T", "11.7T"] = Field(..., description="Bundled Stanford sample field strength")
    modality: Optional[str] = Field(None, description="Override auto-detected modality (T1/T2/FLAIR/DWI)")
    target_spacing: float = Field(1.0, gt=0, le=3.0, description="Target isotropic voxel spacing in mm")


class SimulateMetrics(BaseModel):
    psnr: float = Field(..., description="Peak signal-to-noise ratio in dB, higher is better")
    ssim: float = Field(..., description="Structural similarity, closer to 1 is better")
    nrmse: float = Field(..., description="Normalized root mean square error, closer to 0 is better")


class SimulateResponse(BaseModel):
    download_id: str = Field(..., description="Id to fetch the simulated .nii.gz via GET /download/{download_id}")
    detected_modality: Optional[str] = Field(None, description="Modality auto-detected from the filename, if any")
    used_modality: str = Field(..., description="Modality actually used for the noise model")
    metrics: SimulateMetrics
    original_png: str = Field(..., description="Base64-encoded PNG of the original center slice")
    simulated_png: str = Field(..., description="Base64-encoded PNG of the simulated 3T center slice")
