from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class VolumeInfo(BaseModel):
    volume_id: str = Field(..., description="Opaque id for the loaded volume, used by /segment and /slice")
    shape: List[int]
    num_slices: int


class SampleRequest(BaseModel):
    case: Literal["01111", "01619"] = Field(..., description="Bundled BraTS2021 sample case id")


class SegmentRequest(BaseModel):
    volume_id: str


class VoxelCounts(BaseModel):
    whole_tumor: int
    tumor_core: int
    enhancing_tumor: int


class SegmentResponse(BaseModel):
    volume_id: str
    num_slices: int
    voxel_counts: VoxelCounts


class SliceResponse(BaseModel):
    t1ce_png: str = Field(..., description="Base64-encoded PNG of the T1ce anatomical slice")
    label_png: Optional[str] = Field(None, description="Base64-encoded PNG of the ground-truth label, if provided")
    pred_png: Optional[str] = Field(None, description="Base64-encoded PNG of the predicted segmentation, if /segment has run")
