from typing import List, Literal

from pydantic import BaseModel, Field

FieldStrength = Literal[0, 1, 2]  # 0 = 3T, 1 = 7T, 2 = 11.7T


class CheckpointInfo(BaseModel):
    name: str = Field(..., description="Checkpoint directory name")
    placeholder: bool = Field(
        ..., description="True if this checkpoint is an untrained 2MB placeholder file, not real trained weights"
    )


class VolumeInfo(BaseModel):
    volume_id: str = Field(..., description="Opaque id for the uploaded/generated volume, used by subsequent calls")
    shape: List[int]
    num_slices: int = Field(..., description="Number of axial slices available (1 for a single 2D slice)")


class TranslateRequest(BaseModel):
    volume_id: str
    slice_index: int = Field(0, ge=0, description="Axial slice index to translate")
    field_in: FieldStrength = Field(0, description="Source field: 0=3T, 1=7T, 2=11.7T")
    field_out: FieldStrength = Field(1, description="Target field: 0=3T, 1=7T, 2=11.7T")
    checkpoint: str = Field("enhancement", description="Checkpoint directory name, see GET /checkpoints")


class TranslationStats(BaseModel):
    input_mean: float
    input_std: float
    output_mean: float
    output_std: float
    peak_diff: float


class TranslateResponse(BaseModel):
    input_png: str = Field(..., description="Base64-encoded PNG of the normalized input slice")
    output_png: str = Field(..., description="Base64-encoded PNG of the synthesized output slice")
    diff_png: str = Field(..., description="Base64-encoded PNG of the absolute difference map")
    stats: TranslationStats
    checkpoint_status: Literal["placeholder", "trained"]
