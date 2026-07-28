"""7T/11.7T -> 3T MRI downgrade simulation service.

Ported from stanford_mri/mri_pipeline/main_downgrader.py + input_mri.py.
Not a neural network — a physical simulation pipeline (B-spline resample +
Rician noise). The interactive input() prompts from the original CLI are
replaced by an optional `modality` parameter (auto-detected from the
filename if omitted, same UX as mridown_streamlit.py's dropdown default).
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchio as tio
from skimage.metrics import normalized_root_mse as nrmse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from app.core.config import MAX_SIMULATED_OUTPUT_BYTES
from app.utils.errors import ValidationError

VALID_MODALITIES = ["T1", "T2", "FLAIR", "DWI"]


class OutputTooLargeError(ValueError):
    """Raised before resampling would exceed the configured output-size limit."""


def detect_by_filename(filename: str) -> Optional[str]:
    filename_upper = filename.upper()
    for mod in VALID_MODALITIES:
        if mod in filename_upper:
            return mod
    if "DTI" in filename_upper:
        return "DWI"
    return None


class MRIDowngrader:
    def __init__(self, target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.target_spacing = target_spacing
        # Rician noise std per modality, tuned for a normalized [0, 1] tensor.
        self.noise_params = {
            "T1": 0.04,
            "T2": 0.06,
            "FLAIR": 0.08,
            "DWI": 0.10,
            "DEFAULT": 0.05,
        }

    def add_rician_noise(self, tensor: torch.Tensor, std: float) -> torch.Tensor:
        noise_real = torch.randn_like(tensor) * std
        noise_imag = torch.randn_like(tensor) * std
        return torch.sqrt((tensor + noise_real) ** 2 + noise_imag ** 2)

    def downgrade_to_3t(self, subject: tio.Subject, modality: str) -> tio.Subject:
        resample_transform = tio.Resample(self.target_spacing, image_interpolation="bspline")
        downgraded_subject = resample_transform(subject)

        tensor = downgraded_subject["mri"].data.float()
        t_min, t_max = tensor.min(), tensor.max()
        tensor_norm = (tensor - t_min) / (t_max - t_min + 1e-8)

        std = self.noise_params.get(modality, self.noise_params["DEFAULT"])
        rician_norm = self.add_rician_noise(tensor_norm, std)

        tensor_final = rician_norm * (t_max - t_min) + t_min
        downgraded_subject["mri"].set_data(tensor_final)
        return downgraded_subject


def simulate(filepath: Path, modality: Optional[str], target_spacing: float = 1.0) -> dict:
    """Run downgrade -> resample-back -> metrics. Returns numpy arrays, metrics, and the
    native-resolution simulated subject (for saving as the downloadable result).
    """
    detected = detect_by_filename(filepath.name)
    final_modality = modality or detected or "DEFAULT"

    orig_subject = tio.Subject(mri=tio.ScalarImage(str(filepath)), modality=final_modality)

    image = orig_subject["mri"]
    output_shape = np.ceil(np.asarray(image.spatial_shape) * np.asarray(image.spacing) / target_spacing).astype(int)
    estimated_output_bytes = int(np.prod(output_shape, dtype=np.int64)) * image.data.shape[0] * np.dtype(np.float32).itemsize
    if estimated_output_bytes > MAX_SIMULATED_OUTPUT_BYTES:
        raise OutputTooLargeError(
            f"Resampled output would exceed the {MAX_SIMULATED_OUTPUT_BYTES // (1024 * 1024)} MB limit"
        )

    downgrader = MRIDowngrader(target_spacing=(target_spacing, target_spacing, target_spacing))
    simulated_subject = downgrader.downgrade_to_3t(orig_subject, final_modality)

    # Resample back to the original geometry so we can compute pixel-wise metrics
    # and show a matching side-by-side preview (the saved/downloaded file is the
    # native lower-resolution `simulated_subject`, not this restored copy).
    resample_back = tio.Resample(orig_subject["mri"], image_interpolation="bspline")
    restored_subject = resample_back(simulated_subject)

    orig_np = orig_subject["mri"].data[0].numpy()
    restored_np = restored_subject["mri"].data[0].numpy()

    d_min, d_max = float(orig_np.min()), float(orig_np.max())
    restored_clipped = np.clip(restored_np, d_min, d_max)
    data_range = d_max - d_min
    if data_range <= np.finfo(np.float32).eps:
        raise ValidationError("Input NIfTI has constant intensity and cannot be scored")

    metrics = {
        "psnr": float(psnr(orig_np, restored_clipped, data_range=data_range)),
        "ssim": float(ssim(orig_np, restored_clipped, data_range=data_range)),
        "nrmse": float(nrmse(orig_np, restored_clipped)),
    }

    return {
        "orig": orig_np,
        "restored": restored_clipped,
        "metrics": metrics,
        "detected_modality": detected,
        "used_modality": final_modality,
        "simulated_subject": simulated_subject,
    }
