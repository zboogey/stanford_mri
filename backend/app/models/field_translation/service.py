"""Field translation inference service.

Ported from 3T-11T-1/app.py (load_best_model / generate_synthetic_brain_slice)
with the Streamlit UI stripped out.
"""
import threading
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from app.core.config import DEVICE, FIELD_TRANSLATION_WEIGHTS_DIR
from app.models.field_translation.attention_unet import FieldConditionedAttentionUNet
from app.utils.nifti import normalize_minmax

FIELD_NAMES = {0: "3T", 1: "7T", 2: "11.7T"}
DEFAULT_CHECKPOINT = "enhancement"

# Encoder architecture each bundled checkpoint was actually trained with
# (from the original training configs — supervised_3t7t.yaml,
# joint_norm_medicalnet.yaml, ablation_medicalnet_v2/unfrozen.yaml). This
# must match at load time: loading a "medicalnet" (ResNet-18 backbone)
# checkpoint into a "none" (scratch ConvBlock) model silently mismatches
# every backbone key. Only stage1_3t7t was trained from scratch.
# "enhancement" is a real, verified-working medicalnet checkpoint (epoch 46,
# val_ssim 0.553, val_psnr 17.32 — the best of the bunch) provided later.
CHECKPOINT_ENCODER = {
    "joint_norm": "medicalnet",
    "stage1_3t7t": "none",
    "stage1_mednet": "medicalnet",
    "v2_medicalnet": "medicalnet",
    "v2_medicalnet_unfrozen": "medicalnet",
    "enhancement": "medicalnet",
}

_device = torch.device(DEVICE)
_lock = threading.Lock()
# checkpoint_name -> (model, loaded_ok) — loaded_ok is the real outcome of
# load_state_dict for that checkpoint, not a filesize guess.
_model_cache: dict[str, tuple[FieldConditionedAttentionUNet, bool]] = {}


def to_minus1_1(x: torch.Tensor) -> torch.Tensor:
    return x * 2 - 1


def to_0_1(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1) / 2).clamp(0, 1)


def _checkpoint_parses(checkpoint_dir: Path) -> bool:
    """Whether model_best.safetensors can actually be parsed.

    Catches files truncated/corrupted in transfer regardless of their byte
    size (the previous heuristic just checked for an exact 2MB placeholder
    size, which missed any other kind of corruption).
    """
    path = checkpoint_dir / "model_best.safetensors"
    if not path.exists():
        return False
    try:
        with safe_open(str(path), framework="pt") as f:
            f.keys()
        return True
    except Exception:
        return False


def list_checkpoints() -> list[dict]:
    """Scan the weights dir for checkpoint folders, matching app.py's dynamic discovery."""
    checkpoints = []
    if FIELD_TRANSLATION_WEIGHTS_DIR.exists():
        for entry in sorted(FIELD_TRANSLATION_WEIGHTS_DIR.iterdir()):
            if (entry / "model_best.safetensors").exists():
                checkpoints.append({"name": entry.name, "placeholder": not _checkpoint_parses(entry)})
    return checkpoints


def load_model(checkpoint_name: str) -> tuple[FieldConditionedAttentionUNet, bool]:
    """Load (and cache) a model for the given checkpoint name.

    Builds the encoder architecture the checkpoint was actually trained with
    (see CHECKPOINT_ENCODER). Returns (model, loaded_ok), where loaded_ok
    reflects whether load_state_dict genuinely succeeded for THIS checkpoint —
    not a filesize heuristic — so callers can report an accurate status
    instead of a silent 200 with a wrong "trained" label.
    """
    checkpoint_dir = FIELD_TRANSLATION_WEIGHTS_DIR / checkpoint_name
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Unknown checkpoint: {checkpoint_name}")

    with _lock:
        if checkpoint_name in _model_cache:
            return _model_cache[checkpoint_name]

        encoder = CHECKPOINT_ENCODER.get(checkpoint_name, "none")
        model = FieldConditionedAttentionUNet(pretrained_encoder=encoder, freeze_encoder=False).to(_device)
        model.eval()

        loaded_ok = False
        safetensors_path = checkpoint_dir / "model_best.safetensors"
        if safetensors_path.exists():
            try:
                state = load_file(str(safetensors_path))
                model.load_state_dict(state)
                loaded_ok = True
            except Exception as exc:
                print(f"[field_translation] Could not load checkpoint '{checkpoint_name}' ({exc}); using random init")

        _model_cache[checkpoint_name] = (model, loaded_ok)
        return model, loaded_ok


def generate_synthetic_brain_slice() -> np.ndarray:
    """Synthetic 2D brain-like phantom (256x256), ported as-is from app.py."""
    from scipy.ndimage import gaussian_filter

    img = np.zeros((256, 256), dtype=np.float32)
    y, x = np.ogrid[:256, :256]
    cx, cy = 128, 128

    head_mask = ((x - cx) ** 2 / 100**2 + (y - cy) ** 2 / 120**2) < 1.0
    brain_mask = ((x - cx) ** 2 / 90**2 + (y - cy) ** 2 / 110**2) < 1.0
    csf_mask = head_mask & ~brain_mask
    cortex_mask = brain_mask & ~(((x - cx) ** 2 / 82**2 + (y - cy) ** 2 / 100**2) < 1.0)
    wm_mask = ((x - cx) ** 2 / 82**2 + (y - cy) ** 2 / 100**2) < 1.0

    v_left = ((x - 110) ** 2 / 12**2 + (y - 120) ** 2 / 30**2) < 1.0
    v_right = ((x - 146) ** 2 / 12**2 + (y - 120) ** 2 / 30**2) < 1.0
    v_mid = ((x - cx) ** 2 / 6**2 + (y - 110) ** 2 / 20**2) < 1.0
    ventricles = v_left | v_right | v_mid
    wm_mask = wm_mask & ~ventricles

    thalamus_left = ((x - 112) ** 2 / 15**2 + (y - 135) ** 2 / 18**2) < 1.0
    thalamus_right = ((x - 144) ** 2 / 15**2 + (y - 135) ** 2 / 18**2) < 1.0
    deep_gm = thalamus_left | thalamus_right
    wm_mask = wm_mask & ~deep_gm

    img[head_mask] = 0.15
    img[csf_mask] = 0.20
    img[cortex_mask] = 0.65
    img[wm_mask] = 0.85
    img[deep_gm] = 0.65
    img[ventricles] = 0.20

    rng = np.random.RandomState(42)
    noise = rng.normal(0, 0.02, (256, 256)).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0)
    return gaussian_filter(img, sigma=0.8).astype(np.float32)


def translate_slice(
    slice_2d: np.ndarray,
    field_in: int,
    field_out: int,
    checkpoint_name: str = DEFAULT_CHECKPOINT,
) -> dict:
    """Run field translation on a single 2D slice.

    Returns normalized input/output/diff arrays plus the same summary stats
    the original app.py displayed (mean/std/peak-diff — it defines a PSNR/SSIM
    helper but never calls it, since there's no paired ground-truth target
    for a single translated slice).
    """
    model, loaded_ok = load_model(checkpoint_name)

    img_normalized = normalize_minmax(slice_2d.astype(np.float32))

    with torch.no_grad():
        x = torch.from_numpy(img_normalized[np.newaxis, np.newaxis, :, :]).float().to(_device)
        x_model_in = to_minus1_1(x)

        field_in_t = torch.tensor([field_in], device=_device)
        field_out_t = torch.tensor([field_out], device=_device)

        output_dict = model(x_model_in, field_in_t, field_out_t)
        pred = to_0_1(output_dict["output"])

    pred_np = pred.squeeze().cpu().numpy()
    diff = np.abs(pred_np - img_normalized)

    stats = {
        "input_mean": float(img_normalized.mean()),
        "input_std": float(img_normalized.std()),
        "output_mean": float(pred_np.mean()),
        "output_std": float(pred_np.std()),
        "peak_diff": float(diff.max()),
    }

    return {
        "input": img_normalized,
        "output": pred_np,
        "diff": diff,
        "stats": stats,
        "checkpoint_status": "trained" if loaded_ok else "placeholder",
    }
