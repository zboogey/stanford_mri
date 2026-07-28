"""Brain tumor segmentation inference service.

Ported from stanford_mri/tumour_seg/seg_app.py (SwinUNETR + sliding-window
inference) with the Streamlit/tkinter UI stripped out.

One deliberate change from the original: the source app required a ground
truth segmentation file to be present even to run inference (an artifact of
reusing training-eval code for a demo — the "label" transform output was
never actually used, only the "image" tensor was fed to the model). Here the
ground-truth file is optional, since a segmentation tool should be able to
run on new, unlabeled scans.
"""
import inspect
import logging
import threading
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from monai import data, transforms
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR

from app.core.config import BRATS_SAMPLE_DIR, DEVICE, SWIN_UNETR_CHECKPOINT

ROI = (128, 128, 128)

logger = logging.getLogger(__name__)

_device = torch.device(DEVICE)
_lock = threading.Lock()
_model: Optional[SwinUNETR] = None


def _load_model() -> SwinUNETR:
    global _model
    with _lock:
        if _model is not None:
            return _model
        if not SWIN_UNETR_CHECKPOINT.exists():
            logger.error("SwinUNETR checkpoint missing at %s", SWIN_UNETR_CHECKPOINT)
            raise FileNotFoundError("Model checkpoint not available on server")

        # requirements.txt allows "monai>=1.5,<2" — a range, not an exact
        # pin — and img_size's presence on SwinUNETR.__init__ differs across
        # point releases within that range: some still require it (raising
        # "missing a required argument: 'img_size'" if omitted), others
        # removed it outright (raising "unexpected keyword argument" if
        # passed). Detect what the installed version actually wants instead
        # of hardcoding either way and breaking on the other.
        swin_kwargs = dict(
            in_channels=4,
            out_channels=3,
            feature_size=48,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            use_checkpoint=True,
        )
        if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:
            swin_kwargs["img_size"] = ROI

        model = SwinUNETR(**swin_kwargs).to(_device)
        state = torch.load(SWIN_UNETR_CHECKPOINT, map_location=_device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        model.eval()
        _model = model
        return model


def preprocess_image(flair: Path, t1ce: Path, t1: Path, t2: Path) -> torch.Tensor:
    """Load the 4 BraTS modalities and normalize, matching seg_app.py's transform pipeline.

    Returns a (4, H, W, D) float32 tensor.
    """
    xform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image"]),
            transforms.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        ]
    )
    ds = data.Dataset(data=[{"image": [str(flair), str(t1ce), str(t1), str(t2)]}], transform=xform)
    return ds[0]["image"]


def segment(image_tensor: torch.Tensor) -> dict:
    """Run sliding-window SwinUNETR inference.

    image_tensor: (4, H, W, D). Returns a dict with:
      - label_map: (H, W, D) int8 array, values {0, 1, 2, 4} (BraTS convention,
        enhancing-tumor takes priority over core, core over whole-tumor-only)
      - voxel_counts: counts per binary region (whole tumor / core / enhancing),
        computed from the raw per-channel binary masks before priority-collapsing
    """
    model = _load_model()
    model_inferer = partial(
        sliding_window_inference,
        roi_size=list(ROI),
        sw_batch_size=1,
        predictor=model,
        overlap=0.6,
    )
    with torch.no_grad():
        image = image_tensor.unsqueeze(0).to(_device)  # (1, 4, H, W, D)
        prob = torch.sigmoid(model_inferer(image))
        seg = prob[0].detach().cpu().numpy()

    seg = (seg > 0.5).astype(np.int8)  # (3, H, W, D): channel 0=TC, 1=WT, 2=ET

    label_map = np.zeros((seg.shape[1], seg.shape[2], seg.shape[3]), dtype=np.int8)
    label_map[seg[1] == 1] = 2  # Whole Tumor
    label_map[seg[0] == 1] = 1  # Tumor Core
    label_map[seg[2] == 1] = 4  # Enhancing Tumor

    voxel_counts = {
        "whole_tumor": int(seg[1].sum()),
        "tumor_core": int(seg[0].sum()),
        "enhancing_tumor": int(seg[2].sum()),
    }
    return {"label_map": label_map, "voxel_counts": voxel_counts}


def sample_case_paths(case: str) -> dict:
    """Resolve bundled BraTS sample file paths for a given case id (e.g. "01111")."""
    case_dir = BRATS_SAMPLE_DIR / f"BraTS2021_{case}"
    if not case_dir.exists():
        raise FileNotFoundError(f"Unknown sample case: {case}")
    paths = {}
    for mod in ("flair", "t1ce", "t1", "t2", "seg"):
        candidate = case_dir / f"BraTS2021_{case}_{mod}.nii.gz"
        paths[mod] = candidate if candidate.exists() else None
    return paths
