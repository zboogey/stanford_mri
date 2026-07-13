import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # backend/

WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", BASE_DIR / "weights"))
SAMPLE_DATA_DIR = Path(os.environ.get("SAMPLE_DATA_DIR", BASE_DIR / "sample_data"))
TMP_DIR = Path(os.environ.get("TMP_DIR", "/tmp/mri_toolkit"))
TMP_DIR.mkdir(parents=True, exist_ok=True)

FIELD_TRANSLATION_WEIGHTS_DIR = WEIGHTS_DIR / "field_translation"
SWIN_UNETR_CHECKPOINT = WEIGHTS_DIR / "swin_unetr" / "model.pt"

STANFORD_SAMPLE_DIR = SAMPLE_DATA_DIR / "stanford"
BRATS_SAMPLE_DIR = SAMPLE_DATA_DIR / "brats"

# Cache lifetime for uploaded/derived volumes held in the in-memory VolumeStore.
# Not a database — purely to avoid re-uploading large NIfTI files on every
# slice-change or segmentation call. Cleared on process restart.
VOLUME_TTL_SECONDS = int(os.environ.get("VOLUME_TTL_SECONDS", 30 * 60))

# All shipped field-translation checkpoints are exactly this size (2,097,152 bytes) —
# they are untrained placeholder files. Matches the detection logic in the
# original 3T-11T-1/app.py.
PLACEHOLDER_CHECKPOINT_SIZE = 2 * 1024 * 1024

DEVICE = os.environ.get("MRI_TOOLKIT_DEVICE", "cpu")
