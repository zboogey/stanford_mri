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
# Expired entries are also swept periodically so downloadable files do not
# remain on disk merely because no later request happens to touch the store.
VOLUME_STORE_SWEEP_INTERVAL_SECONDS = int(os.environ.get("VOLUME_STORE_SWEEP_INTERVAL_SECONDS", 60))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 200 * 1024 * 1024))
MAX_DECODED_NIFTI_BYTES = int(os.environ.get("MAX_DECODED_NIFTI_BYTES", 512 * 1024 * 1024))
MAX_VOLUME_STORE_BYTES = int(os.environ.get("MAX_VOLUME_STORE_BYTES", 2 * 1024 * 1024 * 1024))
MAX_SIMULATED_OUTPUT_BYTES = int(os.environ.get("MAX_SIMULATED_OUTPUT_BYTES", 512 * 1024 * 1024))
MAX_DOWNLOAD_STORE_BYTES = int(os.environ.get("MAX_DOWNLOAD_STORE_BYTES", 2 * 1024 * 1024 * 1024))

DEVICE = os.environ.get("MRI_TOOLKIT_DEVICE", "cpu")
