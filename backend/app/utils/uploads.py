import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import MAX_UPLOAD_BYTES, TMP_DIR


class UploadTooLargeError(ValueError):
    """Raised when an upload exceeds the server-side byte limit."""


def nifti_suffix(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return ".nii.gz"
    return ".nii"


def strip_nifti_ext(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return filename[: -len(".nii.gz")]
    if filename.endswith(".nii"):
        return filename[: -len(".nii")]
    return filename


def save_upload_to_tmp(upload: UploadFile, suffix: str) -> Path:
    """Persist an UploadFile to a uniquely-named temp path (nibabel/torchio need a real path)."""
    dest = TMP_DIR / f"{uuid.uuid4().hex}{suffix}"
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := upload.file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise UploadTooLargeError(f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest
