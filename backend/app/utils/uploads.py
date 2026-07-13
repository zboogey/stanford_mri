import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import TMP_DIR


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
    with dest.open("wb") as out:
        shutil.copyfileobj(upload.file, out)
    return dest
