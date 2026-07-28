import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from app.core.config import MAX_DECODED_NIFTI_BYTES


def validate_nifti_size(image: nib.spatialimages.SpatialImage) -> None:
    """Reject a NIfTI whose float32 decoded array would exceed the memory limit."""
    voxels = int(np.prod(image.shape, dtype=np.int64))
    if voxels * np.dtype(np.float32).itemsize > MAX_DECODED_NIFTI_BYTES:
        raise ValueError(
            f"Decoded NIfTI exceeds the {MAX_DECODED_NIFTI_BYTES // (1024 * 1024)} MB limit"
        )


def load_nifti(path) -> np.ndarray:
    """Load a NIfTI file (.nii or .nii.gz) as a float32 array.

    mmap=False so get_fdata() returns a real owned array instead of a
    memmap into the file — the caller unlinks the source temp file right
    after this returns, and a live memmap would keep it open (breaking
    that cleanup on some filesystems) or reading it after deletion.
    """
    image = nib.load(str(path), mmap=False)
    validate_nifti_size(image)
    return image.get_fdata(dtype=np.float32)


def num_slices(volume: np.ndarray) -> int:
    """Axial slice count for a 2D or 3D array (matches app.py: last axis of a 3D volume)."""
    return int(volume.shape[-1]) if volume.ndim == 3 else 1


def get_slice(volume: np.ndarray, index: int) -> np.ndarray:
    """Extract the axial slice at `index` from a 2D or 3D array."""
    if volume.ndim == 3:
        return volume[:, :, index]
    return volume


def normalize_minmax(arr: np.ndarray) -> np.ndarray:
    """Per-slice min-max normalize to [0, 1], matching the original Streamlit apps."""
    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax > vmin:
        return ((arr - vmin) / (vmax - vmin)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def array_to_png_base64(
    arr: np.ndarray,
    cmap: str = "gray",
    normalize: bool = True,
    rot90: bool = False,
) -> str:
    """Render a 2D array to a base64-encoded PNG (no data: prefix)."""
    arr = np.asarray(arr, dtype=np.float32)
    if rot90:
        arr = np.rot90(arr)

    vmin, vmax = (0.0, 1.0) if normalize else (None, None)
    if normalize:
        arr = normalize_minmax(arr)

    buf = io.BytesIO()
    plt.imsave(buf, arr, cmap=cmap, format="png", vmin=vmin, vmax=vmax)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def label_array_to_png_base64(label: np.ndarray, rot90: bool = False, vmax: float = 4.0) -> str:
    """Render a discrete segmentation label map (background/1/2/4) to a colored PNG."""
    label = np.asarray(label, dtype=np.float32)
    if rot90:
        label = np.rot90(label)
    buf = io.BytesIO()
    plt.imsave(buf, label, cmap="nipy_spectral", format="png", vmin=0.0, vmax=vmax)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")
