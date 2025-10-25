# data_processing/imaging_preprocess.py

import numpy as np
from PIL import Image as PILImage
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

def _safe_apply_voi(ds, arr: np.ndarray) -> np.ndarray:
    """Apply VOI LUT if present; otherwise return original array."""
    try:
        return apply_voi_lut(arr, ds)
    except Exception:
        return arr


def load_dicom_as_pil(filepath: str) -> PILImage.Image:
    """
    Convert a single-slice DICOM file to a PIL grayscale image with robust handling:
    - Applies VOI LUT if available
    - Applies rescale slope/intercept when present
    - Handles MONOCHROME1 inversion
    - Guards against zero max during normalization
    """
    ds = pydicom.dcmread(filepath, force=True)

    # Extract pixel data
    pixel_array = ds.pixel_array.astype(np.float32)

    # Rescale per DICOM tags if present
    slope = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
    intercept = float(getattr(ds, 'RescaleIntercept', 0.0) or 0.0)
    pixel_array = pixel_array * slope + intercept

    # VOI LUT
    pixel_array = _safe_apply_voi(ds, pixel_array)

    # Normalize to 0–255 with zero-max guard
    max_val = float(np.max(pixel_array)) if pixel_array.size else 0.0
    min_val = float(np.min(pixel_array)) if pixel_array.size else 0.0
    if max_val == min_val:
        norm = np.zeros_like(pixel_array, dtype=np.uint8)
    else:
        norm = (pixel_array - min_val) / (max_val - min_val)
        norm = (norm * 255.0).clip(0, 255).astype(np.uint8)

    # Invert if MONOCHROME1 (black/white reversed)
    photometric = str(getattr(ds, 'PhotometricInterpretation', '')).upper()
    if 'MONOCHROME1' in photometric:
        norm = 255 - norm

    return PILImage.fromarray(norm).convert("L")


def load_image_file(filepath: str) -> PILImage.Image:
    """
    Load a standard image (JPG, PNG) into PIL.
    """
    return PILImage.open(filepath).convert("RGB")


def resize_for_display(image: PILImage.Image, width: int = 500) -> PILImage.Image:
    """
    Resize an image for UI display, keeping aspect ratio.
    """
    w, h = image.size
    if w == 0 or h == 0:
        return image
    aspect = w / h
    return image.resize((width, max(1, int(width / aspect))))


def validate_filetype(filename: str) -> str:
    """
    Validate and categorize uploaded file type.
    Returns one of: 'dicom', 'image'
    """
    ext = filename.lower()
    if ext.endswith((".dcm", ".dicom")):
        return "dicom"
    elif ext.endswith((".jpg", ".jpeg", ".png")):
        return "image"
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def preprocess_files(filepaths: list) -> list:
    """
    Preprocess a list of uploaded files (JPG/PNG/DICOM).
    Returns list of PIL Images.
    """
    processed_images = []

    for filepath in filepaths:
        file_type = validate_filetype(filepath)
        if file_type == "image":
            img = load_image_file(filepath)
        elif file_type == "dicom":
            img = load_dicom_as_pil(filepath)
        else:
            raise ValueError(f"Unsupported file type: {filepath}")
        processed_images.append(img)

    return processed_images
