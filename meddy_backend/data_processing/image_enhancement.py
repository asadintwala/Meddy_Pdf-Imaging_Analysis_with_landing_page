# data_processing/image_enhancement.py
"""
Image enhancement utilities to improve LLM interpretation of medical images
"""

import cv2
import numpy as np
from PIL import Image as PILImage
import logging

logger = logging.getLogger(__name__)


def enhance_xray_for_analysis(pil_img: PILImage.Image) -> PILImage.Image:
    """
    Enhance X-ray images to improve LLM interpretation
    - Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Sharpens edges
    - Normalizes contrast
    
    Args:
        pil_img: PIL Image in grayscale or RGB
        
    Returns:
        Enhanced PIL Image in grayscale
    """
    try:
        # Convert to grayscale numpy array
        img_array = np.array(pil_img.convert("L"))
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for better local contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(img_array)
        
        # Optional: Gentle sharpening using unsharp mask
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
        
        # Normalize to full range
        sharpened = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)
        
        return PILImage.fromarray(sharpened).convert("L")
    
    except Exception as e:
        logger.warning(f"Image enhancement failed: {e}. Returning original.")
        return pil_img.convert("L")


def preprocess_for_llm(pil_img: PILImage.Image, file_type: str) -> PILImage.Image:
    """
    Route images through appropriate enhancement based on type
    
    Args:
        pil_img: PIL Image
        file_type: "dicom" or "image"
        
    Returns:
        Preprocessed PIL Image
    """
    # X-rays, CTs, MRIs (grayscale medical images) benefit from CLAHE
    if file_type == "dicom" or pil_img.mode == "L":
        return enhance_xray_for_analysis(pil_img)
    
    # Color images (photos of reports, ultrasounds) - minimal processing
    # Just ensure consistent format
    return pil_img.convert("RGB")