# utils/utils.py

import io
import base64
from PIL import Image as PILImage
from fastapi import UploadFile
import shutil
import tempfile
import os
import asyncio

def pil_to_base64(pil_img: PILImage.Image) -> str:
    """
    Convert a PIL image to base64 string (for thumbnails).
    """
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def pil_to_base64_url(pil_img: PILImage.Image) -> str:
    """
    Convert a PIL image to base64 data URL (for Gemini Vision input).
    """
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def save_upload(upload: UploadFile) -> str: #Creates a unique temp directory meddy_upload_<rand>.
    # keeps memory usage low and allows pydicom/PIL to open files from disk.
    tmp_dir = tempfile.mkdtemp(prefix="meddy_upload_")
    filename = upload.filename or "upload"
    tmp_path = os.path.join(tmp_dir, filename)
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return tmp_path

async def run_blocking(func, *args, **kwargs): # uns blocking IO in a thread pool so the event loop isn't blocked.
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: func(*args, **kwargs))