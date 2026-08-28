import cv2
from pathlib import Path

import numpy as np

def imread(filename: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from a file with multilanguage filename support.

    Args:
        filename (str): Path to the file to read.
        flags (int, optional): Flag that can take values of cv2.IMREAD_*. Controls how the image is read.

    Returns:
        (np.ndarray | None): The read image array, or None if reading fails.

    Examples:
        >>> img = imread("path/to/image.jpg")
        >>> img = imread("path/to/image.jpg", cv2.IMREAD_GRAYSCALE)
    """
    try:
        file_bytes = np.fromfile(filename, np.uint8)
    except (FileNotFoundError, OSError):
        print(f"1. File not found or cannot be read: {filename}")
        return None
    if filename.endswith((".tiff", ".tif")):
        success, frames = cv2.imdecodemulti(file_bytes, cv2.IMREAD_UNCHANGED)
        if success:
            # Handle multi-frame TIFFs and color images
            return frames[0] if len(frames) == 1 and frames[0].ndim == 3 else np.stack(frames, axis=2)
        print(f"2. File not found or cannot be read: {filename}")
        return None
    else:
        im = cv2.imdecode(file_bytes, flags)
        # Fallback for formats OpenCV imdecode may not support (AVIF, HEIC, HEIF)
        # and filename.lower().endswith((".avif", ".heic", ".heif"))
        if im is None :
            im = _imread_pil(filename, flags)
        return im[..., None] if im is not None and im.ndim == 2 else im  # Always ensure 3 dimensions

def _imread_pil(filename: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image using PIL as fallback for formats not supported by OpenCV.

    Args:
        filename (str): Path to the file to read.
        flags (int, optional): OpenCV imread flags (used to determine grayscale conversion).

    Returns:
        (np.ndarray | None): The read image array in BGR format, or None if reading fails.
    """
    try:
        with Image.open(filename) as img:
            if flags == cv2.IMREAD_GRAYSCALE:
                return np.asarray(img.convert("L"))
            return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None

img_path = Path(r"F:\animal_dataset\images\郭允浩\哺乳纲\M0043 短耳鸮 Asio flammeus\整理数据\e77aff19a6f1.jpg")
print("路径是否存在:", img_path.exists())
print("是否为文件:", img_path.is_file())
print("文件大小:", img_path.stat().st_size, "bytes")

# 尝试用 cv2 读取
img = imread(str(img_path))

print("imread 结果:", img is not None)
if img is None:
    # 尝试用 PIL 读取
    try:
        from PIL import Image
        pil_img = Image.open(img_path)
        print("PIL 读取成功")
    except Exception as e:
        print("PIL 读取失败:", e)

print(img)