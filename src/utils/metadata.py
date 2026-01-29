"""Image metadata utilities — EXIF stripping for PII protection."""

from pathlib import Path
from PIL import Image


def strip_exif(image_path: str, output_path: str | None = None) -> str:
    """Remove EXIF metadata from an image file (GPS, device info, etc.)."""
    img = Image.open(image_path)
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    dest = output_path or image_path
    clean.save(dest)
    return dest


def strip_exif_directory(directory: str) -> int:
    """Strip EXIF from all images in a directory. Returns count of processed files."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    count = 0
    for p in Path(directory).rglob("*"):
        if p.suffix.lower() in extensions:
            try:
                strip_exif(str(p))
                count += 1
            except Exception:
                pass
    return count
