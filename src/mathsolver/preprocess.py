"""Task 1.2: turn uploaded image bytes into a model-ready RGB image + data URL.

Steps: decode -> apply EXIF orientation (phone photos) -> flatten alpha onto white ->
RGB -> downscale so the long side <= max_side -> upscale if a side < min_side -> PNG data URL.
PNG keeps thin strokes (fraction bars, exponents) crisp; JPEG artefacts hurt small symbols.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

# Pillow raises DecompressionBombError above 2x this; keep the default guard but make it explicit.
Image.MAX_IMAGE_PIXELS = 89_478_485


class ImageDecodeError(ValueError):
    """The upload is not a decodable image (or is a decompression bomb)."""


@dataclass(frozen=True)
class PreparedImage:
    image: Image.Image
    data_url: str
    original_size: tuple[int, int]  # (width, height) after EXIF rotation, before resizing

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size


def load_image(data: bytes) -> Image.Image:
    """Decode bytes, apply EXIF orientation and return an RGB image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as e:
        raise ImageDecodeError(f"cannot decode image: {e}") from e

    img = ImageOps.exif_transpose(img)
    return _to_rgb(img)


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def resize_image(img: Image.Image, max_side: int = 1024, min_side: int = 56) -> Image.Image:
    """Downscale to fit max_side; upscale tiny images so the short side reaches min_side."""
    w, h = img.size
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
    if min(w, h) * scale < min_side:
        scale = min_side / min(w, h)
    if scale == 1.0:
        return img
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def prepare_image(data: bytes, max_side: int = 1024, min_side: int = 56) -> PreparedImage:
    img = load_image(data)
    original_size = img.size
    img = resize_image(img, max_side=max_side, min_side=min_side)
    return PreparedImage(image=img, data_url=to_data_url(img), original_size=original_size)
