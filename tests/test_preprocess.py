import base64
import io

import pytest
from PIL import Image

from mathsolver.services.preprocess import ImageDecodeError, prepare_image, resize_image


def _encode(img: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _decode_data_url(url: str) -> Image.Image:
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_large_image_downscaled_keeps_aspect():
    p = prepare_image(_encode(Image.new("RGB", (4000, 3000), "white")), max_side=1024)
    assert p.size == (1024, 768)
    assert p.original_size == (4000, 3000)
    assert _decode_data_url(p.data_url).size == (1024, 768)


def test_small_image_untouched():
    p = prepare_image(_encode(Image.new("RGB", (800, 600), "white")))
    assert p.size == (800, 600)


def test_tiny_image_upscaled_to_min_side():
    p = prepare_image(_encode(Image.new("RGB", (100, 20), "white")), min_side=56)
    assert min(p.size) == 56
    assert p.size == (280, 56)


def test_very_wide_strip_respects_min_side_over_max_side():
    # A single-line formula crop: min_side wins so the model still gets >= 2 patches tall.
    img = resize_image(Image.new("RGB", (3000, 40)), max_side=1024, min_side=56)
    assert img.size[1] == 56


def test_exif_rotation_applied():
    # Phone photo stored landscape with Orientation=6 ("rotate 90 CW to display").
    img = Image.new("RGB", (400, 200), "white")
    exif = Image.Exif()
    exif[0x0112] = 6
    p = prepare_image(_encode(img, "JPEG", exif=exif.tobytes()))
    assert p.size == (200, 400)


def test_rgba_flattened_on_white():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))  # fully transparent
    p = prepare_image(_encode(img))
    assert p.image.mode == "RGB"
    assert p.image.getpixel((10, 10)) == (255, 255, 255)


def test_grayscale_and_palette_converted_to_rgb():
    for mode in ("L", "P"):
        p = prepare_image(_encode(Image.new(mode, (64, 64))))
        assert p.image.mode == "RGB"


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_garbage_raises_decode_error(data):
    with pytest.raises(ImageDecodeError):
        prepare_image(data)
