"""Input validation and preprocessing for inference (in memory only; nothing touches disk).

The preprocessing reproduces training exactly: grayscale, the SEM data bar cropped,
square patches at native resolution on the same grid, grey replicated to 3 channels
and normalised with the backbone's mean/std.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from dferrite.data.config import CropSpec
from dferrite.data.grid import patch_grid, usable_box

CONTENT_TYPES = {"image/png": "PNG", "image/tiff": "TIFF", "image/jpeg": "JPEG"}
_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
    (b"\xff\xd8\xff", "JPEG"),
)
COLOUR_TOLERANCE = 2  # max channel difference (grey levels) still treated as grayscale


class InputError(Exception):
    """Invalid input, with the HTTP status code it maps to."""

    def __init__(self, status_code: int, message: str) -> None:
        """Store the status code and a client-safe message."""
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class DecodedImage:
    """A decoded grayscale image and facts about the original encoding."""

    gray: np.ndarray  # (H, W) uint8
    format: str
    was_colour: bool
    rescaled_bit_depth: bool


def sniff_format(data: bytes) -> str | None:
    """Image format from the leading bytes (``PNG``, ``TIFF``, ``JPEG``) or ``None``."""
    for magic, name in _MAGIC:
        if data.startswith(magic):
            return name
    return None


def decode_image(data: bytes, content_type: str, *, max_pixels: int) -> DecodedImage:
    """Validate and decode an uploaded image into an 8-bit grayscale array.

    Args:
        data: Raw request body.
        content_type: Declared media type (``image/png``, ``image/tiff`` or ``image/jpeg``).
        max_pixels: Largest accepted width x height (decompression-bomb guard).

    Returns:
        The decoded image.

    Raises:
        InputError: 415 for an unsupported or mismatching type, 422 for images that are
            too large or multi-frame, 400 for undecodable data.
    """
    expected = CONTENT_TYPES.get(content_type)
    if expected is None:
        raise InputError(415, f"unsupported media type; use one of {sorted(CONTENT_TYPES)}")
    actual = sniff_format(data)
    if actual != expected:
        raise InputError(415, f"content does not look like {content_type}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            width, height = image.size
            if width * height > max_pixels:
                raise InputError(422, f"image has {width * height} pixels; limit is {max_pixels}")
            if getattr(image, "n_frames", 1) > 1:
                raise InputError(422, "multi-frame images are not supported; send one image")
            image.load()
    except InputError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise InputError(400, f"could not decode the image ({type(exc).__name__})") from exc

    rescaled = False
    if image.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        values = np.asarray(image, dtype=np.float64)
        top = 65535.0 if image.mode.startswith("I;16") else max(float(values.max()), 1.0)
        gray = np.clip(np.round(values / top * 255.0), 0, 255).astype(np.uint8)
        rescaled = True
        was_colour = False
    else:
        was_colour = False
        if image.mode not in {"L", "1"}:
            rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
            spread = int((rgb.max(axis=2) - rgb.min(axis=2)).max())
            was_colour = spread > COLOUR_TOLERANCE
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return DecodedImage(
        gray=gray, format=actual, was_colour=was_colour, rescaled_bit_depth=rescaled
    )


def make_patches(
    gray: np.ndarray, crop: CropSpec, size: int
) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int, int, int]]:
    """Cut the training patch grid out of an image.

    Returns:
        ``(patches (P, size, size) uint8, corners [(x, y)], usable box (x0, y0, x1, y1))``.

    Raises:
        InputError: 422 when the usable area is smaller than one patch.
    """
    height, width = gray.shape
    try:
        box = usable_box(width, height, crop)
        corners = patch_grid(width, height, crop, size)
    except ValueError as exc:
        raise InputError(
            422, f"usable area after cropping must be at least {size}x{size} px"
        ) from exc
    patches = np.stack([gray[y : y + size, x : x + size] for x, y in corners])
    return patches, corners, box


def to_input(patches: np.ndarray, mean: tuple[float, ...], std: tuple[float, ...]) -> np.ndarray:
    """``uint8`` patches ``(N, H, W)`` -> normalised ``float32`` ``(N, 3, H, W)``."""
    x = patches.astype(np.float32)[:, None] / np.float32(255.0)
    x = np.repeat(x, 3, axis=1)
    m = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return (x - m) / s
