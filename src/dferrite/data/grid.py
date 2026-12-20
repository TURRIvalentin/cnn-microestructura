"""Patch-grid geometry with no heavy dependencies (shared by training and inference).

Only NumPy is needed, so the inference service can import it without pandas.
"""

from __future__ import annotations

import math

import numpy as np

from dferrite.data.config import CropSpec


def grid_origins(length: int, size: int) -> list[int]:
    """Start offsets of the fewest ``size``-long windows that cover ``[0, length)``.

    Windows are spread evenly, so they overlap slightly when ``length`` is not a
    multiple of ``size``.

    Args:
        length: Extent to cover, in pixels.
        size: Window size, in pixels.

    Returns:
        Sorted start offsets.
    """
    if length < size:
        raise ValueError(f"region of {length}px is smaller than the patch size {size}px")
    n = math.ceil(length / size)
    return sorted({int(round(v)) for v in np.linspace(0, length - size, n)})


def usable_box(width: int, height: int, crop: CropSpec) -> tuple[int, int, int, int]:
    """Return ``(x0, y0, x1, y1)`` of the image area left after cropping."""
    box = (crop.left, crop.top, width - crop.right, height - crop.bottom)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"crop {crop} leaves no area in a {width}x{height} image")
    return box


def patch_grid(width: int, height: int, crop: CropSpec, size: int) -> list[tuple[int, int]]:
    """Top-left ``(x, y)`` corners of the patches covering an image's usable area."""
    x0, y0, x1, y1 = usable_box(width, height, crop)
    return [
        (x0 + dx, y0 + dy)
        for dy in grid_origins(y1 - y0, size)
        for dx in grid_origins(x1 - x0, size)
    ]
