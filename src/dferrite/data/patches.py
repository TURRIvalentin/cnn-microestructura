"""Deterministic patch grid, built after the splits and stored as coordinates.

Patches are never written to disk: ``patches.csv`` lists, for each image, the
top-left corners of square patches that cover its usable region (the image
minus the configured crop, e.g. the SEM data bar). Each patch inherits the
image's ``sample_id`` and label, and therefore its fold in every split.
Patches are taken at native resolution: no rescaling, because magnification
carries information.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dferrite.data.config import CropSpec

PATCH_COLUMNS = ["patch_id", "filename", "sample_id", "label", "x", "y", "size"]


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


def build_patch_index(
    manifest: pd.DataFrame, image_root: Path, *, crop: CropSpec, size: int
) -> pd.DataFrame:
    """List every patch of every manifest image (reads image headers only).

    Args:
        manifest: Validated manifest.
        image_root: Directory the manifest filenames are relative to.
        crop: Margins excluded from patching.
        size: Square patch side, in pixels.

    Returns:
        Table with columns :data:`PATCH_COLUMNS`.
    """
    rows = []
    for record in manifest.itertuples(index=False):
        with Image.open(image_root / record.filename) as im:
            width, height = im.size
        for x, y in patch_grid(width, height, crop, size):
            rows.append((record.filename, record.sample_id, record.label, x, y, size))
    index = pd.DataFrame(rows, columns=PATCH_COLUMNS[1:])
    index.insert(0, "patch_id", np.arange(len(index)))
    return index


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as a 2-D ``uint8`` array (palette and RGB images converted)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def extract_patch(image: np.ndarray, x: int, y: int, size: int) -> np.ndarray:
    """Cut a ``size`` x ``size`` patch with top-left corner ``(x, y)``."""
    patch = image[y : y + size, x : x + size]
    if patch.shape[:2] != (size, size):
        raise ValueError(f"patch at ({x}, {y}) exceeds image of shape {image.shape}")
    return patch
