"""Deterministic patch grid, built after the splits and stored as coordinates.

Patches are never written to disk: ``patches.csv`` lists, for each image, the
top-left corners of square patches that cover its usable region (the image
minus the configured crop, e.g. the SEM data bar). Each patch inherits the
image's ``sample_id`` and label, and therefore its fold in every split.
Patches are taken at native resolution: no rescaling, because magnification
carries information.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dferrite.data.config import CropSpec
from dferrite.data.grid import grid_origins, patch_grid, usable_box

__all__ = [
    "PATCH_COLUMNS",
    "build_patch_index",
    "extract_patch",
    "grid_origins",
    "load_grayscale",
    "patch_grid",
    "usable_box",
]

PATCH_COLUMNS = ["patch_id", "filename", "sample_id", "label", "x", "y", "size"]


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
