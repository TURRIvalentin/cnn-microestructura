"""Scale perturbation for the scale-sensitivity experiment (E9).

The usable area of an image (after the configured crop, e.g. the SEM data bar)
is rescaled by a factor ``s`` and re-gridded into square patches. Models trained
at native resolution are then applied unchanged, which measures how much they
rely on the apparent size of microstructural features.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from dferrite.data.config import CropSpec
from dferrite.data.patches import extract_patch, patch_grid, usable_box

NO_CROP = CropSpec(top=0, bottom=0, left=0, right=0)


def rescale_usable(image: np.ndarray, crop: CropSpec, scale: float) -> np.ndarray:
    """Crop ``image`` to its usable area and resize it by ``scale``.

    Uses PIL bicubic resampling. Pillow widens the filter support in proportion to
    the reduction factor when downscaling, so downscaling is antialiased.

    Args:
        image: 2-D ``uint8`` grayscale image.
        crop: Margins removed before rescaling.
        scale: Resize factor (> 0); 1.0 returns the cropped image unchanged.

    Returns:
        2-D ``uint8`` array of shape ``(round(h * scale), round(w * scale))``.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    height, width = image.shape
    x0, y0, x1, y1 = usable_box(width, height, crop)
    region = image[y0:y1, x0:x1]
    if scale == 1.0:
        return region.copy()
    new_size = (round(region.shape[1] * scale), round(region.shape[0] * scale))
    resized = Image.fromarray(region).resize(new_size, resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


def scaled_patches(image: np.ndarray, crop: CropSpec, scale: float, size: int) -> np.ndarray:
    """Patches of ``size`` px covering the rescaled usable area (same grid rule as E3).

    Args:
        image: 2-D ``uint8`` grayscale image.
        crop: Margins removed before rescaling.
        scale: Resize factor.
        size: Square patch side, in pixels.

    Returns:
        ``uint8`` array of shape ``(n_patches, size, size)``.
    """
    region = rescale_usable(image, crop, scale)
    height, width = region.shape
    corners = patch_grid(width, height, NO_CROP, size)
    return np.stack([extract_patch(region, x, y, size) for x, y in corners])
