"""Hand-crafted texture features (GLCM + LBP) for the classical baseline.

Intensity statistics (mean, std) are deliberately excluded so the baseline
cannot rely on brightness or contrast differences between acquisitions.
"""

from __future__ import annotations

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

GLCM_LEVELS = 64
GLCM_DISTANCES = (1, 2, 4, 8)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
LBP_SETTINGS = ((8, 1), (16, 2))  # (P, R), method "uniform" -> P + 2 bins each


def feature_names() -> list[str]:
    """Names of the features returned by :func:`texture_features`, in order."""
    names = [f"glcm_{p}_d{d}" for p in GLCM_PROPS for d in GLCM_DISTANCES]
    for p, r in LBP_SETTINGS:
        names += [f"lbp_P{p}R{r}_bin{b}" for b in range(p + 2)]
    return names


def texture_features(patch: np.ndarray) -> np.ndarray:
    """GLCM properties (averaged over 4 angles) and uniform LBP histograms of one patch.

    Args:
        patch: 2-D ``uint8`` grayscale patch.

    Returns:
        ``float64`` vector of length ``len(feature_names())`` (48).
    """
    quantised = (patch.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(
        quantised,
        distances=list(GLCM_DISTANCES),
        angles=list(GLCM_ANGLES),
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    glcm_feats = [graycoprops(glcm, prop).mean(axis=1) for prop in GLCM_PROPS]  # (distances,)
    lbp_feats = []
    for p, r in LBP_SETTINGS:
        codes = local_binary_pattern(patch, P=p, R=r, method="uniform")
        hist, _ = np.histogram(codes, bins=np.arange(p + 3), density=True)
        lbp_feats.append(hist)
    features = np.concatenate([np.concatenate(glcm_feats), *lbp_feats])
    return np.nan_to_num(features, nan=0.0)  # correlation is NaN on constant patches
