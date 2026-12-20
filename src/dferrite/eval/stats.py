"""Association statistics and magnification ranges shared by EDA and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Magnification ranges used for the EDA and for per-range metrics in evaluation.
MAGNIFICATION_BIN_EDGES: tuple[float, ...] = (0, 200, 1000, 3000, 10000, np.inf)
MAGNIFICATION_BIN_LABELS: tuple[str, ...] = (
    "<200x",
    "200-1000x",
    "1000-3000x",
    "3000-10000x",
    ">=10000x",
)


def magnification_bin(magnification: pd.Series) -> pd.Series:
    """Map magnifications to the ordered ranges in :data:`MAGNIFICATION_BIN_LABELS`."""
    return pd.cut(
        magnification,
        bins=list(MAGNIFICATION_BIN_EDGES),
        labels=list(MAGNIFICATION_BIN_LABELS),
        right=False,
    )


def cramers_v(table: pd.DataFrame | np.ndarray, *, bias_correction: bool = True) -> float:
    """Cramér's V of a contingency table (0 = independent, 1 = fully determined).

    Args:
        table: Contingency table of counts (rows x columns).
        bias_correction: Apply the Bergsma (2013) correction, which removes the
            upward bias of the plain estimate in small or sparse tables.

    Returns:
        The association strength in [0, 1], or NaN for degenerate tables.
    """
    observed = np.asarray(table, dtype=float)
    observed = observed[observed.sum(axis=1) > 0][:, observed.sum(axis=0) > 0]
    n = observed.sum()
    r, k = observed.shape
    if n == 0 or min(r, k) < 2:
        return float("nan")
    expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / n
    phi2 = float(((observed - expected) ** 2 / expected).sum() / n)
    if not bias_correction:
        return float(np.sqrt(phi2 / (min(r, k) - 1)))
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(r_corr, k_corr) - 1
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else float("nan")
