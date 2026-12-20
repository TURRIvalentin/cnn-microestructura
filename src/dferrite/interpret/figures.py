"""Explanation figures: micrograph, discriminative CAM and Grad-CAM side by side.

Overlays use per-pixel transparency proportional to the map value, so weak evidence
leaves the micrograph visible. The discriminative CAM is diverging (evidence for the
class in red, against it in blue, neutral transparent). Grad-CAM is non-negative and
uses a single sequential hue.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

MAX_ALPHA = 0.75
FOR_RGB = (0.80, 0.15, 0.15)
AGAINST_RGB = (0.15, 0.35, 0.80)
GRADCAM_RGB = (0.95, 0.55, 0.05)


@dataclass(frozen=True)
class ExplanationRow:
    """One model's explanation of one image."""

    model_label: str
    image: np.ndarray  # usable area, uint8
    discriminative: np.ndarray  # same shape as image, D_c
    gradcam: np.ndarray  # same shape as image, >= 0
    target_class: str
    summary: str  # e.g. "predicted network (p = 0.91)"


def resize(array: np.ndarray, scale: float, *, image: bool = False) -> np.ndarray:
    """Resize a 2-D array by ``scale`` (antialiased bicubic for images, bilinear for maps)."""
    h, w = array.shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if image:
        return np.asarray(Image.fromarray(array).resize(size, Image.Resampling.BICUBIC))
    filled = np.nan_to_num(array.astype(np.float32))
    return np.asarray(Image.fromarray(filled, mode="F").resize(size, Image.Resampling.BILINEAR))


def signed_overlay(values: np.ndarray, vmax: float) -> np.ndarray:
    """RGBA overlay: red for positive, blue for negative, alpha = |value| / vmax."""
    v = np.clip(values / vmax, -1, 1) if vmax > 0 else np.zeros_like(values)
    rgba = np.zeros((*values.shape, 4))
    rgba[..., :3] = np.where(v[..., None] >= 0, FOR_RGB, AGAINST_RGB)
    rgba[..., 3] = np.abs(v) * MAX_ALPHA
    return rgba


def magnitude_overlay(values: np.ndarray, vmax: float) -> np.ndarray:
    """RGBA overlay of a non-negative map in one hue, alpha = value / vmax."""
    v = np.clip(values / vmax, 0, 1) if vmax > 0 else np.zeros_like(values)
    rgba = np.zeros((*values.shape, 4))
    rgba[..., :3] = GRADCAM_RGB
    rgba[..., 3] = v * MAX_ALPHA
    return rgba


def render_explanation(
    rows: list[ExplanationRow], title: str, caption: str, path: Path, scale: float = 0.5
) -> None:
    """Save a figure with one row per model: micrograph | CAM overlay | Grad-CAM overlay.

    Args:
        rows: Explanations to show (same image, one or more models).
        title: Figure title.
        caption: Footer text (attribution and list of adaptations).
        path: Output file (``.jpg`` or ``.png``).
        scale: Downscaling factor applied to the image and maps before plotting.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = resize(rows[0].image, scale, image=True)
    h, w = first.shape
    dpi = 100
    panel_w, panel_h = w / dpi, h / dpi
    fig_w = 3 * panel_w + 0.4
    fig_h = len(rows) * (panel_h + 0.6) + 0.85
    fig, axes = plt.subplots(len(rows), 3, figsize=(fig_w, fig_h), dpi=dpi, squeeze=False)
    for r, row in enumerate(rows):
        img = resize(row.image, scale, image=True)
        d = resize(row.discriminative, scale)
        g = resize(row.gradcam, scale)
        d_max = float(np.nanpercentile(np.abs(d), 99)) or 1.0
        g_max = float(np.nanpercentile(g, 99)) or 1.0
        panels = [
            (None, f"{row.model_label}\n{row.summary}"),
            (
                signed_overlay(d, d_max),
                f"CAM layer4\nred: for / blue: against '{row.target_class}'",
            ),
            (magnitude_overlay(g, g_max), f"Grad-CAM layer3\nevidence for '{row.target_class}'"),
        ]
        for ax, (overlay, label) in zip(axes[r], panels, strict=True):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none")
            if overlay is not None:
                ax.imshow(overlay, interpolation="none")
            ax.set_title(label, fontsize=7.5, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle(title, fontsize=9, x=0.01, y=1 - 0.08 / fig_h, ha="left", va="top")
    fig.text(0.01, 0.01, caption, fontsize=6.5, ha="left", va="bottom", wrap=True, color="0.25")
    bottom = 0.5 / fig_h
    top = 1 - 0.35 / fig_h
    fig.tight_layout(rect=(0, bottom, 1, top), h_pad=2.2, w_pad=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = (
        {"pil_kwargs": {"quality": 85}} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    )
    fig.savefig(path, dpi=dpi, **save_kwargs)
    plt.close(fig)
