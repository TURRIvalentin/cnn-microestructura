"""Draw the data-leakage figure (E4): macro-F1 with a sample-grouped vs an image-level split.

One band per model: the 15 outer folds as dots and the mean ± std across folds as a bar,
for each split scheme, with the inflation (difference of means) on the right. Read from the
committed fold metrics, so no experiment is re-run. Needs matplotlib (extras ``eda``).

Usage:
    python scripts/figure_leakage.py
    python scripts/figure_leakage.py --label-set four_class --out-dir /tmp/fig
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from dferrite.eval.leakage import LeakageSummary, load_leakage

FOLD_METRICS = Path("docs/results/phase2/fold_metrics.csv")
OUT_DIR = Path("docs/figures")
MODELS = ["mag_only", "texture", "resnet18", "efficientnet_b0", "convnext_tiny"]
MODEL_LABEL = {
    "mag_only": "Magnification only\n(control)",
    "texture": "Texture\n(GLCM + LBP)",
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}
LABEL_SET_TEXT = {"five_class": "five classes", "four_class": "four classes (no network)"}

# Reference palette (dataviz skill), validated for these two slots on white: CVD ΔE 26.6,
# normal-vision ΔE 35.2. Orange is below 3:1 against white, so both series are also
# labelled directly, in text ink.
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
COLOR = {"grouped": "#257de0", "image": "#f47230"}
SERIES_TEXT = {"grouped": "split by sample (honest)", "image": "split by image (leaky)"}
OFFSET = {"grouped": -0.17, "image": 0.17}


def draw(summaries: list[LeakageSummary], label_set: str, out_dir: Path) -> list[Path]:
    """Render the figure as SVG and PNG.

    Args:
        summaries: Per-model scores, top to bottom.
        label_set: Label set the scores come from (for the subtitle and file name).
        out_dir: Output directory.

    Returns:
        The paths written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "svg.hashsalt": "dferrite-leakage",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT,
        }
    )
    n_folds = len(summaries[0].grouped)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    jitter = random.Random(0)

    for row, s in enumerate(summaries):
        for scheme, values in (("grouped", s.grouped), ("image", s.image)):
            y = row + OFFSET[scheme]
            mean = s.grouped_mean if scheme == "grouped" else s.image_mean
            std = s.grouped_std if scheme == "grouped" else s.image_std
            ys = [y + jitter.uniform(-0.06, 0.06) for _ in values]
            ax.scatter(
                values, ys, s=30, color=COLOR[scheme], alpha=0.45,
                edgecolors=SURFACE, linewidths=0.8, zorder=2,
            )  # fmt: skip
            ax.plot([mean - std, mean + std], [y, y], color=COLOR[scheme], lw=2.2, zorder=3,
                    solid_capstyle="round")  # fmt: skip
            ax.scatter([mean], [y], s=70, color=COLOR[scheme], edgecolors=SURFACE,
                       linewidths=1.6, zorder=4)  # fmt: skip
        ax.annotate(
            f"{s.inflation:+.2f}", xy=(1.0, row), xycoords=("axes fraction", "data"),
            xytext=(14, 0), textcoords="offset points", va="center", ha="left",
            fontsize=11, fontweight="bold", color=TEXT, annotation_clip=False,
        )  # fmt: skip

    # Direct series labels on the first band (identity never by colour alone).
    first = summaries[0]
    for scheme, values in (("grouped", first.grouped), ("image", first.image)):
        ax.annotate(
            SERIES_TEXT[scheme], xy=(max(values), OFFSET[scheme]), xytext=(10, 0),
            textcoords="offset points", va="center", ha="left", fontsize=9, color=TEXT,
        )  # fmt: skip

    ax.annotate(
        "inflation", xy=(1.0, -0.62), xycoords=("axes fraction", "data"), xytext=(14, 0),
        textcoords="offset points", va="center", ha="left", fontsize=9, color=TEXT_2,
        annotation_clip=False,
    )  # fmt: skip
    ax.set_yticks(range(len(summaries)), [MODEL_LABEL.get(s.model, s.model) for s in summaries])
    ax.set_ylim(len(summaries) - 0.5, -0.75)
    # Left limit from the data (every fold and every mean - std), rounded down to 0.1.
    lowest = min(
        min(*s.grouped, *s.image, s.grouped_mean - s.grouped_std, s.image_mean - s.image_std)
        for s in summaries
    )
    ax.set_xlim(math.floor((lowest - 0.02) * 10) / 10, 1.0)
    ax.set_xlabel("macro-F1 (image level)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    fig.text(0.02, 0.965, "Splitting by image instead of by sample inflates macro-F1",
             fontsize=13, fontweight="bold", color=TEXT, ha="left")  # fmt: skip
    fig.text(
        0.02, 0.925,
        f"UHCSDB, {LABEL_SET_TEXT.get(label_set, label_set)}. Dots: the {n_folds} outer folds "
        "of each split (5-fold CV × 3 seeds; same seeds, different partitions).\n"
        "Bars: mean ± std across folds (fold-to-fold variability, not a confidence interval).",
        fontsize=9, color=TEXT_2, ha="left", va="top", linespacing=1.4,
    )  # fmt: skip
    fig.text(0.02, 0.02, "Source: docs/results/phase2/fold_metrics.csv (experiment E4)",
             fontsize=8, color=TEXT_2, ha="left")  # fmt: skip
    fig.subplots_adjust(left=0.2, right=0.88, top=0.82, bottom=0.13)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "leakage_macro_f1" if label_set == "five_class" else f"leakage_macro_f1_{label_set}"
    paths = [out_dir / f"{stem}.svg", out_dir / f"{stem}.png"]
    fig.savefig(paths[0], facecolor=SURFACE, metadata={"Date": None})
    fig.savefig(paths[1], dpi=200, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return paths


def main() -> None:
    """Parse arguments, read the fold metrics and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold-metrics", type=Path, default=FOLD_METRICS)
    parser.add_argument("--label-set", default="five_class", choices=sorted(LABEL_SET_TEXT))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    summaries = load_leakage(args.fold_metrics, MODELS, args.label_set)
    for s in summaries:
        print(
            f"{s.model:16s} grouped {s.grouped_mean:.3f} ± {s.grouped_std:.3f}   "
            f"image {s.image_mean:.3f} ± {s.image_std:.3f}   inflation {s.inflation:+.3f}"
        )
    for path in draw(summaries, args.label_set, args.out_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
