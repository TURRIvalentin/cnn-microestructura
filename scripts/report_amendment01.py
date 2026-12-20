"""Tables for amendment 01 (EXPLORATORY): wider C grid vs the primary E3 probes.

Usage:
    python scripts/report_amendment01.py > docs/results/phase2/exploratory/tables_amendment01.md
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dferrite.eval.report import md_table, pm

PRIMARY = Path("docs/results/phase2/fold_metrics.csv")
EXPLORATORY = Path("docs/results/phase2/exploratory/fold_metrics.csv")
KEYS = ["model", "label_set", "repeat", "fold"]
LABEL = {
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def main() -> None:
    """Print paired comparisons and C-selection counts."""
    ex = pd.read_csv(EXPLORATORY)
    pr = pd.read_csv(PRIMARY)
    pr = pr[pr["model"].isin(ex["model"].unique()) & (pr["scheme"] == "grouped")]
    merged = ex.merge(pr, on=KEYS, suffixes=("_x", "_p"))
    grid = sorted(ex["C"].unique().tolist() + [1e-4, 1e-3])
    grid = sorted(set(grid))

    print("# Amendment 01 — EXPLORATORY: wider C grid for the E3 linear probes\n")
    print(
        "Post hoc analysis (decided after seeing E1-E6). Primary results are unchanged. "
        "mean ± std across the 15 grouped outer folds; std is fold-to-fold variability, not a "
        "confidence interval. Δ = wider grid − primary grid, paired by fold; no significance "
        "claims.\n"
    )
    for label_set, frame in merged.groupby("label_set", sort=False):
        rows = []
        for model, g in frame.groupby("model", sort=False):
            d_f1 = g["macro_f1_x"] - g["macro_f1_p"]
            d_ba = g["balanced_accuracy_x"] - g["balanced_accuracy_p"]
            rows.append(
                {
                    "model": LABEL[model],
                    "macro-F1 primary": pm(g["macro_f1_p"]),
                    "macro-F1 wider grid": pm(g["macro_f1_x"]),
                    "Δ macro-F1": pm(d_f1),
                    "folds better / same / worse": (
                        f"{(d_f1 > 1e-12).sum()} / {(d_f1.abs() <= 1e-12).sum()} / "
                        f"{(d_f1 < -1e-12).sum()}"
                    ),
                    "Δ balanced accuracy": pm(d_ba),
                    "ECE (temp.) wider grid": pm(g["ece_calibrated_x"]),
                    "Δ ECE (temp.)": pm(g["ece_calibrated_x"] - g["ece_calibrated_p"]),
                }
            )
        print(f"## {label_set}\n")
        print(md_table(pd.DataFrame(rows)))
        counts = (
            frame.groupby("model", sort=False)["C_x"]
            .value_counts()
            .unstack(fill_value=0)
            .reindex(columns=grid, fill_value=0)
        )
        counts.columns = [f"C={c:g}" for c in counts.columns]
        counts.index = [LABEL[m] for m in counts.index]
        print(f"\n**Selected C per outer fold ({label_set}, wider grid)**\n")
        print(md_table(counts.reset_index(names="model")))
        print()


if __name__ == "__main__":
    main()
