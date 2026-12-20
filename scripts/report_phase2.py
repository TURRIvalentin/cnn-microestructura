"""Build the E1-E6 result tables (Markdown) from fold metrics and out-of-fold predictions.

All numbers are mean ± std across the 15 outer folds (std = fold-to-fold variability,
not a confidence interval) unless stated otherwise.

Usage:
    python scripts/report_phase2.py > docs/results/phase2/tables_E1-E6.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dferrite.eval.metrics import pooled_confusion
from dferrite.eval.stats import MAGNIFICATION_BIN_LABELS

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
RESULTS = Path("docs/results/phase2")
MODELS = ["mag_only", "texture", "resnet18", "efficientnet_b0", "convnext_tiny"]
MODEL_LABEL = {
    "mag_only": "E1 magnification only",
    "texture": "E2 texture (GLCM+LBP)",
    "resnet18": "E3 ResNet18 (frozen)",
    "efficientnet_b0": "E3 EfficientNet-B0 (frozen)",
    "convnext_tiny": "E3 ConvNeXt-Tiny (frozen)",
}


def pm(values: pd.Series, digits: int = 3) -> str:
    """Format ``mean ± std`` (ddof=1)."""
    v = values.dropna()
    if v.empty:
        return "–"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


def md_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += [
        "| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)
    ]
    return "\n".join(lines)


def select(fm: pd.DataFrame, scheme: str, label_set: str) -> pd.DataFrame:
    """Fold metrics of one scheme and label set."""
    return fm[(fm["scheme"] == scheme) & (fm["label_set"] == label_set)]


def main_table(fm: pd.DataFrame, scheme: str, label_set: str) -> str:
    """Headline metrics per model."""
    rows = []
    for model in MODELS:
        m = select(fm, scheme, label_set)
        m = m[m["model"] == model]
        if m.empty:
            continue
        rows.append(
            {
                "model": MODEL_LABEL[model],
                "balanced accuracy": pm(m["balanced_accuracy"]),
                "macro-F1": pm(m["macro_f1"]),
                "accuracy": pm(m["accuracy"]),
                "patch macro-F1": pm(m["patch_macro_f1"]) if "patch_macro_f1" in m else "–",
                "folds": len(m),
            }
        )
    return md_table(pd.DataFrame(rows))


def per_class_table(fm: pd.DataFrame, scheme: str, label_set: str, classes: list[str]) -> str:
    """Per-class F1 per model."""
    rows = []
    for model in MODELS:
        m = select(fm, scheme, label_set)
        m = m[m["model"] == model]
        if m.empty:
            continue
        rows.append({"model": MODEL_LABEL[model], **{c: pm(m[f"f1[{c}]"], 2) for c in classes}})
    return md_table(pd.DataFrame(rows))


def paired_vs_control(fm: pd.DataFrame, label_set: str, metric: str = "macro_f1") -> str:
    """Per-fold paired differences against the magnification-only control (grouped folds)."""
    g = select(fm, "grouped", label_set)
    control = g[g["model"] == "mag_only"].set_index(["repeat", "fold"])[metric]
    rows = []
    for model in MODELS[1:]:
        m = g[g["model"] == model].set_index(["repeat", "fold"])[metric]
        if m.empty:
            continue
        diff = (m - control).dropna()
        rows.append(
            {
                "model": MODEL_LABEL[model],
                f"Δ {metric} vs magnification only": pm(diff),
                "folds better / total": f"{int((diff > 0).sum())} / {len(diff)}",
            }
        )
    return md_table(pd.DataFrame(rows))


def leakage_table(fm: pd.DataFrame, label_set: str) -> str:
    """Grouped vs image-level CV and the inflation (difference of fold means)."""
    rows = []
    for model in MODELS:
        g = select(fm, "grouped", label_set)
        i = select(fm, "image", label_set)
        g, i = g[g["model"] == model], i[i["model"] == model]
        if g.empty or i.empty:
            continue
        row = {"model": MODEL_LABEL[model]}
        for metric, name in [("macro_f1", "macro-F1"), ("balanced_accuracy", "bal. acc.")]:
            row[f"{name} grouped"] = pm(g[metric])
            row[f"{name} image"] = pm(i[metric])
            row[f"{name} inflation"] = f"{i[metric].mean() - g[metric].mean():+.3f}"
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def magnification_table(mm: pd.DataFrame, label_set: str) -> str:
    """Accuracy per magnification range (grouped folds), with images per range."""
    g = mm[(mm["scheme"] == "grouped") & (mm["label_set"] == label_set)]
    rows = []
    for model in MODELS:
        m = g[g["model"] == model]
        if m.empty:
            continue
        row = {"model": MODEL_LABEL[model]}
        for rng in MAGNIFICATION_BIN_LABELS:
            r = m[m["magnification_range"] == rng]
            if not r.empty:
                row[f"{rng} (n≈{r['n_images'].mean():.0f}/fold)"] = pm(r["accuracy"], 2)
        rows.append(row)
    return md_table(pd.DataFrame(rows).fillna("–"))


def calibration_table(fm: pd.DataFrame, label_set: str) -> str:
    """ECE and Brier before/after temperature scaling (grouped folds)."""
    g = select(fm, "grouped", label_set)
    rows = []
    for model in MODELS:
        m = g[g["model"] == model]
        if m.empty:
            continue
        rows.append(
            {
                "model": MODEL_LABEL[model],
                "ECE": pm(m["ece"]),
                "ECE (temp.)": pm(m["ece_calibrated"]),
                "Brier": pm(m["brier"]),
                "Brier (temp.)": pm(m["brier_calibrated"]),
                "temperature (median)": f"{m['temperature'].median():.2f}",
            }
        )
    return md_table(pd.DataFrame(rows))


def c_table(fm: pd.DataFrame) -> str:
    """How often each C was selected by the inner folds (grouped, five classes)."""
    g = select(fm, "grouped", "five_class")
    counts = g.groupby("model")["C"].value_counts().unstack(fill_value=0)
    counts = counts.reindex([m for m in MODELS if m in counts.index])
    counts.index = [MODEL_LABEL[m] for m in counts.index]
    counts.columns = [f"C={c:g}" for c in counts.columns]
    return md_table(counts.reset_index(names="model"))


def confusion_tables(pred_dir: Path, label_set: str, classes: list[str]) -> str:
    """Row-normalised out-of-fold confusion matrices (grouped), averaged over repeats."""
    parts = []
    for model in MODELS:
        path = pred_dir / f"{model}__grouped__{label_set}.csv"
        if not path.exists():
            continue
        cm = pooled_confusion(pd.read_csv(path), classes)
        table = cm.map(lambda v: f"{v:.2f}").reset_index(names="true \\ predicted")
        parts.append(f"**{MODEL_LABEL[model]}**\n\n{md_table(table)}")
    return "\n\n".join(parts)


def main() -> None:
    """Print every table as Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    label_sets = prereg["evaluation"]["label_sets"]
    fm = pd.read_csv(RESULTS / "fold_metrics.csv")
    mm = pd.read_csv(RESULTS / "magnification_metrics.csv")
    pred_dir = args.data_root / "results" / "phase2" / "predictions"
    np.set_printoptions(precision=3)

    out = ["# Phase 2 — result tables E1–E6 (generated by scripts/report_phase2.py)", ""]
    out.append(
        "Mean ± std across the 15 outer folds (repeated grouped 5-fold CV, seeds 0–2). "
        "The std describes fold-to-fold variability; it is **not** a confidence interval. "
        "Image-level metrics unless stated.\n"
    )
    for label_set in ["five_class", "four_class"]:
        classes = list(label_sets[label_set])
        title = "five classes" if label_set == "five_class" else "four classes (no network)"
        out += [f"## Grouped CV — {title}", "", main_table(fm, "grouped", label_set), ""]
        out += ["### Per-class F1", "", per_class_table(fm, "grouped", label_set, classes), ""]
        out += [
            "### Paired per-fold differences vs the magnification-only control",
            "",
            paired_vs_control(fm, label_set),
            "",
        ]
        out += ["### Accuracy per magnification range", "", magnification_table(mm, label_set), ""]
        out += [f"## Data leakage (E4) — {title}", "", leakage_table(fm, label_set), ""]
        out += [f"## Calibration (E6) — {title}", "", calibration_table(fm, label_set), ""]
        out += [
            f"## Out-of-fold confusion matrices — {title}",
            "",
            "Rows: true class; row-normalised per repeat, averaged over the 3 repeats.",
            "",
            confusion_tables(pred_dir, label_set, classes),
            "",
        ]
    out += ["## Selected C (inner grouped CV, five classes)", "", c_table(fm), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
