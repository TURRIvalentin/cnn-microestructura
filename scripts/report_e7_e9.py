"""Build the E7 (fine-tuning) and E9 (scale sensitivity) result tables in Markdown.

E7 is compared with its own E3 linear probe on the same 5 folds (repeat 0) through
paired per-fold differences. E9 reports metric(scaled) - metric(native) per fold.
mean ± std is fold-to-fold variability, not a confidence interval.

Usage:
    python scripts/report_e7_e9.py > docs/results/phase2/tables_E7_E9.md
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from dferrite.eval.metrics import pooled_confusion
from dferrite.eval.report import md_table, pm
from dferrite.eval.stats import MAGNIFICATION_BIN_LABELS

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
RESULTS = Path("docs/results/phase2")
PREDICTIONS = Path("data/results/phase2/predictions")
CHECKPOINTS = Path("data/checkpoints/E7")
F3 = "{:.3f}".format
TRUE_VS_PRED = "true \\ predicted"
METRICS = ["balanced_accuracy", "macro_f1", "accuracy"]


def paired(a: pd.Series, b: pd.Series) -> tuple[str, str]:
    """``mean ± std`` of ``a - b`` (aligned by index) and ``wins / n``."""
    d = (a - b).dropna()
    return pm(d), f"{int((d > 0).sum())} / {len(d)}"


def e7_section(classes: list[str]) -> str:
    """Tables comparing E7 with its E3 probe on repeat 0."""
    e7 = pd.read_csv(RESULTS / "e7_fold_metrics.csv")
    backbone = str(e7["model"].iloc[0])
    fm = pd.read_csv(RESULTS / "fold_metrics.csv")
    e3 = fm[
        (fm["model"] == backbone)
        & (fm["scheme"] == "grouped")
        & (fm["label_set"] == "five_class")
        & (fm["repeat"] == 0)
    ]
    e7, e3 = e7.set_index("fold").sort_index(), e3.set_index("fold").sort_index()
    out = [f"## E7 — fine-tuned {backbone} vs its E3 linear probe (repeat 0, 5 folds)\n"]

    rows = []
    for name, frame in (("E3 probe (frozen)", e3), ("E7 fine-tuned", e7)):
        rows.append(
            {
                "model": name,
                **{m: pm(frame[m]) for m in METRICS},
                "ECE (no temp.)": pm(frame["ece"]),
                "Brier (no temp.)": pm(frame["brier"]),
            }
        )
    diff_row = {"model": "Δ (E7 − E3), paired"}
    for m in [*METRICS, "ece", "brier"]:
        key = m if m in METRICS else f"{m.upper() if m == 'ece' else 'Brier'} (no temp.)"
        diff_row[key] = paired(e7[m], e3[m])[0]
    rows.append(diff_row)
    out.append(md_table(pd.DataFrame(rows)))

    out.append("\n### Per fold\n")
    per_fold = pd.DataFrame(
        {
            "fold": e7.index,
            "E3 macro-F1": e3["macro_f1"].map(F3).to_numpy(),
            "E7 macro-F1": e7["macro_f1"].map(F3).to_numpy(),
            "Δ macro-F1": (e7["macro_f1"] - e3["macro_f1"]).map(F3).to_numpy(),
            "E3 bal. acc.": e3["balanced_accuracy"].map(F3).to_numpy(),
            "E7 bal. acc.": e7["balanced_accuracy"].map(F3).to_numpy(),
            "Δ bal. acc.": (e7["balanced_accuracy"] - e3["balanced_accuracy"]).map(F3).to_numpy(),
        }
    )
    out.append(md_table(per_fold))
    wins = [f"{m}: E7 better in {paired(e7[m], e3[m])[1]} folds" for m in METRICS]
    out.append("\n" + "; ".join(wins) + ".")

    out.append("\n### Per-class F1\n")
    rows = [
        {"model": name, **{c: pm(frame[f"f1[{c}]"], 2) for c in classes}}
        for name, frame in (("E3 probe (frozen)", e3), ("E7 fine-tuned", e7))
    ]
    rows.append(
        {"model": "Δ (E7 − E3)", **{c: paired(e7[f"f1[{c}]"], e3[f"f1[{c}]"])[0] for c in classes}}
    )
    out.append(md_table(pd.DataFrame(rows)))

    out.append("\n### Accuracy per magnification range\n")
    mag3 = pd.read_csv(RESULTS / "magnification_metrics.csv")
    mag3 = mag3[
        (mag3["model"] == backbone)
        & (mag3["scheme"] == "grouped")
        & (mag3["label_set"] == "five_class")
        & (mag3["repeat"] == 0)
    ]
    mag7 = pd.read_csv(RESULTS / "e7_magnification_metrics.csv")
    rows = []
    for name, frame in (("E3 probe (frozen)", mag3), ("E7 fine-tuned", mag7)):
        row = {"model": name}
        for rng in MAGNIFICATION_BIN_LABELS:
            r = frame[frame["magnification_range"] == rng]
            if not r.empty:
                row[f"{rng} (n≈{r['n_images'].mean():.0f}/fold)"] = pm(r["accuracy"], 2)
        rows.append(row)
    out.append(md_table(pd.DataFrame(rows).fillna("–")))

    out.append("\n### Out-of-fold confusion matrices (repeat 0, row-normalised)\n")
    e3_preds = pd.read_csv(PREDICTIONS / f"{backbone}__grouped__five_class.csv")
    e7_preds = pd.concat(
        pd.read_csv(p) for p in sorted((CHECKPOINTS / backbone).glob("fold*/predictions.csv"))
    )
    for name, preds in (
        ("E3 probe (frozen)", e3_preds[e3_preds["repeat"] == 0]),
        ("E7 fine-tuned", e7_preds),
    ):
        cm = pooled_confusion(preds, classes).map(lambda v: f"{v:.2f}")
        table = md_table(cm.reset_index(names=TRUE_VS_PRED))
        out.append(f"**{name}**\n\n{table}\n")

    out.append("### Training history (mean ± std across folds)\n")
    hist = pd.read_csv(RESULTS / "e7_training_history.csv")
    rows = [
        {
            "epoch": int(epoch),
            "train loss": pm(g["train_loss"]),
            "train accuracy (augmented crops)": pm(g["train_accuracy"]),
        }
        for epoch, g in hist.groupby("epoch")
    ]
    out.append(md_table(pd.DataFrame(rows)))
    out.append(f"\nCPU time per fold: {pm(e7['minutes'], 1)} min.")
    return "\n".join(out)


def e9_section() -> str:
    """Tables of the scale-sensitivity experiment."""
    fm = pd.read_csv(RESULTS / "e9_fold_metrics.csv")
    mag = pd.read_csv(RESULTS / "e9_magnification_metrics.csv")
    out = ["## E9 — scale sensitivity of the ResNet18 linear probe (15 folds)\n"]
    out.append(
        "Validation images rescaled by s and re-gridded; the probe (trained at native scale, "
        "same C and temperature) is unchanged. s = 1.0 is the native E3 result, reproduced "
        "exactly by the refit.\n"
    )
    for label_set, frame in fm.groupby("label_set", sort=False):
        native = frame[frame["scale"] == 1.0].set_index(["repeat", "fold"])
        rows = []
        for s, g in frame.groupby("scale"):
            g = g.set_index(["repeat", "fold"])
            row = {
                "scale": s,
                **{m: pm(g[m]) for m in METRICS},
                "ECE (temp.)": pm(g["ece_calibrated"]),
            }
            if s != 1.0:
                for m in ("balanced_accuracy", "macro_f1"):
                    d = (g[m] - native[m]).dropna()
                    row[f"Δ {m}"] = pm(d)
                    row[f"{m} worse"] = f"{int((d < 0).sum())} / {len(d)}"
            rows.append(row)
        out.append(f"### {label_set}\n")
        out.append(md_table(pd.DataFrame(rows).fillna("–")))

        out.append(
            f"\n**Δ accuracy per magnification range of the original image ({label_set})**\n"
        )
        m = mag[mag["label_set"] == label_set]
        base = m[m["scale"] == 1.0].set_index(["magnification_range", "repeat", "fold"])["accuracy"]
        rows = []
        for s in sorted(m["scale"].unique()):
            if s == 1.0:
                continue
            cur = m[m["scale"] == s].set_index(["magnification_range", "repeat", "fold"])[
                "accuracy"
            ]
            d = (cur - base).dropna()
            row = {"scale": s}
            for rng in MAGNIFICATION_BIN_LABELS:
                if rng in d.index.get_level_values(0):
                    row[rng] = pm(d.loc[rng], 2)
            rows.append(row)
        out.append(md_table(pd.DataFrame(rows).fillna("–")) + "\n")
    return "\n".join(out)


def main() -> None:
    """Print the Markdown tables."""
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    classes = list(prereg["evaluation"]["label_sets"]["five_class"])
    print("# Phase 2 — result tables E7 and E9 (generated by scripts/report_e7_e9.py)\n")
    print(
        "mean ± std across folds describes fold-to-fold variability; it is **not** a confidence "
        "interval. Image-level metrics.\n"
    )
    print(e9_section())
    print()
    print(e7_section(classes))


if __name__ == "__main__":
    main()
