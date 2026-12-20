"""Coverage and accuracy implied by the API's low-confidence threshold (cross-validation).

Uses the E3 out-of-fold predictions of the deployment procedure (ResNet18 frozen +
logistic regression, grouped CV, five classes, temperature-scaled probabilities ``p_cal``)
over the 3 repeats x 5 folds. For each fold:

    coverage            share of images whose top probability is >= threshold
    accuracy_confident  accuracy on those images
    accuracy_flagged    accuracy on the images flagged as low confidence
    accuracy_all        accuracy on every image

Reported as mean +/- std over the 15 folds. The threshold used by the API (0.6) was fixed
before this analysis; other thresholds are listed for context only and are not used to
change it.

Outputs:
    docs/results/phase4/confidence_operating_point.csv   (per fold and threshold)
    docs/results/phase4/decision_rule_metrics.csv        (per fold, raw vs calibrated argmax)
    docs/results/phase4/confidence_operating_point.md    (summary tables)

Usage:
    python scripts/confidence_operating_point.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dferrite.eval.report import md_table, pm
from dferrite.infer.predict import DEFAULT_LOW_CONFIDENCE

CONTEXT_THRESHOLDS = (0.5, 0.7, 0.8, 0.9)


def operating_points(preds: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Per-fold coverage and accuracies for every threshold."""
    cols = [c for c in preds.columns if c.startswith("p_cal[")]
    classes = [c[len("p_cal[") : -1] for c in cols]
    probs = preds[cols].to_numpy()
    top = probs.max(axis=1)
    pred = np.array(classes)[probs.argmax(axis=1)]
    correct = pred == preds["y_true"].to_numpy()
    rows = []
    for (repeat, fold), idx in preds.groupby(["repeat", "fold"]).indices.items():
        for t in thresholds:
            confident = top[idx] >= t
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "threshold": t,
                    "n_images": len(idx),
                    "coverage": confident.mean(),
                    "accuracy_confident": correct[idx][confident].mean()
                    if confident.any()
                    else np.nan,
                    "accuracy_flagged": correct[idx][~confident].mean()
                    if (~confident).any()
                    else np.nan,
                    "accuracy_all": correct[idx].mean(),
                }
            )
    return pd.DataFrame(rows)


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std over folds for every threshold (NaN folds are dropped and counted)."""
    rows = []
    for t, g in per_fold.groupby("threshold"):
        rows.append(
            {
                "threshold": f"{t:.1f}" + (" (API)" if t == DEFAULT_LOW_CONFIDENCE else ""),
                "coverage": pm(g["coverage"]),
                "accuracy_confident": pm(g["accuracy_confident"].dropna()),
                "accuracy_flagged": pm(g["accuracy_flagged"].dropna())
                + (
                    f" ({g['accuracy_flagged'].isna().sum()} folds with none)"
                    if g["accuracy_flagged"].isna().any()
                    else ""
                ),
                "accuracy_all": pm(g["accuracy_all"]),
            }
        )
    return pd.DataFrame(rows)


def decision_rules(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-fold metrics of the argmax of raw (declared) and temperature-scaled (API) means.

    Temperature is applied per patch before averaging, so the two argmaxes can differ.
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score

    rows = []
    for prefix, rule in (("p[", "declared (argmax of p)"), ("p_cal[", "API (argmax of p_cal)")):
        cols = [c for c in preds.columns if c.startswith(prefix)]
        classes = np.array([c[len(prefix) : -1] for c in cols])
        pred = classes[preds[cols].to_numpy().argmax(axis=1)]
        for (repeat, fold), idx in preds.groupby(["repeat", "fold"]).indices.items():
            y, yhat = preds["y_true"].to_numpy()[idx], pred[idx]
            rows.append(
                {
                    "rule": rule,
                    "repeat": repeat,
                    "fold": fold,
                    "macro_f1": f1_score(y, yhat, average="macro", labels=classes),
                    "balanced_accuracy": balanced_accuracy_score(y, yhat),
                    "accuracy": float((y == yhat).mean()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Compute and write the operating-point tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/phase4"))
    args = parser.parse_args()

    path = args.data_root / "results/phase2/predictions/resnet18__grouped__five_class.csv"
    preds = pd.read_csv(path)
    thresholds = sorted({DEFAULT_LOW_CONFIDENCE, *CONTEXT_THRESHOLDS})
    per_fold = operating_points(preds, thresholds)
    n_folds = per_fold[["repeat", "fold"]].drop_duplicates().shape[0]

    rules = decision_rules(preds)
    rules_table = pd.DataFrame(
        [
            {
                "decision rule": rule,
                **{m: pm(g[m]) for m in ("macro_f1", "balanced_accuracy", "accuracy")},
            }
            for rule, g in rules.groupby("rule", sort=False)
        ]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(args.out / "confidence_operating_point.csv", index=False)
    rules.to_csv(args.out / "decision_rule_metrics.csv", index=False)
    text = (
        "# Low-confidence operating point (E3 out-of-fold, grouped CV, five classes)\n\n"
        f"Mean ± std over {n_folds} folds (3 repeats × 5 folds); temperature-scaled "
        "probabilities. A prediction is *confident* when its top probability is ≥ the "
        f"threshold. The API threshold ({DEFAULT_LOW_CONFIDENCE}) was fixed beforehand; the "
        "other rows are context only.\n\n"
        + md_table(summarise(per_fold))
        + "\n\n## Decision rule\n\nThe pre-registered metrics take the argmax of the raw "
        "patch-averaged probabilities; the API takes the argmax of the temperature-scaled "
        "ones (temperature applied per patch, then averaged), which can change a few "
        "predictions. Same folds, mean ± std:\n\n" + md_table(rules_table) + "\n"
    )
    (args.out / "confidence_operating_point.md").write_text(text, encoding="utf-8")
    print(f"wrote {args.out / 'confidence_operating_point.md'}")


if __name__ == "__main__":
    main()
