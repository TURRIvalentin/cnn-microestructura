"""Amendment 01 (EXPLORATORY, post hoc): E3 linear probes re-run with a wider C grid.

Everything except the C grid is identical to E3 (same features, nested CV, outer folds,
tie rule and temperature fit). Results go to a separate directory and never overwrite
the primary results.

Outputs:
    data/results/phase2/exploratory/predictions/<model>__grouped__<label_set>.csv (git-ignored)
    docs/results/phase2/exploratory/fold_metrics.csv, magnification_metrics.csv
    ./mlruns  (experiment "phase2_exploratory")

Usage:
    python scripts/run_amendment01.py --n-jobs 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.models.features import load_features
from dferrite.models.linear import standardised_logreg
from dferrite.train.cv import FeatureSet, run_nested_cv
from dferrite.train.tracking import log_cv_run, setup_tracking

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
AMENDMENT = Path("configs/experiments/phase2_amendment_01.yaml")
OUT = Path("docs/results/phase2/exploratory")


def main() -> None:
    """Run every (backbone, label set) combination of the amendment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    amendment = yaml.safe_load(AMENDMENT.read_text(encoding="utf-8"))
    if amendment.get("status") != "approved":
        raise SystemExit("amendment 01 is not approved; nothing is run")
    spec = next(c for c in amendment["changes"] if c["id"] == "E3x")
    c_grid = tuple(float(c) for c in spec["C_grid"])
    label_sets = yaml.safe_load(PREREG.read_text(encoding="utf-8"))["evaluation"]["label_sets"]

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    splits = pd.read_csv(args.data_root / cfg.splits.output, dtype={"sample_id": "string"})
    feature_dir = args.data_root / "features" / cfg.name
    pred_dir = args.data_root / "results" / "phase2" / "exploratory" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    setup_tracking("phase2_exploratory")

    folds, mags = [], []
    for backbone in spec["backbones"]:
        X = load_features(feature_dir / backbone, patches)
        fs = FeatureSet(backbone, X, patches["filename"].to_numpy(), standardised_logreg)
        for label_set in spec["label_sets"]:
            start = time.perf_counter()
            result = run_nested_cv(
                fs,
                manifest,
                splits,
                scheme=spec["scheme"],
                classes=list(label_sets[label_set]),
                c_grid=c_grid,
                n_jobs=args.n_jobs,
            )
            keys = {
                "model": backbone,
                "scheme": spec["scheme"],
                "label_set": label_set,
                "analysis": "amendment01_exploratory",
            }
            tag = f"e3x__{backbone}__{spec['scheme']}__{label_set}"
            log_cv_run(tag, {**keys, "C_grid": str(c_grid)}, result.fold_metrics)
            result.predictions.to_csv(pred_dir / f"{tag}.csv", index=False)
            folds.append(result.fold_metrics.assign(**keys))
            mags.append(result.magnification_metrics.assign(**keys))
            m = result.fold_metrics
            print(
                f"{tag}: macro_f1 {m['macro_f1'].mean():.3f} ± {m['macro_f1'].std():.3f} | "
                f"C chosen {m['C'].value_counts().sort_index().to_dict()} | "
                f"{(time.perf_counter() - start) / 60:.1f} min",
                flush=True,
            )
    pd.concat(folds, ignore_index=True).to_csv(OUT / "fold_metrics.csv", index=False)
    pd.concat(mags, ignore_index=True).to_csv(OUT / "magnification_metrics.csv", index=False)


if __name__ == "__main__":
    main()
