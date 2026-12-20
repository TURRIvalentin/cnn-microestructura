"""Run the pre-registered linear-model experiments (E1-E6) with nested CV.

Every (model, scheme, label set) combination is one nested-CV run over the 15 outer
folds. Settings (label sets, C grid) are read from the frozen pre-registration.
Finished combinations are skipped unless --force, so the script can be resumed.

Outputs:
    data/results/phase2/predictions/<model>__<scheme>__<label_set>.csv   (git-ignored)
    docs/results/phase2/fold_metrics.csv and magnification_metrics.csv   (committed)
    ./mlruns                                                             (git-ignored)

Usage:
    python scripts/run_phase2.py --models mag_only texture resnet18 --n-jobs 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.models.features import load_features
from dferrite.models.linear import (
    C_GRID,
    magnification_spline_logreg,
    standardised_logreg,
)
from dferrite.train.cv import FeatureSet, run_nested_cv
from dferrite.train.tracking import log_cv_run, setup_tracking

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
ALL_MODELS = ["mag_only", "texture", "resnet18", "efficientnet_b0", "convnext_tiny"]
RESULTS = Path("docs/results/phase2")


def build_feature_set(
    name: str, manifest: pd.DataFrame, patches: pd.DataFrame, feature_dir: Path
) -> FeatureSet:
    """Feature rows for one model: one row per image (E1) or per patch (E2, E3)."""
    if name == "mag_only":
        X = np.log10(manifest["magnification"].to_numpy(dtype=float))[:, None]
        return FeatureSet(name, X, manifest["filename"].to_numpy(), magnification_spline_logreg)
    X = load_features(feature_dir / name, patches)
    return FeatureSet(name, X, patches["filename"].to_numpy(), standardised_logreg)


def append_csv(path: Path, frame: pd.DataFrame, keys: dict[str, str]) -> None:
    """Replace the rows of ``keys`` in a results CSV with ``frame``."""
    frame = frame.assign(**keys)
    if path.exists():
        old = pd.read_csv(path)
        mask = np.ones(len(old), dtype=bool)
        for k, v in keys.items():
            mask &= old[k].astype(str) == v
        frame = pd.concat([old[~mask], frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def main() -> None:
    """Run the requested combinations and store predictions, metrics and MLflow runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--schemes", nargs="+", default=["grouped", "image"])
    parser.add_argument("--label-sets", nargs="+", default=["five_class", "four_class"])
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    label_sets = prereg["evaluation"]["label_sets"]
    c_grid = tuple(float(c) for c in prereg["logistic_regression"]["C_grid"])
    if c_grid != C_GRID:
        raise SystemExit(f"C grid {C_GRID} differs from the pre-registration {c_grid}")

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    splits = pd.read_csv(args.data_root / cfg.splits.output, dtype={"sample_id": "string"})
    feature_dir = args.data_root / "features" / cfg.name
    pred_dir = args.data_root / "results" / "phase2" / "predictions"
    setup_tracking("phase2")

    for model_name in args.models:
        fs = build_feature_set(model_name, manifest, patches, feature_dir)
        for scheme in args.schemes:
            for label_set in args.label_sets:
                tag = f"{model_name}__{scheme}__{label_set}"
                pred_path = pred_dir / f"{tag}.csv"
                if pred_path.exists() and not args.force:
                    print(f"skip {tag} (done)")
                    continue
                start = time.perf_counter()
                classes = list(label_sets[label_set])
                result = run_nested_cv(
                    fs,
                    manifest,
                    splits,
                    scheme=scheme,
                    classes=classes,
                    c_grid=c_grid,
                    n_jobs=args.n_jobs,
                )
                keys = {"model": model_name, "scheme": scheme, "label_set": label_set}
                append_csv(RESULTS / "fold_metrics.csv", result.fold_metrics, keys)
                append_csv(
                    RESULTS / "magnification_metrics.csv", result.magnification_metrics, keys
                )
                log_cv_run(tag, {**keys, "n_features": fs.X.shape[1]}, result.fold_metrics)
                pred_path.parent.mkdir(parents=True, exist_ok=True)
                result.predictions.to_csv(pred_path, index=False)
                m = result.fold_metrics
                minutes = (time.perf_counter() - start) / 60
                print(
                    f"{tag}: macro_f1 {m['macro_f1'].mean():.3f} ± {m['macro_f1'].std():.3f} | "
                    f"bal_acc {m['balanced_accuracy'].mean():.3f} ± "
                    f"{m['balanced_accuracy'].std():.3f} | {minutes:.1f} min"
                )


if __name__ == "__main__":
    main()
