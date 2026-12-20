"""Fit the deployment candidate: frozen ResNet18 embeddings + logistic regression (E3).

The probe is fitted on every image with the pre-registered E3 procedure (C from the
pre-registered grid by grouped 3-fold CV, temperature on the out-of-fold logits of
that C). The declared performance is the E3 cross-validation result, not this fit.
Temperature scaling is kept only if it lowered the ECE in the E3 cross-validation.

Outputs (git-ignored; models are never committed):
    data/models/<name>/probe.joblib     sklearn pipeline (StandardScaler + LogisticRegression)
    data/models/<name>/model.json       metadata: backbone, preprocessing, C, temperature,
                                        declared CV metrics, versions, data fingerprint

Usage:
    python scripts/train_final.py
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.models.backbones import load_backbone_specs
from dferrite.models.features import index_fingerprint, load_features
from dferrite.models.linear import standardised_logreg
from dferrite.train.cv import FeatureSet, fit_final_probe
from dferrite.train.tracking import git_commit

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
BACKBONES = Path("configs/models/backbones.yaml")
FOLD_METRICS = Path("docs/results/phase2/fold_metrics.csv")
BACKBONE, LABEL_SET, SCHEME = "resnet18", "five_class", "grouped"
SELECTION_SEED = 0


def summary(values: pd.Series) -> dict[str, float]:
    """Mean and std (ddof=1) across folds."""
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1))}


def main() -> None:
    """Fit and save the deployment probe with its metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--name", default="resnet18_logreg_v1")
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    classes = list(prereg["evaluation"]["label_sets"][LABEL_SET])
    c_grid = tuple(float(c) for c in prereg["logistic_regression"]["C_grid"])
    spec = load_backbone_specs(BACKBONES)[BACKBONE]

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    X = load_features(args.data_root / "features" / cfg.name / BACKBONE, patches)
    fs = FeatureSet(BACKBONE, X, patches["filename"].to_numpy(), standardised_logreg)

    folds = pd.read_csv(FOLD_METRICS)
    cv = folds[
        (folds["model"] == BACKBONE)
        & (folds["scheme"] == SCHEME)
        & (folds["label_set"] == LABEL_SET)
    ]
    ece_gain = cv["ece_calibrated"] - cv["ece"]
    use_temperature = bool(ece_gain.mean() < 0)

    probe = fit_final_probe(fs, manifest, classes=classes, c_grid=c_grid, seed=SELECTION_SEED)
    temperature = probe.temperature if use_temperature else 1.0

    metrics = ["balanced_accuracy", "macro_f1", "accuracy", "ece", "ece_calibrated", "brier"]
    metrics += [f"f1[{c}]" for c in classes]
    metadata = {
        "name": args.name,
        "created": date.today().isoformat(),
        "git_commit": git_commit(),
        "task": "primary microconstituent classification of SEM micrographs (UHCSDB)",
        "classes": classes,
        "backbone": {
            "timm_name": spec.timm_name,
            "hf_repo": spec.hf_repo,
            "revision": spec.revision,
            "weights_sha256": spec.sha256,
            "frozen": True,
            "embedding": "global average pool (num_classes=0), eval mode",
        },
        "preprocessing": {
            "grayscale": True,
            "crop": {
                "top": cfg.crop.top,
                "bottom": cfg.crop.bottom,
                "left": cfg.crop.left,
                "right": cfg.crop.right,
            },
            "patch_size": cfg.patches.size,
            "patch_grid": (
                "fewest patches covering the usable area, evenly spaced (3x3 for 645x484)"
            ),
            "resolution": "native, no resizing",
            "channels": "grey replicated to 3, ImageNet mean/std of the backbone",
            "aggregation": "mean of patch softmax probabilities per image",
        },
        "classifier": {
            "type": "StandardScaler + LogisticRegression(lbfgs, class_weight=balanced)",
            "C": probe.C,
            "C_grid": list(c_grid),
            "C_selection": (
                f"grouped 3-fold CV on all images, image-level macro-F1, seed {SELECTION_SEED}"
            ),
            "inner_macro_f1": {str(k): v for k, v in probe.inner_scores.items()},
        },
        "temperature": {
            "value": temperature,
            "fitted_value": probe.temperature,
            "applied": use_temperature,
            "rule": "applied only if it lowered the mean ECE in the E3 cross-validation",
            "cv_ece_change": {
                **summary(ece_gain),
                "folds_improved": int((ece_gain < 0).sum()),
                "folds": len(ece_gain),
            },
        },
        "training_data": {
            "dataset": cfg.name,
            "n_images": probe.n_images,
            "n_patches": probe.n_rows,
            "n_samples": int(manifest["sample_id"].nunique()),
            "images_per_class": manifest["label"].value_counts().to_dict(),
            "patch_index_sha256": index_fingerprint(patches),
        },
        "declared_performance": {
            "source": (
                "E3 primary results: repeated grouped 5-fold CV by sample, seeds 0-2, 15 folds"
            ),
            "note": (
                "mean ± std across folds; std is fold-to-fold variability, "
                "not a confidence interval"
            ),
            "metrics": {m: summary(cv[m]) for m in metrics},
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    out = args.data_root / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(probe.model, out / "probe.joblib")
    (out / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"{args.name}: C={probe.C}, temperature={temperature:.3f} (applied={use_temperature}), "
        f"{probe.n_images} images / {probe.n_rows} patches -> {out}"
    )
    print(
        "declared CV macro-F1 "
        f"{cv['macro_f1'].mean():.3f} ± {cv['macro_f1'].std():.3f}, ECE "
        f"{cv['ece_calibrated' if use_temperature else 'ece'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
