"""E7 — fine-tuning of the E3 candidate backbone (pre-registered), resumable per fold.

The candidate is chosen by the pre-registered rule from the E3 results (highest mean
five-class grouped macro-F1; differences < 0.005 go to the smaller model). It is
fine-tuned on the 5 grouped folds of repeat 0 with the frozen hyperparameters.

Re-launching resumes each fold from its last complete epoch
(data/checkpoints/E7/<backbone>/fold<k>/last.pt) and skips finished folds.

Outputs:
    data/checkpoints/E7/<backbone>/fold<k>/      last.pt, predictions.csv, metrics.json,
                                                 magnification.csv          (git-ignored)
    docs/results/phase2/e7_fold_metrics.csv, e7_magnification_metrics.csv,
    e7_training_history.csv
    ./mlruns

Usage:
    python scripts/run_e7.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.data.patches import load_grayscale
from dferrite.data.splits import iter_folds
from dferrite.eval.metrics import (
    aggregate_by_image,
    brier_score,
    classification_metrics,
    expected_calibration_error,
    metrics_by_magnification,
)
from dferrite.eval.scale import rescale_usable
from dferrite.models.backbones import (
    create_backbone,
    fetch_weights,
    load_backbone_specs,
    normalisation,
)
from dferrite.models.features import iter_image_patches
from dferrite.train.cv import inner_seed
from dferrite.train.finetune import (
    FinetuneConfig,
    predict_logits,
    seed_everything,
    train_fold,
)
from dferrite.train.tracking import log_cv_run, setup_tracking

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
BACKBONES = Path("configs/models/backbones.yaml")
RESULTS = Path("docs/results/phase2")
E3_MODELS = ("resnet18", "efficientnet_b0", "convnext_tiny")
TIE_MARGIN = 0.005
LABEL_SET, SCHEME, REPEAT = "five_class", "grouped", 0


def select_candidate(fold_metrics: pd.DataFrame, sizes: dict[str, int]) -> tuple[str, pd.Series]:
    """Apply the pre-registered E7 candidate rule to the E3 results."""
    e3 = fold_metrics[
        fold_metrics["model"].isin(E3_MODELS)
        & (fold_metrics["scheme"] == SCHEME)
        & (fold_metrics["label_set"] == LABEL_SET)
    ]
    means = e3.groupby("model")["macro_f1"].mean().sort_values(ascending=False)
    tied = means[means >= means.iloc[0] - TIE_MARGIN].index
    return min(tied, key=lambda m: sizes[m]), means


def log(message: str) -> None:
    """Timestamped progress line."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    """Fine-tune the candidate on every fold of repeat 0 and store the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    e7 = next(e for e in prereg["experiments"] if e["id"] == "E7")
    cfg = FinetuneConfig.from_preregistration(e7)
    classes = list(prereg["evaluation"]["label_sets"][LABEL_SET])
    specs = load_backbone_specs(BACKBONES)

    backbone, means = select_candidate(
        pd.read_csv(RESULTS / "fold_metrics.csv"), {k: s.size_bytes for k, s in specs.items()}
    )
    log("E3 five-class grouped macro-F1: " + ", ".join(f"{m} {v:.4f}" for m, v in means.items()))
    log(f"candidate by the pre-registered rule: {backbone}")
    if backbone == "convnext_tiny":
        raise SystemExit("candidate is convnext_tiny: the pre-registration requires asking first")
    log(f"config: {cfg}")

    data_cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / data_cfg.manifest)
    patches = pd.read_csv(args.data_root / data_cfg.patches.output)
    splits = pd.read_csv(args.data_root / data_cfg.splits.output, dtype={"sample_id": "string"})
    image_root = args.data_root / data_cfg.image_root
    label_of = dict(zip(manifest["filename"], manifest["label"], strict=True))
    mag_of = dict(zip(manifest["filename"], manifest["magnification"], strict=True))
    table = splits[
        (splits["scheme"] == SCHEME)
        & (splits["repeat"] == REPEAT)
        & splits["filename"].isin(manifest.loc[manifest["label"].isin(classes), "filename"])
    ]
    split_seed = int(table["seed"].iloc[0])
    spec = specs[backbone]
    weights = fetch_weights(spec)
    root = args.data_root / "checkpoints" / "E7" / backbone

    for repeat, fold, train, val in iter_folds(table, SCHEME):  # type: ignore[arg-type]
        fold_dir = root / f"fold{fold}"
        if (fold_dir / "metrics.json").exists():
            log(f"fold {fold}: done, skipped")
            continue
        seed = inner_seed(split_seed, fold)
        log(f"fold {fold}: seed {seed}, {len(train)} train / {len(val)} val images")
        start = time.perf_counter()

        seed_everything(seed)
        model = create_backbone(spec, weights, num_classes=0)
        model.reset_classifier(len(classes))
        mean, std = normalisation(model)
        train_files = train["filename"].tolist()
        images = [
            rescale_usable(load_grayscale(image_root / f), data_cfg.crop, 1.0) for f in train_files
        ]
        labels = np.array([classes.index(label_of[f]) for f in train_files])
        result = train_fold(
            model,
            images,
            labels,
            len(classes),
            cfg,
            seed,
            fold_dir,
            mean,
            std,
            log=lambda m, k=fold: log(f"fold {k}: {m}"),
        )

        val_index = patches[patches["filename"].isin(val["filename"])]
        row_files, logits = [], []
        for filename, image_patches in iter_image_patches(val_index, image_root):
            logits.append(predict_logits(result.model, image_patches, mean, std))
            row_files.extend([filename] * len(image_patches))
        files, probs = aggregate_by_image(np.array(row_files), np.concatenate(logits))
        y_true = np.array([label_of[f] for f in files])
        y_idx = np.array([classes.index(y) for y in y_true])
        y_pred = np.array([classes[i] for i in probs.argmax(axis=1)])
        metrics = classification_metrics(y_true, y_pred, classes)
        metrics.update(
            {
                "ece": expected_calibration_error(probs, y_idx),
                "brier": brier_score(probs, y_idx),
                "n_train_images": len(train_files),
                "n_val_images": len(files),
                "repeat": repeat,
                "fold": fold,
                "seed": seed,
                "minutes": (time.perf_counter() - start) / 60,
                "resumed_from_epoch": result.resumed_from_epoch,
            }
        )
        preds = pd.DataFrame({"filename": files, "y_true": y_true, "y_pred": y_pred})
        for j, c in enumerate(classes):
            preds[f"p[{c}]"] = probs[:, j]
        mags = np.array([mag_of[f] for f in files])
        metrics_by_magnification(y_true, y_pred, mags).assign(repeat=repeat, fold=fold).to_csv(
            fold_dir / "magnification.csv", index=False
        )
        preds.assign(repeat=repeat, fold=fold).to_csv(fold_dir / "predictions.csv", index=False)
        # metrics.json last: its presence marks the fold as finished
        (fold_dir / "metrics.json").write_text(
            json.dumps({"metrics": metrics, "history": result.history}, indent=2),
            encoding="utf-8",
        )
        log(
            f"fold {fold}: macro_f1 {metrics['macro_f1']:.3f}, "
            f"bal_acc {metrics['balanced_accuracy']:.3f} ({metrics['minutes']:.0f} min)"
        )

    records = [
        json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        for d in sorted(root.glob("fold*"))
    ]
    folds = pd.DataFrame([r["metrics"] for r in records]).sort_values("fold")
    history = pd.concat(
        [pd.DataFrame(r["history"]).assign(fold=r["metrics"]["fold"]) for r in records]
    )
    keys = {"model": backbone, "experiment": "E7", "scheme": SCHEME, "label_set": LABEL_SET}
    folds.assign(**keys).to_csv(RESULTS / "e7_fold_metrics.csv", index=False)
    history.to_csv(RESULTS / "e7_training_history.csv", index=False)
    pd.concat([pd.read_csv(d / "magnification.csv") for d in sorted(root.glob("fold*"))]).assign(
        **keys
    ).to_csv(RESULTS / "e7_magnification_metrics.csv", index=False)

    setup_tracking("phase2")
    params = {**keys, "repeat": REPEAT, **{k: str(v) for k, v in vars(cfg).items()}}
    log_cv_run(f"e7__{backbone}__{SCHEME}__{LABEL_SET}", params, folds.drop(columns=["seed"]))
    log(
        f"E7 {backbone}: macro_f1 {folds['macro_f1'].mean():.3f} ± {folds['macro_f1'].std():.3f}"
        f" over {len(folds)} folds"
    )


if __name__ == "__main__":
    main()
