"""E9 — scale sensitivity of the ResNet18 linear probe (pre-registered).

For every grouped outer fold (15) and label set, the fold's E3 probe is refitted
on the native training patches with the C and temperature recorded by E3 (the
fit is deterministic). The refit is checked against the stored E3 out-of-fold
probabilities. Then the validation images are rescaled by s in {0.75, 1.25},
re-gridded, embedded and predicted. Reported: metric(scaled) - metric(native)
per fold, overall and per magnification range of the original image.

Outputs:
    data/features/<dataset>/resnet18_scale<s>.npz                 (git-ignored cache)
    data/results/phase2/predictions/e9__resnet18__<label_set>__s<s>.csv   (git-ignored)
    docs/results/phase2/e9_fold_metrics.csv, e9_magnification_metrics.csv
    ./mlruns

Usage:
    python scripts/run_e9.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from dferrite.data.config import CropSpec, load_data_config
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
from dferrite.eval.scale import scaled_patches
from dferrite.models.features import load_features
from dferrite.models.linear import standardised_logreg
from dferrite.train.tracking import log_cv_run, setup_tracking

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
RESULTS = Path("docs/results/phase2")
BACKBONE = "resnet18"
SCALES = (0.75, 1.25)
REFIT_TOLERANCE = 1e-6


def scaled_embeddings(
    manifest: pd.DataFrame, image_root: Path, crop: CropSpec, size: int, scale: float, cache: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of the rescaled patches of every image, cached on disk.

    Returns:
        ``(features, row_files)``, one row per rescaled patch.
    """
    import torch

    from dferrite.models.backbones import (
        create_backbone,
        embed_batches,
        fetch_weights,
        load_backbone_specs,
    )

    spec = load_backbone_specs(Path("configs/models/backbones.yaml"))[BACKBONE]
    meta = {"scale": scale, "crop": str(crop), "size": size, "weights_sha256": spec.sha256}
    meta["files_sha"] = str(pd.util.hash_pandas_object(manifest["filename"]).sum())
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        if json.loads(str(stored["meta"])) == meta:
            return stored["features"], stored["row_files"]
        raise SystemExit(f"{cache} was computed with other settings; delete it to recompute")

    torch.manual_seed(0)
    model = create_backbone(spec, fetch_weights(spec), num_classes=0)
    feats, files = [], []
    for filename in manifest["filename"]:
        patches = scaled_patches(load_grayscale(image_root / filename), crop, scale, size)
        feats.append(embed_batches(model, [patches]))
        files.extend([filename] * len(patches))
    features, row_files = np.concatenate(feats), np.array(files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, features=features, row_files=row_files, meta=json.dumps(meta))
    return features, row_files


def evaluate(
    row_files: np.ndarray,
    logits: np.ndarray,
    temperature: float,
    label_of: dict[str, str],
    mag_of: dict[str, float],
    classes: list[str],
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Image-level metrics, magnification table and predictions for one fold."""
    files, probs = aggregate_by_image(row_files, logits)
    _, probs_cal = aggregate_by_image(row_files, logits, temperature)
    y_true = np.array([label_of[f] for f in files])
    y_idx = np.array([classes.index(y) for y in y_true])
    y_pred = np.array([classes[i] for i in probs.argmax(axis=1)])
    metrics = classification_metrics(y_true, y_pred, classes)
    metrics.update(
        {
            "ece": expected_calibration_error(probs, y_idx),
            "brier": brier_score(probs, y_idx),
            "ece_calibrated": expected_calibration_error(probs_cal, y_idx),
            "brier_calibrated": brier_score(probs_cal, y_idx),
            "n_val_images": len(files),
            "n_val_patches": len(row_files),
        }
    )
    mags = np.array([mag_of[f] for f in files])
    mag_table = metrics_by_magnification(y_true, y_pred, mags)
    preds = pd.DataFrame({"filename": files, "y_true": y_true, "y_pred": y_pred})
    for j, c in enumerate(classes):
        preds[f"p[{c}]"] = probs[:, j]
    return metrics, mag_table, preds


def main() -> None:
    """Run E9 for both label sets and store per-fold metrics and predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    e9 = next(e for e in prereg["experiments"] if e["id"] == "E9")
    label_sets = {k: list(prereg["evaluation"]["label_sets"][k]) for k in e9["label_sets"]}
    scheme = e9["scheme"]

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    splits = pd.read_csv(args.data_root / cfg.splits.output, dtype={"sample_id": "string"})
    image_root = args.data_root / cfg.image_root
    feature_dir = args.data_root / "features" / cfg.name
    pred_dir = args.data_root / "results" / "phase2" / "predictions"
    e3_folds = pd.read_csv(RESULTS / "fold_metrics.csv")
    label_of = dict(zip(manifest["filename"], manifest["label"], strict=True))
    mag_of = dict(zip(manifest["filename"], manifest["magnification"], strict=True))

    native_X = load_features(feature_dir / BACKBONE, patches)
    native_files = patches["filename"].to_numpy()
    scaled = {}
    for s in SCALES:
        start = time.perf_counter()
        scaled[s] = scaled_embeddings(
            manifest,
            image_root,
            cfg.crop,
            cfg.patches.size,
            s,
            feature_dir / f"{BACKBONE}_scale{s}.npz",
        )
        print(f"scale {s}: {scaled[s][0].shape} in {(time.perf_counter() - start) / 60:.1f} min")

    setup_tracking("phase2")
    fold_rows, mag_rows = [], []
    for label_set, classes in label_sets.items():
        e3_preds = pd.read_csv(pred_dir / f"{BACKBONE}__{scheme}__{label_set}.csv")
        recorded = e3_folds[
            (e3_folds["model"] == BACKBONE)
            & (e3_folds["scheme"] == scheme)
            & (e3_folds["label_set"] == label_set)
        ].set_index(["repeat", "fold"])
        keep = manifest[manifest["label"].isin(classes)]
        table = splits[(splits["scheme"] == scheme) & splits["filename"].isin(keep["filename"])]
        preds_by_scale: dict[float, list[pd.DataFrame]] = {1.0: [], **{s: [] for s in SCALES}}
        for repeat, fold, train, val in iter_folds(table, scheme):  # type: ignore[arg-type]
            c = float(recorded.loc[(repeat, fold), "C"])
            temperature = float(recorded.loc[(repeat, fold), "temperature"])
            train_rows = np.isin(native_files, train["filename"].to_numpy())
            y_rows = np.array([label_of[f] for f in native_files[train_rows]])
            # one BLAS thread, as in E3: lbfgs solutions differ slightly across thread counts
            with threadpool_limits(1):
                model = standardised_logreg(c).fit(native_X[train_rows], y_rows)
            order = [list(model.classes_).index(k) for k in classes]

            for s in (1.0, *SCALES):
                X, files = (native_X, native_files) if s == 1.0 else scaled[s]
                rows = np.isin(files, val["filename"].to_numpy())
                with threadpool_limits(1):
                    logits = model.predict_log_proba(X[rows])[:, order]
                metrics, mag_table, preds = evaluate(
                    files[rows], logits, temperature, label_of, mag_of, classes
                )
                if s == 1.0:  # the refit must reproduce E3 exactly
                    ref = e3_preds[(e3_preds["repeat"] == repeat) & (e3_preds["fold"] == fold)]
                    ref = ref.set_index("filename").loc[preds["filename"]]
                    cols = [f"p[{k}]" for k in classes]
                    gap = np.abs(ref[cols].to_numpy() - preds[cols].to_numpy()).max()
                    if gap > REFIT_TOLERANCE:
                        raise SystemExit(f"refit differs from E3 (r{repeat}f{fold}): {gap:.2e}")
                keys = {"label_set": label_set, "scale": s, "repeat": repeat, "fold": fold}
                fold_rows.append({**metrics, "C": c, "temperature": temperature, **keys})
                mag_rows.append(mag_table.assign(**keys))
                preds_by_scale[s].append(preds.assign(repeat=repeat, fold=fold))

        for s, frames in preds_by_scale.items():
            out = pred_dir / f"e9__{BACKBONE}__{label_set}__s{s}.csv"
            pd.concat(frames, ignore_index=True).to_csv(out, index=False)

    folds = pd.DataFrame(fold_rows).assign(model=BACKBONE, scheme=scheme)
    RESULTS.mkdir(parents=True, exist_ok=True)
    folds.to_csv(RESULTS / "e9_fold_metrics.csv", index=False)
    pd.concat(mag_rows, ignore_index=True).to_csv(
        RESULTS / "e9_magnification_metrics.csv", index=False
    )

    native = folds[folds["scale"] == 1.0].set_index(["label_set", "repeat", "fold"])
    for (label_set, s), group in folds.groupby(["label_set", "scale"]):
        params = {"experiment": "E9", "model": BACKBONE, "label_set": label_set, "scale": s}
        log_cv_run(
            f"e9__{BACKBONE}__{label_set}__s{s}",
            params,
            group.drop(columns=["model", "scheme", "label_set", "scale"]),
        )
        if s == 1.0:
            continue
        delta = group.set_index(["label_set", "repeat", "fold"])["macro_f1"] - native["macro_f1"]
        delta = delta.dropna()
        print(
            f"{label_set} s={s}: macro_f1 {group['macro_f1'].mean():.3f} ± "
            f"{group['macro_f1'].std():.3f} | Δ vs native {delta.mean():+.3f} ± "
            f"{delta.std():.3f} ({(delta < 0).sum()}/{len(delta)} folds worse)"
        )


if __name__ == "__main__":
    main()
