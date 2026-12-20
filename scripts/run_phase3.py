"""Phase 3 — interpretability, error analysis and artefact checks.

Follows configs/experiments/phase3_plan.yaml.

Descriptive only: no model is trained or tuned. The repeat-0 E3 fold probes are refitted
(recorded C, one BLAS thread) and checked against the stored out-of-fold probabilities
before any map is computed.

Outputs:
    docs/results/phase3/*.csv, tables_phase3.md          (committed)
    docs/figures/phase3/*.jpg                            (committed set, <= 12 figures)
    data/figures/phase3/*.jpg                            (local set, git-ignored)
    data/results/phase3/maps_repeat0.npz                 (patch-level maps, git-ignored)

Usage:
    python scripts/run_phase3.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.data.patches import load_grayscale, usable_box
from dferrite.data.splits import iter_folds
from dferrite.eval.errors import (
    band_mass,
    component_share,
    cross_sample_duplicates,
    error_concentration,
    intensity_feature_names,
    intensity_statistics,
    nearest_similarity,
    per_sample_errors,
    recall_by_magnification,
)
from dferrite.eval.report import md_table, pm
from dferrite.eval.stats import magnification_bin
from dferrite.interpret.cam import (
    LinearHead,
    class_maps,
    discriminative_maps,
    gradcam,
    head_from_linear,
    head_from_probe,
    stitch,
    upsample,
)
from dferrite.interpret.figures import ExplanationRow, render_explanation
from dferrite.models.backbones import (
    create_backbone,
    fetch_weights,
    load_backbone_specs,
    normalisation,
    to_model_input,
)
from dferrite.models.features import load_features
from dferrite.models.linear import standardised_logreg
from dferrite.train.cv import FeatureSet, run_nested_cv

PLAN = Path("configs/experiments/phase3_plan.yaml")
PREREG = Path("configs/experiments/phase2_preregistration.yaml")
RESULTS2 = Path("docs/results/phase2")
OUT = Path("docs/results/phase3")
FIG_COMMIT = Path("docs/figures/phase3")
BACKBONE, SCHEME, LABEL_SET, REPEAT = "resnet18", "grouped", "five_class", 0
DUPLICATE_THRESHOLD = 0.95
HARD_SAMPLE = 0.5
COMPONENTS = {
    "spheroidite+widmanstatten": ["spheroidite"],
    "pearlite+spheroidite": ["pearlite", "spheroidite"],
}
CAPTION = (
    "Micrograph: UHCSDB (B.L. DeCost et al., Integr. Mater. Manuf. Innov. 6:197-205, 2017), "
    "CC BY 3.0 US. Adapted: SEM data bar cropped, downscaled to 50 %, class-activation overlays "
    "added. Maps show where the model's evidence lies; they are not metallurgical explanations."
)


def log(message: str) -> None:
    """Timestamped progress line."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def flat_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of two arrays, NaN when either is constant."""
    a, b = a.ravel(), b.ravel()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def main() -> None:  # noqa: C901, PLR0915 - one linear pipeline, kept in order of the plan
    """Run every Phase 3 analysis of the plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    yaml.safe_load(PLAN.read_text(encoding="utf-8"))  # must exist and parse
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    classes = list(prereg["evaluation"]["label_sets"][LABEL_SET])
    c_grid = tuple(float(c) for c in prereg["logistic_regression"]["C_grid"])

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    splits = pd.read_csv(args.data_root / cfg.splits.output, dtype={"sample_id": "string"})
    image_root = args.data_root / cfg.image_root
    X = load_features(args.data_root / "features" / cfg.name / BACKBONE, patches)
    patch_files = patches["filename"].to_numpy()
    label_of = dict(zip(manifest["filename"], manifest["label"], strict=True))
    sample_of = dict(zip(manifest["filename"], manifest["sample_id"], strict=True))
    mag_range = dict(
        zip(
            manifest["filename"],
            magnification_bin(manifest["magnification"]).astype(str),
            strict=True,
        )
    )
    pred_dir = args.data_root / "results" / "phase2" / "predictions"
    e3_preds = pd.read_csv(pred_dir / f"{BACKBONE}__{SCHEME}__{LABEL_SET}.csv")
    e7_root = args.data_root / "checkpoints" / "E7" / BACKBONE
    e7_preds = pd.concat(pd.read_csv(p) for p in sorted(e7_root.glob("fold*/predictions.csv")))
    fold_metrics = pd.read_csv(RESULTS2 / "fold_metrics.csv")
    recorded = fold_metrics[
        (fold_metrics["model"] == BACKBONE)
        & (fold_metrics["scheme"] == SCHEME)
        & (fold_metrics["label_set"] == LABEL_SET)
    ].set_index(["repeat", "fold"])
    OUT.mkdir(parents=True, exist_ok=True)
    local_fig = args.data_root / "figures" / "phase3"
    work = args.data_root / "results" / "phase3"
    work.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 1. refit repeat-0 probes
    table = splits[(splits["scheme"] == SCHEME) & (splits["repeat"] == REPEAT)]
    heads: dict[int, LinearHead] = {}
    fold_of: dict[str, int] = {}
    for _, fold, train, val in iter_folds(table, SCHEME):  # type: ignore[arg-type]
        rows = np.isin(patch_files, train["filename"].to_numpy())
        y = np.array([label_of[f] for f in patch_files[rows]])
        with threadpool_limits(1):
            probe = standardised_logreg(float(recorded.loc[(REPEAT, fold), "C"])).fit(X[rows], y)
        heads[fold] = head_from_probe(probe, classes)
        fold_of.update(dict.fromkeys(val["filename"], fold))
    log("refitted the 5 repeat-0 probes")

    # ---------------------------------------------------------- 2. maps for every image
    spec = load_backbone_specs(Path("configs/models/backbones.yaml"))[BACKBONE]
    torch.manual_seed(0)
    model = create_backbone(spec, fetch_weights(spec), num_classes=0)
    mean, std = normalisation(model)
    e3_r0 = e3_preds[e3_preds["repeat"] == REPEAT].set_index("filename")
    perm = np.random.default_rng(0).permutation(X.shape[1])

    image_rows, patch_rows = [], []
    store_d, store_g, store_ids = [], [], []
    max_feature_gap = max_prob_gap = 0.0
    for n, filename in enumerate(manifest["filename"]):
        idx = patches.index[patches["filename"] == filename].to_numpy()
        image = load_grayscale(image_root / filename)
        tiles = np.stack(
            [image[r.y : r.y + r.size, r.x : r.x + r.size] for r in patches.loc[idx].itertuples()]
        )
        x = to_model_input(tiles, mean, std)
        with torch.inference_mode():
            fmap = model.forward_features(x).double().numpy()
        max_feature_gap = max(max_feature_gap, float(np.abs(fmap.mean(axis=(2, 3)) - X[idx]).max()))
        head = heads[fold_of[filename]]
        maps = class_maps(fmap, head)
        dmaps = discriminative_maps(maps)
        patch_logits = maps.mean(axis=(2, 3))
        probs = softmax(patch_logits).mean(axis=0)
        stored = e3_r0.loc[filename, [f"p[{c}]" for c in classes]].to_numpy(dtype=float)
        max_prob_gap = max(max_prob_gap, float(np.abs(probs - stored).max()))
        pred = int(probs.argmax())
        if pred != int(stored.argmax()):
            raise SystemExit(f"{filename}: recomputed prediction differs from E3")
        g = gradcam(model, model.layer3, head, x, [pred] * len(tiles))

        box = usable_box(image.shape[1], image.shape[0], cfg.crop)
        corners = list(zip(patches.loc[idx, "x"], patches.loc[idx, "y"], strict=True))
        d_img = stitch(dmaps[:, pred], corners, cfg.patches.size, box)
        bands = band_mass(d_img)
        rand = discriminative_maps(
            class_maps(fmap, LinearHead(head.weight[:, perm], head.bias, classes))
        )
        second = int(np.argsort(probs)[-2])
        cam_up = upsample(maps[:, pred], g.shape[-1])
        agree = [flat_spearman(cam_up[p], g[p]) for p in range(len(tiles))]
        image_rows.append(
            {
                "filename": filename,
                "fold": fold_of[filename],
                "y_true": label_of[filename],
                "y_pred": classes[pred],
                "p_pred": float(probs[pred]),
                **{f"band_{k}": v for k, v in bands.items()},
                "rho_randomised": flat_spearman(dmaps[:, pred], rand[:, pred]),
                "rho_top2_classes": flat_spearman(dmaps[:, pred], dmaps[:, second]),
                "rho_cam_gradcam": float(np.nanmean(agree)) if np.isfinite(agree).any() else np.nan,
            }
        )
        tile_std = tiles.reshape(len(tiles), -1).std(axis=1)
        patch_probs = softmax(patch_logits)
        for p, pid in enumerate(patches.loc[idx, "patch_id"]):
            patch_rows.append(
                {
                    "patch_id": int(pid),
                    "filename": filename,
                    "intensity_std": float(tile_std[p]),
                    "correct": classes[int(patch_probs[p].argmax())] == label_of[filename],
                    "max_prob": float(patch_probs[p].max()),
                }
            )
        store_d.append(dmaps.astype(np.float32))
        store_g.append(g.astype(np.float32))
        store_ids.append(patches.loc[idx, "patch_id"].to_numpy())
        if (n + 1) % 100 == 0:
            log(f"maps: {n + 1}/{len(manifest)} images")
    log(
        f"maps done; max |pooled - cached embedding| {max_feature_gap:.2e}, "
        f"max |p - E3| {max_prob_gap:.2e}"
    )
    if max_prob_gap > 1e-4:
        raise SystemExit("recomputed probabilities differ from E3 by more than 1e-4")
    np.savez_compressed(
        work / "maps_repeat0.npz",
        discriminative=np.concatenate(store_d),
        gradcam=np.concatenate(store_g),
        patch_id=np.concatenate(store_ids),
        classes=np.array(classes),
    )
    images = pd.DataFrame(image_rows)
    patch_table = pd.DataFrame(patch_rows)
    images.to_csv(OUT / "image_map_checks.csv", index=False)

    # ---------------------------------------------------------- 3. artefact checks
    low = patch_table["intensity_std"] <= patch_table["intensity_std"].quantile(0.10)
    low_texture = pd.DataFrame(
        [
            {
                "patches": name,
                "n": int(mask.sum()),
                "accuracy": float(patch_table.loc[mask, "correct"].mean()),
                "mean_max_prob": float(patch_table.loc[mask, "max_prob"].mean()),
                "intensity_std_max": float(patch_table.loc[mask, "intensity_std"].max()),
            }
            for name, mask in (("lowest decile of intensity std", low), ("other patches", ~low))
        ]
    )
    low_texture.to_csv(OUT / "low_texture.csv", index=False)

    stats = []
    for filename in manifest["filename"]:
        image = load_grayscale(image_root / filename)
        x0, y0, x1, y1 = usable_box(image.shape[1], image.shape[0], cfg.crop)
        stats.append(intensity_statistics(image[y0:y1, x0:x1]))
    fs = FeatureSet(
        "intensity", np.array(stats), manifest["filename"].to_numpy(), standardised_logreg
    )
    intensity_folds = []
    for label_set in ("five_class", "four_class"):
        res = run_nested_cv(
            fs,
            manifest,
            splits,
            scheme=SCHEME,
            classes=list(prereg["evaluation"]["label_sets"][label_set]),
            c_grid=c_grid,
            n_jobs=args.n_jobs,
        )
        intensity_folds.append(res.fold_metrics.assign(label_set=label_set))
    intensity_folds = pd.concat(intensity_folds, ignore_index=True)
    intensity_folds.to_csv(OUT / "intensity_probe_fold_metrics.csv", index=False)
    log("intensity-shortcut probe done")

    det = e3_preds.assign(
        detector=e3_preds["filename"].map(manifest.set_index("filename")["detector"])
    )
    det["detector"] = det["detector"].fillna("unknown")
    det["correct"] = det["y_true"] == det["y_pred"]
    detector = (
        det.groupby(["detector", "repeat"])["correct"]
        .mean()
        .groupby("detector")
        .agg(["mean", "std"])
    )
    detector["n_images"] = manifest["detector"].fillna("unknown").value_counts()
    detector = detector.reset_index().rename(
        columns={"mean": "accuracy_mean", "std": "accuracy_std"}
    )
    detector.to_csv(OUT / "detector_accuracy.csv", index=False)

    emb = np.stack([X[patch_files == f].mean(axis=0) for f in manifest["filename"]])
    dups = cross_sample_duplicates(
        emb, list(manifest["filename"]), list(manifest["sample_id"]), DUPLICATE_THRESHOLD
    )
    dups.to_csv(OUT / "near_duplicates.csv", index=False)
    within, across = nearest_similarity(emb, list(manifest["sample_id"]))
    similarity = pd.DataFrame(
        {
            "filename": manifest["filename"],
            "nearest_same_sample": within,
            "nearest_other_sample": across,
        }
    )
    similarity.to_csv(OUT / "nearest_similarity.csv", index=False)
    log(f"near duplicates: {len(dups)} cross-sample pairs >= {DUPLICATE_THRESHOLD}")

    # ---------------------------------------------------------- 4. error analysis
    samples_e3 = per_sample_errors(e3_preds, manifest)
    samples_e7 = per_sample_errors(e7_preds, manifest)
    samples = samples_e3.merge(
        samples_e7[["sample_id", "n_errors", "error_rate", "most_common_wrong"]],
        on="sample_id",
        how="left",
        suffixes=("_e3", "_e7"),
    )
    samples.to_csv(OUT / "per_sample_errors.csv", index=False)
    concentration = pd.DataFrame(
        [
            {
                "model": "E3 probe (3 repeats)",
                **error_concentration(samples_e3),
                "n_errors": int(samples_e3["n_errors"].sum()),
                "hard_samples": int((samples_e3["error_rate"] >= HARD_SAMPLE).sum()),
            },
            {
                "model": "E7 fine-tuned (repeat 0)",
                **error_concentration(samples_e7),
                "n_errors": int(samples_e7["n_errors"].sum()),
                "hard_samples": int((samples_e7["error_rate"] >= HARD_SAMPLE).sum()),
            },
        ]
    )
    concentration.to_csv(OUT / "error_concentration.csv", index=False)
    components = pd.concat(
        [
            component_share(e3_preds, COMPONENTS).assign(model="E3 probe (3 repeats)"),
            component_share(e7_preds, COMPONENTS).assign(model="E7 fine-tuned (repeat 0)"),
        ]
    )
    components.to_csv(OUT / "mixed_class_errors.csv", index=False)
    recall = recall_by_magnification(e3_preds, mag_range, classes)
    recall.to_csv(OUT / "recall_by_class_and_magnification.csv", index=False)

    # ---------------------------------------------------------- 5. example selection
    rng = np.random.default_rng(0)
    selection = []
    for c in classes:
        cls = images[images["y_true"] == c]
        correct = cls[cls["y_pred"] == c].sort_values("p_pred", ascending=False)
        wrong = cls[cls["y_pred"] != c].sort_values("p_pred", ascending=False)
        chosen = [("confident correct", f) for f in correct["filename"].head(2)]
        chosen += [("confident error", f) for f in wrong["filename"].head(2)]
        rest = cls[~cls["filename"].isin([f for _, f in chosen])]["filename"].to_numpy()
        chosen += [("random", f) for f in rng.choice(rest, size=min(2, len(rest)), replace=False)]
        for kind, f in chosen:
            selection.append({"set": "local", "class": c, "kind": kind, "filename": f})
        top_error = wrong["filename"].head(1).tolist()
        commit = [("confident correct", correct["filename"].iloc[0])]
        commit += (
            [("confident error", top_error[0])]
            if top_error
            else [("least confident correct", correct["filename"].iloc[-1])]
        )
        for kind, f in commit:
            selection.append({"set": "committed", "class": c, "kind": kind, "filename": f})
    e7_47 = e7_preds[
        (e7_preds["filename"].map(sample_of) == "uhcsdb-47")
        & (e7_preds["y_true"] == "network")
        & (e7_preds["y_pred"] != "network")
    ].copy()
    e7_47["p_pred"] = [row[f"p[{row['y_pred']}]"] for _, row in e7_47.iterrows()]
    for f in e7_47.sort_values("p_pred", ascending=False)["filename"].head(2):
        selection.append(
            {"set": "committed", "class": "network", "kind": "uhcsdb-47 E7 error", "filename": f}
        )
    selection = pd.DataFrame(selection)
    selection.to_csv(OUT / "figure_selection.csv", index=False)

    # ---------------------------------------------------------- 6. figures
    def explain_e3(filename: str) -> ExplanationRow:
        idx = patches.index[patches["filename"] == filename].to_numpy()
        image = load_grayscale(image_root / filename)
        tiles = np.stack(
            [image[r.y : r.y + r.size, r.x : r.x + r.size] for r in patches.loc[idx].itertuples()]
        )
        return explain(
            filename, image, tiles, idx, model, heads[fold_of[filename]], "E3 probe (out-of-fold)"
        )

    def explain(
        filename: str,
        image: np.ndarray,
        tiles: np.ndarray,
        idx: np.ndarray,
        net: torch.nn.Module,
        head: LinearHead,
        label: str,
    ) -> ExplanationRow:
        x = to_model_input(tiles, mean, std)
        with torch.inference_mode():
            fmap = net.forward_features(x).double().numpy()
        maps = class_maps(fmap, head)
        probs = softmax(maps.mean(axis=(2, 3))).mean(axis=0)
        pred = int(probs.argmax())
        g = gradcam(net, net.layer3, head, x, [pred] * len(tiles))
        box = usable_box(image.shape[1], image.shape[0], cfg.crop)
        corners = list(zip(patches.loc[idx, "x"], patches.loc[idx, "y"], strict=True))
        x0, y0, x1, y1 = box
        return ExplanationRow(
            label,
            image[y0:y1, x0:x1],
            stitch(discriminative_maps(maps)[:, pred], corners, cfg.patches.size, box),
            stitch(g, corners, cfg.patches.size, box),
            classes[pred],
            f"predicted {classes[pred]} (p = {probs[pred]:.2f})",
        )

    e7_models: dict[int, torch.nn.Module] = {}

    def e7_model(fold: int) -> torch.nn.Module:
        if fold not in e7_models:
            net = create_backbone(spec, fetch_weights(spec), num_classes=0)
            net.reset_classifier(len(classes))
            state = torch.load(
                e7_root / f"fold{fold}" / "last.pt", map_location="cpu", weights_only=False
            )
            net.load_state_dict(state["model"])
            e7_models[fold] = net.eval()
        return e7_models[fold]

    counters = {"committed": 0, "local": 0}
    for row in selection.itertuples():
        counters[row.set] += 1
        f = row.filename
        meta = manifest.set_index("filename").loc[f]
        title = (
            f"True class: {row._2} | {row.kind} | sample {meta['sample_id']} | "
            f"{meta['magnification']:.0f}x | {Path(f).name}"
        )
        rows = [explain_e3(f)]
        if row.kind == "uhcsdb-47 E7 error":
            idx = patches.index[patches["filename"] == f].to_numpy()
            image = load_grayscale(image_root / f)
            tiles = np.stack(
                [
                    image[r.y : r.y + r.size, r.x : r.x + r.size]
                    for r in patches.loc[idx].itertuples()
                ]
            )
            net = e7_model(fold_of[f])
            rows.append(
                explain(
                    f,
                    image,
                    tiles,
                    idx,
                    net,
                    head_from_linear(net.fc, classes),
                    "E7 fine-tuned (out-of-fold)",
                )
            )
        directory = FIG_COMMIT if row.set == "committed" else local_fig
        slug = f"{row._2.replace('+', '-')}_{row.kind.replace(' ', '-')}_{Path(f).stem}"
        name = f"{counters[row.set]:02d}_{slug}.jpg"
        render_explanation(rows, title, CAPTION, directory / name)
    log(
        f"figures: {int((selection['set'] == 'committed').sum())} committed, "
        f"{int((selection['set'] == 'local').sum())} local"
    )

    # ---------------------------------------------------------- 7. tables
    def summary_rows(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return pd.DataFrame([{"check": c, "mean ± std over images": pm(frame[c])} for c in cols])

    # Post hoc (not in the plan, added after seeing figure 08): images whose positive
    # evidence concentrates in one border band.
    bands = images[["band_bottom", "band_top", "band_left", "band_right"]]
    max_band = bands.max(axis=1)
    wrong = images["y_true"] != images["y_pred"]
    edge_rows = [
        {
            "max share in one band": f">= {t}",
            "n_images": int((max_band >= t).sum()),
            "error rate (these)": round(float(wrong[max_band >= t].mean()), 3),
            "error rate (others)": round(float(wrong[max_band < t].mean()), 3),
        }
        for t in (0.20, 0.25)
    ]
    edge_images = images.assign(max_band=max_band, band=bands.idxmax(axis=1))
    edge_images = edge_images[max_band >= 0.20].sort_values("max_band", ascending=False)
    edge_images[["filename", "y_true", "y_pred", "band", "max_band"]].to_csv(
        OUT / "posthoc_edge_concentrated_images.csv", index=False
    )

    e1 = fold_metrics[(fold_metrics["model"] == "mag_only") & (fold_metrics["scheme"] == SCHEME)]
    e3 = fold_metrics[(fold_metrics["model"] == BACKBONE) & (fold_metrics["scheme"] == SCHEME)]
    probe_rows = []
    for label_set in ("five_class", "four_class"):
        for name, frame in (
            ("E1 magnification only", e1),
            ("intensity statistics only", intensity_folds),
            ("E3 ResNet18", e3),
        ):
            m = frame[frame["label_set"] == label_set]
            probe_rows.append(
                {
                    "label set": label_set,
                    "features": name,
                    "macro-F1": pm(m["macro_f1"]),
                    "balanced accuracy": pm(m["balanced_accuracy"]),
                }
            )
    lines = [
        "# Phase 3 — tables (generated by scripts/run_phase3.py)\n",
        "Maps and patch-level analyses: repeat 0, every image explained by the probe of its "
        "own validation fold. Error analysis: E3 out-of-fold predictions of the 3 repeats and "
        "E7 (repeat 0). mean ± std is variability, not a confidence interval.\n",
        f"Reproduction check: max |pooled map - cached embedding| = {max_feature_gap:.1e}; "
        f"max |recomputed - stored E3 probability| = {max_prob_gap:.1e}; "
        "all predicted classes identical.\n",
        "## Map sanity checks (per image, predicted class)\n",
        md_table(summary_rows(images, ["rho_randomised", "rho_top2_classes", "rho_cam_gradcam"])),
        "\n## Positive CAM mass in the 10 % border bands (uniform map = 0.10)\n",
        md_table(summary_rows(images, ["band_bottom", "band_top", "band_left", "band_right"])),
        "\n### Post hoc: images with evidence concentrated in one border band (repeat 0)\n",
        "Not in the plan; added after seeing figure 08. Descriptive only.\n",
        md_table(pd.DataFrame(edge_rows)),
        "\n## Intensity-shortcut probe (grouped CV, 15 folds)\n",
        md_table(pd.DataFrame(probe_rows)),
        "\n## Accuracy per detector (E3 out-of-fold, mean ± std over repeats)\n",
        md_table(detector.round(3)),
        "\n## Low-texture patches (repeat 0, patch-level out-of-fold)\n",
        md_table(low_texture.round(3)),
        f"\n## Near duplicates across samples (cosine >= {DUPLICATE_THRESHOLD})\n",
        f"{len(dups)} pairs. Nearest-neighbour cosine per image: same sample "
        f"{pm(pd.Series(within[np.isfinite(within)]))}, other sample {pm(pd.Series(across))}.\n",
        md_table(dups.head(15).round(4)) if len(dups) else "",
        "\n## Error concentration by sample\n",
        md_table(concentration.round(3)),
        "\n## Worst samples (E3 error rate over images x 3 repeats)\n",
        md_table(samples.head(12).round(3)),
        "\n## Errors of mixed classes that go to a component class\n",
        md_table(components.round(3)),
        "\n## Recall per class and magnification range (E3, pooled per repeat, averaged)\n",
        md_table(recall.round(3)),
    ]
    (OUT / "tables_phase3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "run_info.json").write_text(
        json.dumps(
            {
                "max_feature_gap": max_feature_gap,
                "max_prob_gap": max_prob_gap,
                "intensity_features": intensity_feature_names(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log("done")


if __name__ == "__main__":
    main()
