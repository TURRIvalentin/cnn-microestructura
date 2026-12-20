"""Export the deployment candidate to an inference bundle (ONNX backbone + NumPy head).

Reads data/models/<name>/ (probe.joblib, model.json from scripts/train_final.py) and writes,
in the same git-ignored directory:
    model.onnx   frozen backbone: patches (N, 3, 224, 224) -> layer4 maps (N, 512, 7, 7)
    head.npz     scaler-folded logistic weights, temperature, normalisation, domain statistics
    model.json   updated with the ONNX SHA-256, the export settings and the domain thresholds

Domain statistics (thresholds for API warnings, fixed here, never tuned on validation):
    - Mahalanobis distance of the image embedding: Ledoit-Wolf mean/precision on all training
      images; threshold = 99th percentile of held-out distances (repeat-0 grouped folds)
    - intensity std 1st percentile and saturated-pixel share 99th percentile (usable area)
    - edge-evidence threshold 0.20 (Phase 3) and patch-agreement minimum 0.5

Usage:
    python scripts/export_model.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.data.patches import load_grayscale, usable_box
from dferrite.infer.bundle import HEAD_FILE, META_FILE, ONNX_FILE, sha256_file
from dferrite.interpret.cam import head_from_probe
from dferrite.models.backbones import create_backbone, fetch_weights, load_backbone_specs
from dferrite.models.backbones import normalisation as backbone_normalisation
from dferrite.models.features import load_features

BACKBONE = "resnet18"
OPSET = 17
EDGE_BAND_THRESHOLD = 0.20
PATCH_AGREEMENT_MIN = 0.5


class FeatureMaps(torch.nn.Module):
    """Wrap a timm model so that ``forward`` returns the last feature maps."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Keep the backbone."""
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Feature maps before global pooling."""
        return self.model.forward_features(x)


def held_out_mahalanobis(emb: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Distance of every image to a Ledoit-Wolf fit on the other folds."""
    out = np.empty(len(emb))
    for k in np.unique(fold):
        lw = LedoitWolf().fit(emb[fold != k])
        delta = emb[fold == k] - lw.location_
        out[fold == k] = np.sqrt(np.einsum("ij,jk,ik->i", delta, lw.precision_, delta))
    return out


def main() -> None:
    """Export ONNX + head and record everything in model.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--name", default="resnet18_logreg_v1")
    args = parser.parse_args()

    out = args.data_root / "models" / args.name
    meta = json.loads((out / META_FILE).read_text(encoding="utf-8"))
    probe = joblib.load(out / "probe.joblib")
    classes = list(meta["classes"])
    temperature = float(meta["temperature"]["value"])

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    patches = pd.read_csv(args.data_root / cfg.patches.output)
    splits = pd.read_csv(args.data_root / cfg.splits.output, dtype={"sample_id": "string"})
    image_root = args.data_root / cfg.image_root

    spec = load_backbone_specs(Path("configs/models/backbones.yaml"))[BACKBONE]
    torch.manual_seed(0)
    model = create_backbone(spec, fetch_weights(spec), num_classes=0).eval()
    mean, std = backbone_normalisation(model)
    torch.onnx.export(
        FeatureMaps(model),
        torch.zeros(1, 3, cfg.patches.size, cfg.patches.size),
        out / ONNX_FILE,
        dynamo=False,
        opset_version=OPSET,
        input_names=["patches"],
        output_names=["feature_maps"],
        dynamic_axes={"patches": {0: "n"}, "feature_maps": {0: "n"}},
    )

    head = head_from_probe(probe, classes)
    X = load_features(args.data_root / "features" / cfg.name / BACKBONE, patches)
    files = manifest["filename"].to_numpy()
    emb = np.stack([X[patches["filename"].to_numpy() == f].mean(axis=0) for f in files])
    lw = LedoitWolf().fit(emb)
    grouped0 = splits[(splits["scheme"] == "grouped") & (splits["repeat"] == 0)]
    fold = grouped0.set_index("filename").loc[files, "fold"].to_numpy()
    held_out = held_out_mahalanobis(emb, fold)

    stds, saturation = [], []
    for f in files:
        image = load_grayscale(image_root / f)
        x0, y0, x1, y1 = usable_box(image.shape[1], image.shape[0], cfg.crop)
        usable = image[y0:y1, x0:x1]
        stds.append(usable.std())
        saturation.append(((usable == 0) | (usable == 255)).mean())
    sizes = set(zip(*_image_sizes(image_root, files), strict=True))
    if len(sizes) != 1:
        raise SystemExit(f"training images have several sizes: {sizes}")
    train_size = next(iter(sizes))

    domain = {
        "mahalanobis_p99": float(np.percentile(held_out, 99)),
        "intensity_std_p1": float(np.percentile(stds, 1)),
        "saturation_p99": float(np.percentile(saturation, 99)),
        "train_size": [int(train_size[0]), int(train_size[1])],
        "magnification_range": [
            float(manifest["magnification"].min()),
            float(manifest["magnification"].max()),
        ],
        "edge_band_threshold": EDGE_BAND_THRESHOLD,
        "patch_agreement_min": PATCH_AGREEMENT_MIN,
    }
    np.savez(
        out / HEAD_FILE,
        classes=np.array(classes),
        weight=head.weight,
        bias=head.bias,
        temperature=np.float64(temperature),
        mean=np.array(mean, dtype=np.float64),
        std=np.array(std, dtype=np.float64),
        patch_size=np.int64(cfg.patches.size),
        crop_bottom=np.int64(cfg.crop.bottom),
        embedding_mean=lw.location_,
        embedding_precision=lw.precision_,
        **{k: np.asarray(v) for k, v in domain.items()},
    )
    meta["version"] = args.name
    meta["onnx"] = {
        "file": ONNX_FILE,
        "sha256": sha256_file(out / ONNX_FILE),
        "size_bytes": (out / ONNX_FILE).stat().st_size,
        "opset": OPSET,
        "exporter": f"torch.onnx (TorchScript exporter), torch {torch.__version__}",
        "input": "patches float32 (N, 3, 224, 224), grey replicated, ImageNet mean/std",
        "output": "feature_maps float32 (N, 512, 7, 7), resnet18 layer4",
    }
    meta["head"] = {"file": HEAD_FILE, "sha256": sha256_file(out / HEAD_FILE)}
    meta["domain"] = {
        **domain,
        "mahalanobis": "Ledoit-Wolf on per-image mean embeddings of all training images; "
        "threshold = 99th percentile of held-out distances (repeat-0 grouped folds)",
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"exported {out / ONNX_FILE} (sha256 {meta['onnx']['sha256'][:16]}...)")
    print(json.dumps(domain, indent=2))


def _image_sizes(image_root: Path, files: np.ndarray) -> tuple[list[int], list[int]]:
    """Widths and heights of the training images (headers only)."""
    from PIL import Image

    widths, heights = [], []
    for f in files:
        with Image.open(image_root / f) as im:
            widths.append(im.size[0])
            heights.append(im.size[1])
    return widths, heights


if __name__ == "__main__":
    main()
