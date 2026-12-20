"""Compute and cache per-patch features: texture (E2) and frozen CNN embeddings (E3).

Usage:
    python scripts/extract_features.py --which texture resnet18 efficientnet_b0 convnext_tiny
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from dferrite.data.config import load_data_config
from dferrite.models.features import compute_patchwise, iter_patch_batches, save_features

FEATURE_DIR = "features"


def main() -> None:
    """Extract the requested feature sets and cache them under data/features/<dataset>/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--backbones", type=Path, default=Path("configs/models/backbones.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--which", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    index = pd.read_csv(args.data_root / cfg.patches.output)
    image_root = args.data_root / cfg.image_root
    out_dir = args.data_root / FEATURE_DIR / cfg.name

    for name in args.which:
        start = time.perf_counter()
        if name == "texture":
            from dferrite.models.texture import feature_names, texture_features

            feats = compute_patchwise(index, image_root, texture_features, n_jobs=os.cpu_count())
            save_features(
                out_dir / name, feats, index, kind="texture", n_features=str(len(feature_names()))
            )
        else:
            import torch

            from dferrite.models.backbones import (
                create_backbone,
                embed_batches,
                fetch_weights,
                load_backbone_specs,
            )

            torch.manual_seed(0)
            spec = load_backbone_specs(args.backbones)[name]
            model = create_backbone(spec, fetch_weights(spec), num_classes=0)
            feats = embed_batches(model, iter_patch_batches(index, image_root, args.batch_size))
            save_features(
                out_dir / name,
                feats,
                index,
                kind="embedding",
                timm_name=spec.timm_name,
                revision=spec.revision,
                weights_sha256=spec.sha256,
            )
        elapsed = time.perf_counter() - start
        rate = len(index) / elapsed
        print(f"{name}: {feats.shape} in {elapsed / 60:.1f} min ({rate:.0f} patches/s)")


if __name__ == "__main__":
    main()
