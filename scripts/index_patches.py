"""Build the patch index (coordinates only) after the splits exist.

Usage:
    python scripts/index_patches.py --config configs/data/uhcsdb.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest
from dferrite.data.patches import build_patch_index


def main() -> None:
    """Index patches for every manifest image and check they align with the splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    splits_path = args.data_root / cfg.splits.output
    if not splits_path.is_file():
        raise SystemExit(f"{splits_path} not found: run scripts/make_splits.py first")
    manifest = read_manifest(args.data_root / cfg.manifest)
    splits = pd.read_csv(splits_path, dtype={"sample_id": "string", "filename": "string"})
    if set(splits["filename"]) != set(manifest["filename"]):
        raise SystemExit("splits and manifest list different images: rebuild the splits")

    index = build_patch_index(
        manifest, args.data_root / cfg.image_root, crop=cfg.crop, size=cfg.patches.size
    )
    out = args.data_root / cfg.patches.output
    index.to_csv(out, index=False)

    per_image = index.groupby("filename").size()
    print(f"wrote {len(index)} patches ({per_image.min()}-{per_image.max()} per image) -> {out}")
    print(f"crop: {cfg.crop}, patch size: {cfg.patches.size}px")
    print("\npatches per class:")
    print(index["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
