"""Create repeated CV splits (grouped by sample, and by image for the leakage experiment).

Usage:
    python scripts/make_splits.py --config configs/data/uhcsdb.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest, validate_manifest
from dferrite.data.splits import fold_composition, group_overlaps, make_splits


def main() -> None:
    """Validate the manifest, build the splits table and report its composition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    manifest = read_manifest(args.data_root / cfg.manifest)
    validate_manifest(
        manifest, classes=cfg.classes, min_samples_per_class=cfg.splits.n_splits
    ).raise_if_failed()

    splits = make_splits(manifest, n_splits=cfg.splits.n_splits, seeds=cfg.splits.seeds)
    overlaps = group_overlaps(splits, "grouped")
    if overlaps:
        raise RuntimeError(f"grouped splits leak {overlaps} sample(s) across train/val")

    out = args.data_root / cfg.splits.output
    out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out, index=False)

    print(f"wrote {len(splits)} rows -> {out}")
    print(
        f"sample overlaps train/val - grouped: {overlaps}, image: {group_overlaps(splits, 'image')}"
    )
    print("\nvalidation images per class, grouped scheme:")
    print(fold_composition(splits, "grouped").to_string())


if __name__ == "__main__":
    main()
