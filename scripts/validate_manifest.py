"""Validate any dataset's ``labels.csv`` against the manifest contract.

Usage:
    python scripts/validate_manifest.py --config configs/data/uhcsdb.yaml
    python scripts/validate_manifest.py --manifest path/to/labels.csv --image-root path/to/images

Exits with status 1 if the manifest is invalid. See ``dferrite.data.manifest`` for the contract.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dferrite.data.config import load_data_config
from dferrite.data.manifest import read_manifest, validate_manifest


def main() -> int:
    """Validate the manifest and print a report; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="dataset YAML (provides all settings)")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, help="manifest path (without --config)")
    parser.add_argument("--image-root", type=Path, help="image root (without --config)")
    parser.add_argument("--min-samples-per-class", type=int, default=None)
    args = parser.parse_args()

    classes = None
    min_samples = args.min_samples_per_class
    if args.config is not None:
        cfg = load_data_config(args.config)
        manifest_path = args.data_root / cfg.manifest
        image_root = args.data_root / cfg.image_root
        classes = cfg.classes
        min_samples = min_samples or cfg.splits.n_splits
    elif args.manifest is not None:
        manifest_path, image_root = args.manifest, args.image_root
    else:
        parser.error("give --config or --manifest")

    df = read_manifest(manifest_path)
    report = validate_manifest(
        df, image_root=image_root, classes=classes, min_samples_per_class=min_samples
    )
    print(f"{manifest_path}: {len(df)} rows, {df['label'].nunique()} classes")
    for warning in report.warnings:
        print(f"warning: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    print("valid" if report.ok else "INVALID")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
