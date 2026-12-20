"""Build ``labels.csv`` for UHCSDB from its metadata database.

Usage:
    python scripts/build_manifest.py --config configs/data/uhcsdb.yaml

Writes the manifest and ``exclusions.csv`` next to it, then validates the manifest.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

from dferrite.data.config import load_data_config
from dferrite.data.manifest import validate_manifest
from dferrite.data.uhcsdb import build_manifest, connect_read_only, read_micrographs


def main() -> None:
    """Build, save and validate the UHCSDB manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    image_root = args.data_root / cfg.image_root
    with closing(connect_read_only(image_root / "microstructures.sqlite")) as conn:
        micrographs = read_micrographs(conn)

    result = build_manifest(micrographs, classes=cfg.classes, source=cfg.source)
    out = args.data_root / cfg.manifest
    out.parent.mkdir(parents=True, exist_ok=True)
    result.manifest.to_csv(out, index=False)
    result.exclusions.to_csv(out.with_name("exclusions.csv"))

    print(f"calibration magnification x um/px = {result.calibration:.1f}")
    print(f"magnifications imputed from pixel size: {result.n_magnification_imputed}")
    print("\nexclusions per original class:")
    print(result.exclusions.to_string())
    print(f"\nwrote {len(result.manifest)} rows -> {out}")

    report = validate_manifest(
        result.manifest,
        image_root=image_root,
        classes=cfg.classes,
        min_samples_per_class=cfg.splits.n_splits,
    )
    for warning in report.warnings:
        print(f"warning: {warning}")
    report.raise_if_failed()
    print("manifest is valid")


if __name__ == "__main__":
    main()
