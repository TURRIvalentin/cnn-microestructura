"""Write the demo page's example micrographs and check them with the deployable model.

The examples are fixed by the Phase 3 selection rule (``docs/results/phase3/REPORT.md``,
"Committed figures"), not picked for this page: per class, the most confident correct
out-of-fold prediction of the E3 probe (repeat 0) is a clear example, and one most confident
error is offered as a hard example. Each UHCSDB TIFF is converted to PNG without changing any
pixel (browsers cannot display TIFF) and keeps its native resolution: the model is sensitive to
scale (E9).

The model bundle is verified against ``deploy/model.lock.json`` and every example is classified
as the service would (PNG bytes, the image's magnification). Exits with status 1 if a clear
example is not classified as its label. They are training images: this checks the page, it does
not measure performance.

Usage:
    python scripts/build_demo_examples.py   # needs data/raw/uhcsdb and data/models
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dferrite.infer.bundle import ModelBundle, OnnxBackbone, sha256_file
from dferrite.infer.predict import Predictor

# (micrograph id, role); the Phase 3 committed figures 01, 03, 05, 07, 09 and 02.
EXAMPLES: tuple[tuple[int, str], ...] = (
    (76, "clear"),
    (1134, "clear"),
    (359, "clear"),
    (1260, "clear"),
    (193, "clear"),
    (351, "hard"),
)


def main() -> int:
    """Write the PNG examples, classify them and print a Markdown table; return the status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/resnet18_logreg_v1"))
    parser.add_argument("--lock", type=Path, default=Path("deploy/model.lock.json"))
    parser.add_argument("--out", type=Path, default=Path("web/examples"))
    args = parser.parse_args()

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    for name, spec in lock["files"].items():
        if sha256_file(args.model_dir / name) != spec["sha256"]:
            print(f"error: {args.model_dir / name} does not match {args.lock}", file=sys.stderr)
            return 1
    predictor = Predictor(
        ModelBundle.load(args.model_dir), OnnxBackbone(args.model_dir / "model.onnx")
    )
    labels = pd.read_csv(args.data_root / "processed/uhcsdb/labels.csv").set_index("filename")

    args.out.mkdir(parents=True, exist_ok=True)
    status = 0
    print("| role | file | label | magnification | size | prediction | confidence | correct |")
    print("|---|---|---|---|---|---|---|---|")
    for micrograph_id, role in EXAMPLES:
        relative = f"micrographs/micrograph{micrograph_id}.tif"
        meta = labels.loc[relative]
        source = Image.open(args.data_root / "raw/uhcsdb" / relative)
        target = args.out / f"micrograph{micrograph_id}.png"
        source.save(target, optimize=True)
        written = Image.open(target)
        if written.mode != source.mode or not np.array_equal(
            np.asarray(source), np.asarray(written)
        ):
            print(f"error: {target} does not keep the pixels of {relative}", file=sys.stderr)
            return 1

        result = predictor.predict(
            target.read_bytes(), "image/png", magnification=float(meta.magnification)
        )
        correct = result.predicted_class == meta.label
        if role == "clear" and not correct:
            status = 1
        print(
            f"| {role} | {target.name} | {meta.label} | {meta.magnification:g}x "
            f"| {source.width}x{source.height} | {result.predicted_class} "
            f"| {result.confidence:.3f} | {'yes' if correct else 'no'} |"
        )
    if status:
        print("error: a clear example is not classified as its label", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
