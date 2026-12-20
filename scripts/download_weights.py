"""Download the pinned pretrained backbones and check that timm loads them.

Usage:
    python scripts/download_weights.py --config configs/models/backbones.yaml [--only resnet18]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from dferrite.models.backbones import create_backbone, fetch_weights, load_backbone_specs


def main() -> None:
    """Fetch, verify and load each backbone; confirm loaded tensors equal the file's."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models/backbones.yaml"))
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    for key, spec in load_backbone_specs(args.config).items():
        if args.only and key not in args.only:
            continue
        path = fetch_weights(spec)
        model = create_backbone(spec, path, num_classes=0)
        state = load_file(str(path))
        own = model.state_dict()
        shared = [k for k in own if k in state]
        identical = all(torch.equal(own[k], state[k]) for k in shared)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"{key}: verified {spec.size_bytes / 2**20:.1f} MiB (sha256 ok)"
            f" | {n_params:.1f}M params | {len(shared)}/{len(own)} tensors loaded from file,"
            f" identical={identical}"
        )
        if not identical or len(shared) != len(own):
            raise SystemExit(f"{key}: weights were not fully loaded from the pinned file")


if __name__ == "__main__":
    main()
