"""Pinned pretrained backbones: verified download, loading and patch embedding."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import yaml
from huggingface_hub import hf_hub_download

from dferrite.data.download import verify_file


@dataclass(frozen=True)
class BackboneSpec:
    """A timm backbone pinned to an exact weight file."""

    key: str
    timm_name: str
    hf_repo: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str


def load_backbone_specs(path: Path) -> dict[str, BackboneSpec]:
    """Read ``configs/models/backbones.yaml`` into specs keyed by short name."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["backbones"]
    return {key: BackboneSpec(key=key, **values) for key, values in raw.items()}


def fetch_weights(spec: BackboneSpec) -> Path:
    """Download (or reuse from cache) the pinned weight file and verify size and SHA-256.

    Args:
        spec: Backbone specification.

    Returns:
        Local path of the verified weight file.
    """
    path = Path(hf_hub_download(spec.hf_repo, spec.filename, revision=spec.revision))
    verify_file(path, spec.size_bytes, spec.sha256)
    return path


def create_backbone(spec: BackboneSpec, weights: Path, *, num_classes: int = 0) -> torch.nn.Module:
    """Build the timm model and load the verified local weights.

    Args:
        spec: Backbone specification.
        weights: Verified weight file from :func:`fetch_weights`.
        num_classes: 0 for a pooled feature extractor, otherwise a new head.

    Returns:
        The model in eval mode.
    """
    model = timm.create_model(
        spec.timm_name,
        pretrained=True,
        pretrained_cfg_overlay={"file": str(weights)},
        num_classes=num_classes,
    )
    return model.eval()


def normalisation(model: torch.nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the ``(mean, std)`` the pretrained weights expect."""
    cfg = timm.data.resolve_data_config({}, model=model)
    return tuple(cfg["mean"]), tuple(cfg["std"])


def to_model_input(
    patches: np.ndarray, mean: tuple[float, ...], std: tuple[float, ...]
) -> torch.Tensor:
    """Convert grayscale ``uint8`` patches ``(N, H, W)`` into normalised 3-channel tensors."""
    x = torch.from_numpy(patches.astype(np.float32) / 255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


@torch.inference_mode()
def embed_batches(model: torch.nn.Module, batches: Iterable[np.ndarray]) -> np.ndarray:
    """Pooled embeddings for an iterable of grayscale patch batches ``(N, H, W)``.

    Args:
        model: Feature extractor built with ``num_classes=0``.
        batches: Batches of ``uint8`` patches.

    Returns:
        ``float32`` array of shape ``(total_patches, embedding_dim)``.
    """
    mean, std = normalisation(model)
    outputs = [model(to_model_input(batch, mean, std)).numpy() for batch in batches]
    return np.concatenate(outputs).astype(np.float32)
