"""Typed access to the generic part of a dataset YAML config."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CropSpec:
    """Pixels removed from each image border before patching (e.g. an SEM data bar)."""

    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    def __post_init__(self) -> None:
        """Reject negative margins."""
        if min(self.top, self.bottom, self.left, self.right) < 0:
            raise ValueError(f"crop margins must be >= 0, got {self}")


@dataclass(frozen=True)
class SplitSpec:
    """Repeated grouped cross-validation settings."""

    output: str
    n_splits: int = 5
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class PatchSpec:
    """Patch grid settings."""

    output: str
    size: int = 224


@dataclass(frozen=True)
class DataConfig:
    """Dataset-agnostic configuration consumed by the data pipeline.

    All paths are relative to the data root.
    """

    name: str
    source: str
    image_root: str
    manifest: str
    classes: tuple[str, ...]
    splits: SplitSpec
    patches: PatchSpec
    crop: CropSpec = field(default_factory=CropSpec)
    excluded_classes: dict[str, str] = field(default_factory=dict)


def load_data_config(path: Path) -> DataConfig:
    """Load the generic data settings from a dataset YAML config.

    Args:
        path: YAML config path.

    Returns:
        The parsed :class:`DataConfig`.
    """
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    split_raw = dict(raw["splits"])
    split_raw["seeds"] = tuple(split_raw.get("seeds", (0, 1, 2)))
    return DataConfig(
        name=raw["name"],
        source=raw["source"],
        image_root=raw["image_root"],
        manifest=raw["manifest"],
        classes=tuple(raw["classes"]),
        splits=SplitSpec(**split_raw),
        patches=PatchSpec(**raw["patches"]),
        crop=CropSpec(**raw.get("crop", {})),
        excluded_classes=dict(raw.get("excluded_classes") or {}),
    )
