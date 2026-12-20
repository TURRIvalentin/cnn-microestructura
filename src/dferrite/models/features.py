"""Patch iteration and cached feature extraction (texture features, CNN embeddings).

Features are computed once per patch and cached under the git-ignored data
directory, keyed to the exact patch index they were computed from.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dferrite.data.patches import extract_patch, load_grayscale


def index_fingerprint(patch_index: pd.DataFrame) -> str:
    """SHA-256 of the patch index content (filename, x, y, size, in order)."""
    payload = patch_index[["filename", "x", "y", "size"]].to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


def iter_image_patches(
    patch_index: pd.DataFrame, image_root: Path
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(filename, patches)`` per image, patches stacked in patch-index order."""
    for filename, rows in patch_index.groupby("filename", sort=False):
        image = load_grayscale(image_root / filename)
        patches = np.stack([extract_patch(image, r.x, r.y, r.size) for r in rows.itertuples()])
        yield str(filename), patches


def iter_patch_batches(
    patch_index: pd.DataFrame, image_root: Path, batch_size: int
) -> Iterator[np.ndarray]:
    """Yield batches of patches in patch-index order."""
    buffer: list[np.ndarray] = []
    for _, patches in iter_image_patches(patch_index, image_root):
        buffer.extend(patches)
        while len(buffer) >= batch_size:
            yield np.stack(buffer[:batch_size])
            buffer = buffer[batch_size:]
    if buffer:
        yield np.stack(buffer)


def compute_patchwise(
    patch_index: pd.DataFrame,
    image_root: Path,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    n_jobs: int = 1,
) -> np.ndarray:
    """Apply a per-patch feature function to every patch, parallel over images."""

    def per_image(filename: str) -> np.ndarray:
        rows = patch_index[patch_index["filename"] == filename]
        image = load_grayscale(image_root / filename)
        return np.stack([fn(extract_patch(image, r.x, r.y, r.size)) for r in rows.itertuples()])

    files = list(dict.fromkeys(patch_index["filename"]))
    blocks = Parallel(n_jobs=n_jobs)(delayed(per_image)(f) for f in files)
    return np.concatenate(blocks)


def save_features(path: Path, features: np.ndarray, patch_index: pd.DataFrame, **meta: str) -> None:
    """Save features as ``.npy`` with a JSON sidecar tying them to the patch index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), features)
    sidecar = {
        "index_sha256": index_fingerprint(patch_index),
        "shape": list(features.shape),
        **meta,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def load_features(path: Path, patch_index: pd.DataFrame) -> np.ndarray:
    """Load cached features, refusing them if they were computed for another patch index."""
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["index_sha256"] != index_fingerprint(patch_index):
        raise ValueError(f"{path.name}: cached for a different patch index; recompute it")
    features = np.load(path.with_suffix(".npy"))
    if features.shape[0] != len(patch_index):
        raise ValueError(f"{path.name}: {features.shape[0]} rows for {len(patch_index)} patches")
    return features
