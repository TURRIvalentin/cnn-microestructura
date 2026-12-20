"""Model bundle for inference: ONNX backbone + linear head + domain statistics.

A bundle directory holds three files, none of them committed to git:

- ``model.onnx``: frozen backbone, patches ``(N, 3, H, W)`` -> feature maps ``(N, K, h, w)``;
- ``head.npz``: the StandardScaler folded into the logistic weights, the temperature,
  input normalisation and the domain statistics used for warnings;
- ``model.json``: metadata (declared CV performance, provenance, SHA-256 of ``model.onnx``).

Only NumPy is needed to load it; ONNX Runtime is imported lazily by :class:`OnnxBackbone`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ONNX_FILE, HEAD_FILE, META_FILE = "model.onnx", "head.npz", "model.json"

Backbone = Callable[[np.ndarray], np.ndarray]


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DomainStats:
    """Training-data statistics behind the domain warnings (thresholds fixed at export)."""

    embedding_mean: np.ndarray
    embedding_precision: np.ndarray
    mahalanobis_p99: float
    intensity_std_p1: float
    saturation_p99: float
    train_size: tuple[int, int]
    magnification_range: tuple[float, float]
    edge_band_threshold: float = 0.20
    patch_agreement_min: float = 0.5

    def mahalanobis(self, embedding: np.ndarray) -> float:
        """Distance of an image embedding to the training embeddings."""
        delta = embedding - self.embedding_mean
        return float(np.sqrt(max(delta @ self.embedding_precision @ delta, 0.0)))


@dataclass(frozen=True)
class ModelBundle:
    """Everything the predictor needs besides the backbone itself."""

    name: str
    version: str
    classes: list[str]
    weight: np.ndarray  # (C, K), scaler folded in
    bias: np.ndarray  # (C,)
    temperature: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    patch_size: int
    crop_bottom: int
    domain: DomainStats
    onnx_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        """Load a bundle and verify the ONNX file against the SHA-256 in ``model.json``.

        Raises:
            FileNotFoundError: A bundle file is missing.
            ValueError: The ONNX file does not match its recorded SHA-256.
        """
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        onnx_sha = sha256_file(directory / ONNX_FILE)
        expected = meta.get("onnx", {}).get("sha256")
        if expected != onnx_sha:
            raise ValueError(f"{ONNX_FILE} SHA-256 {onnx_sha} does not match model.json")
        with np.load(directory / HEAD_FILE, allow_pickle=False) as h:
            domain = DomainStats(
                embedding_mean=h["embedding_mean"],
                embedding_precision=h["embedding_precision"],
                mahalanobis_p99=float(h["mahalanobis_p99"]),
                intensity_std_p1=float(h["intensity_std_p1"]),
                saturation_p99=float(h["saturation_p99"]),
                train_size=(int(h["train_size"][0]), int(h["train_size"][1])),
                magnification_range=(
                    float(h["magnification_range"][0]),
                    float(h["magnification_range"][1]),
                ),
                edge_band_threshold=float(h["edge_band_threshold"]),
                patch_agreement_min=float(h["patch_agreement_min"]),
            )
            return cls(
                name=meta["name"],
                version=str(meta.get("version", meta["name"])),
                classes=[str(c) for c in h["classes"]],
                weight=h["weight"],
                bias=h["bias"],
                temperature=float(h["temperature"]),
                mean=tuple(float(v) for v in h["mean"]),  # type: ignore[arg-type]
                std=tuple(float(v) for v in h["std"]),  # type: ignore[arg-type]
                patch_size=int(h["patch_size"]),
                crop_bottom=int(h["crop_bottom"]),
                domain=domain,
                onnx_sha256=onnx_sha,
                metadata=meta,
            )


class OnnxBackbone:
    """ONNX Runtime session mapping normalised patches to feature maps."""

    def __init__(self, path: Path, *, threads: int = 0, batch_size: int = 16) -> None:
        """Open the session (CPU provider; ``threads=0`` lets ONNX Runtime decide)."""
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.batch_size = batch_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Feature maps of ``(N, 3, H, W)`` float32 inputs, computed in batches."""
        out = [
            self.session.run(None, {self.input_name: x[i : i + self.batch_size]})[0]
            for i in range(0, len(x), self.batch_size)
        ]
        return np.concatenate(out).astype(np.float64)
