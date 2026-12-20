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
import io
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ONNX_FILE, HEAD_FILE, META_FILE = "model.onnx", "head.npz", "model.json"
BUNDLE_FILES = (ONNX_FILE, HEAD_FILE, META_FILE)

Backbone = Callable[[np.ndarray], np.ndarray]


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def verify_files(files: Mapping[str, bytes], expected: Mapping[str, str]) -> None:
    """Check every expected file is present and matches its SHA-256.

    Raises:
        ValueError: A file is missing or its digest differs (all problems listed).
    """
    problems = []
    for name, digest in expected.items():
        if name not in files:
            problems.append(f"{name} missing")
        elif sha256_bytes(files[name]) != digest.lower():
            problems.append(f"{name} SHA-256 mismatch")
    if problems:
        raise ValueError("model bundle verification failed: " + "; ".join(problems))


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
        """Load a bundle directory (see :meth:`from_bytes` for the checks).

        Raises:
            FileNotFoundError: A bundle file is missing.
            ValueError: A file does not match its SHA-256 in ``model.json``.
        """
        return cls.from_bytes({name: (directory / name).read_bytes() for name in BUNDLE_FILES})

    @classmethod
    def from_bytes(cls, files: Mapping[str, bytes]) -> ModelBundle:
        """Build a bundle from in-memory files, checking them against ``model.json``.

        ``model.onnx`` must match ``model.json["onnx"]["sha256"]``; ``head.npz`` must match
        ``model.json["head"]["sha256"]`` when it is recorded. The head is read without
        pickle support.

        Raises:
            KeyError: A bundle file is missing.
            ValueError: A file does not match its recorded SHA-256.
        """
        meta = json.loads(files[META_FILE].decode("utf-8"))
        onnx_sha = sha256_bytes(files[ONNX_FILE])
        if meta.get("onnx", {}).get("sha256") != onnx_sha:
            raise ValueError(f"{ONNX_FILE} SHA-256 {onnx_sha} does not match model.json")
        head_expected = meta.get("head", {}).get("sha256")
        if head_expected is not None and head_expected != sha256_bytes(files[HEAD_FILE]):
            raise ValueError(f"{HEAD_FILE} SHA-256 does not match model.json")
        with np.load(io.BytesIO(files[HEAD_FILE]), allow_pickle=False) as h:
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


def disable_onnxruntime_telemetry() -> None:
    """Switch off ONNX Runtime's own usage telemetry (1DS) before it initialises.

    Official ONNX Runtime builds send usage events to ``mobile.events.data.microsoft.com``;
    a container check on 2026-12-20 (onnxruntime 1.32.0) saw a DNS query and an HTTPS
    connection to Microsoft at session creation, even after ``disable_telemetry_events()``.
    ``ORT_DISABLE_TELEMETRY=1``, read when the runtime initialises, removed both. The
    service sends nothing it does not document (docs/API.md, privacy).
    """
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime as ort

    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()


class OnnxBackbone:
    """ONNX Runtime session mapping normalised patches to feature maps."""

    def __init__(self, model: Path | bytes, *, threads: int = 0, batch_size: int = 16) -> None:
        """Open the session from a file or in-memory bytes (CPU provider).

        ``threads=0`` lets ONNX Runtime decide the intra-op thread count.
        """
        disable_onnxruntime_telemetry()
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        source = model if isinstance(model, bytes) else str(model)
        self.session = ort.InferenceSession(
            source, sess_options=options, providers=["CPUExecutionProvider"]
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
