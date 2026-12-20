"""Shared test doubles for the inference and API tests (no torch, no model files)."""

import io
import time

import numpy as np
import pytest
from PIL import Image

from dferrite.infer.bundle import DomainStats, ModelBundle

CLASSES = ["a", "b", "c"]
K = 4


class FakeBackbone:
    """Deterministic stand-in for the ONNX backbone: 7x7 block means of the input."""

    def __init__(self, scale: float = 1.0, delay: float = 0.0) -> None:
        self.scale = scale
        self.delay = delay
        self.calls = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        n = x.shape[0]
        blocks = x[:, 0].reshape(n, 7, 32, 7, 32).mean(axis=(2, 4))
        return self.scale * np.stack([blocks, blocks**2, -blocks, np.ones_like(blocks)], axis=1)


def make_bundle(**domain_overrides: object) -> ModelBundle:
    domain = {
        "embedding_mean": np.zeros(K),
        "embedding_precision": np.eye(K),
        "mahalanobis_p99": 1e9,
        "intensity_std_p1": 0.0,
        "saturation_p99": 1.0,
        "train_size": (645, 522),
        "magnification_range": (32.0, 98200.0),
        "edge_band_threshold": 0.2,
        "patch_agreement_min": 0.5,
    }
    domain.update(domain_overrides)
    return ModelBundle(
        name="test_model",
        version="test_model",
        classes=CLASSES,
        weight=np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]),
        bias=np.zeros(3),
        temperature=1.0,
        mean=(0.5, 0.5, 0.5),
        std=(0.25, 0.25, 0.25),
        patch_size=224,
        crop_bottom=38,
        domain=DomainStats(**domain),
        onnx_sha256="0" * 64,
        metadata={"declared_performance": {"metrics": {"macro_f1": {"mean": 0.75, "std": 0.08}}}},
    )


def encode(array: np.ndarray, fmt: str = "PNG", **kwargs: object) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


@pytest.fixture
def micrograph() -> np.ndarray:
    """A 645x522 grayscale image with texture and a bright data bar."""
    rng = np.random.default_rng(0)
    image = rng.integers(40, 200, size=(522, 645), dtype=np.uint8)
    image[-38:] = 255
    return image
