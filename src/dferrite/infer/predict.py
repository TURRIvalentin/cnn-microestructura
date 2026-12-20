"""Prediction with confidence and domain warnings (NumPy only).

Mirrors the evaluated pipeline: per-patch logits from the folded linear head, softmax
with the fitted temperature, probabilities averaged over the patches of the image.
Warnings are heuristics derived from the training data and from Phases 2-3; they are
not an out-of-distribution detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from dferrite.data.config import CropSpec
from dferrite.infer.bundle import Backbone, ModelBundle
from dferrite.infer.preprocess import decode_image, make_patches, to_input

DEFAULT_LOW_CONFIDENCE = 0.6
DEFAULT_MAX_PIXELS = 40_000_000


@dataclass(frozen=True)
class DomainWarning:
    """A machine-readable warning code with a human-readable message."""

    code: str
    message: str


@dataclass
class Prediction:
    """Result for one image."""

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    low_confidence: bool
    n_patches: int
    patch_agreement: float
    mahalanobis: float
    edge_band_share: float
    warnings: list[DomainWarning] = field(default_factory=list)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _stitch_positive(
    maps: np.ndarray, corners: list[tuple[int, int]], size: int, box: tuple[int, int, int, int]
) -> np.ndarray:
    """Average per-patch maps (bilinearly upsampled) over the usable area, then clip at 0."""
    x0, y0, x1, y1 = box
    total = np.zeros((y1 - y0, x1 - x0))
    count = np.zeros_like(total)
    for m, (x, y) in zip(maps, corners, strict=True):
        up = np.asarray(
            Image.fromarray(m.astype(np.float32), mode="F").resize(
                (size, size), Image.Resampling.BILINEAR
            )
        )
        total[y - y0 : y - y0 + size, x - x0 : x - x0 + size] += up
        count[y - y0 : y - y0 + size, x - x0 : x - x0 + size] += 1
    return np.clip(total / np.maximum(count, 1), 0, None)


def edge_band_share(positive: np.ndarray, fraction: float = 0.10) -> float:
    """Largest share of a non-negative map's mass inside one 10 % border band."""
    total = positive.sum()
    if total <= 0:
        return 0.0
    h, w = positive.shape
    bh, bw = max(1, round(h * fraction)), max(1, round(w * fraction))
    bands = (positive[-bh:], positive[:bh], positive[:, :bw], positive[:, -bw:])
    return float(max(b.sum() for b in bands) / total)


class Predictor:
    """Validate, preprocess and classify one image."""

    def __init__(
        self,
        bundle: ModelBundle,
        backbone: Backbone,
        *,
        low_confidence: float = DEFAULT_LOW_CONFIDENCE,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        """Bind a bundle to a backbone (ONNX session or a test double)."""
        self.bundle = bundle
        self.backbone = backbone
        self.low_confidence = low_confidence
        self.max_pixels = max_pixels

    def predict(
        self,
        data: bytes,
        content_type: str,
        *,
        magnification: float | None = None,
        crop_bottom: int | None = None,
    ) -> Prediction:
        """Classify the image in ``data``.

        Args:
            data: Raw image bytes (PNG, TIFF or JPEG).
            content_type: Declared media type.
            magnification: Nominal magnification, if known (only used for warnings).
            crop_bottom: Pixels to remove at the bottom (SEM data bar); the bundle default
                when ``None``.

        Returns:
            The prediction with its warnings.

        Raises:
            dferrite.infer.preprocess.InputError: Invalid input.
        """
        b, d = self.bundle, self.bundle.domain
        decoded = decode_image(data, content_type, max_pixels=self.max_pixels)
        crop = CropSpec(bottom=b.crop_bottom if crop_bottom is None else crop_bottom)
        patches, corners, box = make_patches(decoded.gray, crop, b.patch_size)

        fmap = self.backbone(to_input(patches, b.mean, b.std))
        maps = np.einsum("ck,nkhw->nchw", b.weight, fmap) + b.bias[None, :, None, None]
        logits = maps.mean(axis=(2, 3))
        patch_probs = _softmax(logits / b.temperature)
        probs = patch_probs.mean(axis=0)
        pred = int(probs.argmax())
        confidence = float(probs[pred])
        agreement = float((patch_probs.argmax(axis=1) == pred).mean())

        discriminative = maps[:, pred] - maps.mean(axis=1)
        edge = edge_band_share(_stitch_positive(discriminative, corners, b.patch_size, box))
        distance = d.mahalanobis(fmap.mean(axis=(2, 3)).mean(axis=0))

        x0, y0, x1, y1 = box
        usable = decoded.gray[y0:y1, x0:x1]
        saturation = float(((usable == 0) | (usable == 255)).mean())
        warnings = self._warnings(
            decoded.gray.shape,
            decoded.was_colour,
            decoded.rescaled_bit_depth,
            float(usable.std()),
            saturation,
            magnification,
            agreement,
            edge,
            distance,
            confidence,
        )
        return Prediction(
            predicted_class=b.classes[pred],
            confidence=confidence,
            probabilities={c: float(p) for c, p in zip(b.classes, probs, strict=True)},
            low_confidence=confidence < self.low_confidence,
            n_patches=len(patches),
            patch_agreement=agreement,
            mahalanobis=distance,
            edge_band_share=edge,
            warnings=warnings,
        )

    def _warnings(
        self,
        shape: tuple[int, int],
        was_colour: bool,
        rescaled: bool,
        intensity_std: float,
        saturation: float,
        magnification: float | None,
        agreement: float,
        edge: float,
        distance: float,
        confidence: float,
    ) -> list[DomainWarning]:
        d = self.bundle.domain
        out: list[DomainWarning] = []
        lo, hi = d.magnification_range
        if magnification is None:
            out.append(
                DomainWarning(
                    "magnification_unknown",
                    "Magnification not given. The model is "
                    "sensitive to scale (shrinking images by 25 % lowered macro-F1 "
                    "in cross-validation); send images at a magnification and pixel "
                    "size comparable to the training data.",
                )
            )
        elif not lo <= magnification <= hi:
            out.append(
                DomainWarning(
                    "magnification_out_of_range",
                    f"Magnification {magnification:g}x "
                    f"is outside the training range ({lo:g}x-{hi:g}x).",
                )
            )
        if (shape[1], shape[0]) != d.train_size:
            out.append(
                DomainWarning(
                    "size_differs",
                    f"Image size {shape[1]}x{shape[0]} differs from "
                    f"the training images ({d.train_size[0]}x{d.train_size[1]}); "
                    "check that the pixel size and the data-bar crop are comparable.",
                )
            )
        if was_colour:
            out.append(
                DomainWarning(
                    "colour_converted",
                    "Colour image converted to grayscale; the "
                    "model was trained on grayscale SEM micrographs.",
                )
            )
        if rescaled:
            out.append(
                DomainWarning("bit_depth_rescaled", "High bit-depth image rescaled to 8 bits.")
            )
        if intensity_std < d.intensity_std_p1:
            out.append(
                DomainWarning(
                    "low_contrast",
                    "Very low contrast compared with the training "
                    "images (below their 1st percentile).",
                )
            )
        if saturation > d.saturation_p99:
            out.append(
                DomainWarning(
                    "saturated",
                    "Unusually many saturated pixels compared with the "
                    "training images (above their 99th percentile).",
                )
            )
        if agreement < d.patch_agreement_min:
            out.append(
                DomainWarning(
                    "patch_disagreement",
                    f"Only {agreement:.0%} of the patches agree "
                    "with the image-level class; the field of view may be mixed.",
                )
            )
        if edge >= d.edge_band_threshold:
            out.append(
                DomainWarning(
                    "edge_evidence",
                    f"{edge:.0%} of the evidence lies in one image "
                    "border band. In cross-validation (post hoc analysis), images with "
                    "at least 20 % of the evidence in one border band had a higher "
                    "error rate (0.39 vs 0.13); check the image borders.",
                )
            )
        if distance > d.mahalanobis_p99:
            out.append(
                DomainWarning(
                    "out_of_distribution",
                    "The image features are far from the "
                    "training images (above the 99th percentile of held-out training "
                    "distances).",
                )
            )
        if confidence < self.low_confidence:
            out.append(
                DomainWarning(
                    "low_confidence",
                    f"Highest class probability {confidence:.2f} is "
                    f"below {self.low_confidence:g}; review the image manually.",
                )
            )
        return out
