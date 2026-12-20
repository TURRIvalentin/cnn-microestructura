"""Class activation maps for models whose head is linear on globally pooled features.

For a CNN followed by global average pooling and a linear classifier (the frozen probe
StandardScaler + LogisticRegression, or a fine-tuned timm model), the logit of class
``c`` is the spatial mean of the class map

    M_c(x, y) = sum_k w'_ck f_k(x, y) + b'_c

so the CAM decomposes the logit exactly. The StandardScaler is folded into the weights
(``w' = w / sigma``, ``b' = b - w mu / sigma``). Grad-CAM on an earlier layer is also
provided as a higher-resolution complement; unlike the CAM it is not an exact
decomposition of the logit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.pipeline import Pipeline
from torch import nn


@dataclass(frozen=True)
class LinearHead:
    """Affine map from pooled features to logits: ``logits = features @ weight.T + bias``."""

    weight: np.ndarray
    bias: np.ndarray
    classes: list[str]

    def logits(self, pooled: np.ndarray) -> np.ndarray:
        """Logits of pooled features ``(N, K)``."""
        return pooled @ self.weight.T + self.bias


def head_from_probe(probe: Pipeline, classes: Sequence[str]) -> LinearHead:
    """Fold a ``StandardScaler + LogisticRegression`` pipeline into one linear head.

    Args:
        probe: Fitted pipeline whose first step is a StandardScaler and last step a
            multinomial LogisticRegression.
        classes: Output order of the classes.

    Returns:
        Head whose logits equal ``probe.decision_function`` (columns in ``classes`` order).
    """
    scaler, logreg = probe[0], probe[-1]
    if len(logreg.classes_) < 3:
        raise ValueError("binary logistic regression has a single logit; not supported")
    weight = logreg.coef_ / scaler.scale_
    bias = logreg.intercept_ - (logreg.coef_ * scaler.mean_ / scaler.scale_).sum(axis=1)
    order = [list(logreg.classes_).index(c) for c in classes]
    return LinearHead(
        weight[order].astype(np.float64), bias[order].astype(np.float64), list(classes)
    )


def head_from_linear(layer: nn.Linear, classes: Sequence[str]) -> LinearHead:
    """Linear head of a fine-tuned model (output units already in ``classes`` order)."""
    return LinearHead(
        layer.weight.detach().double().numpy(), layer.bias.detach().double().numpy(), list(classes)
    )


def class_maps(feature_maps: np.ndarray, head: LinearHead) -> np.ndarray:
    """CAM of every class: ``(N, K, h, w)`` feature maps -> ``(N, C, h, w)`` logit maps."""
    return np.einsum("ck,nkhw->nchw", head.weight, feature_maps) + head.bias[None, :, None, None]


def discriminative_maps(maps: np.ndarray) -> np.ndarray:
    """Class maps minus their mean over classes (softmax only depends on logit differences)."""
    return maps - maps.mean(axis=1, keepdims=True)


def gradcam(
    model: nn.Module,
    layer: nn.Module,
    head: LinearHead,
    x: torch.Tensor,
    class_index: Sequence[int],
) -> np.ndarray:
    """Grad-CAM of ``layer`` for one target class per input.

    The logits are recomputed as ``head(global_mean(model.forward_features(x)))`` so the
    same code serves the frozen probe and fine-tuned models.

    Args:
        model: timm model exposing ``forward_features``.
        layer: Module whose output is explained (e.g. ``model.layer3``).
        head: Linear head on the pooled features.
        x: Normalised input batch ``(N, 3, H, W)``.
        class_index: Target class of each input.

    Returns:
        ``(N, h, w)`` non-negative maps at the resolution of ``layer``.
    """
    store: dict[str, torch.Tensor] = {}

    def hook(_module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
        store["activation"] = output

    handle = layer.register_forward_hook(hook)
    try:
        model.eval()
        with torch.enable_grad():
            features = model.forward_features(x)
            pooled = features.mean(dim=(2, 3)).double()
            weight = torch.from_numpy(head.weight)
            bias = torch.from_numpy(head.bias)
            logits = pooled @ weight.T + bias
            target = logits[torch.arange(len(x)), torch.as_tensor(list(class_index))]
            activation = store["activation"]
            # gradient w.r.t. the activation only: model parameters get no .grad
            (grad,) = torch.autograd.grad(target.sum(), activation)
        alpha = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((alpha * activation.detach()).sum(dim=1))
        return cam.double().numpy()
    finally:
        handle.remove()


def upsample(maps: np.ndarray, size: int) -> np.ndarray:
    """Bilinear upsampling of ``(N, h, w)`` maps to ``(N, size, size)``."""
    t = torch.from_numpy(np.ascontiguousarray(maps, dtype=np.float64))[:, None]
    out = nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return out[:, 0].numpy()


def stitch(
    patch_maps: np.ndarray,
    corners: Sequence[tuple[int, int]],
    patch_size: int,
    box: tuple[int, int, int, int],
) -> np.ndarray:
    """Assemble per-patch maps into one map over the usable area, averaging overlaps.

    Args:
        patch_maps: ``(P, h, w)`` maps, one per patch.
        corners: Top-left ``(x, y)`` of every patch in image coordinates.
        patch_size: Patch side in pixels.
        box: Usable area ``(x0, y0, x1, y1)`` in image coordinates.

    Returns:
        ``(y1 - y0, x1 - x0)`` map; pixels covered by no patch are NaN.
    """
    x0, y0, x1, y1 = box
    total = np.zeros((y1 - y0, x1 - x0))
    count = np.zeros_like(total)
    for patch, (x, y) in zip(upsample(patch_maps, patch_size), corners, strict=True):
        total[y - y0 : y - y0 + patch_size, x - x0 : x - x0 + patch_size] += patch
        count[y - y0 : y - y0 + patch_size, x - x0 : x - x0 + patch_size] += 1
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)
