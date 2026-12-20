"""Pre-registered fine-tuning (E7) with resumable per-fold checkpoints.

Every setting comes from the frozen pre-registration (see
:meth:`FinetuneConfig.from_preregistration`): AdamW with separate learning rates for
backbone and head, weight decay on weights only, per-step linear warm-up then cosine
decay, inverse-frequency weighted cross-entropy and physically plausible
augmentations (dihedral symmetries, ±brightness/contrast, light Gaussian noise; no
rescaling, because scale carries information).

A checkpoint is written atomically after every epoch with the model, optimiser,
scheduler and every RNG state (Python, NumPy, torch and the DataLoader generator),
so an interrupted fold resumes from its last complete epoch and reproduces the
uninterrupted run.
"""

from __future__ import annotations

import math
import os
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dferrite.models.backbones import to_model_input

CHECKPOINT = "last.pt"


@dataclass(frozen=True)
class FinetuneConfig:
    """Fine-tuning hyperparameters (values fixed by the pre-registration)."""

    epochs: int = 6
    crops_per_image: int = 4
    crop_size: int = 224
    batch_size: int = 32
    drop_last: bool = True
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.05
    warmup_start: float = 0.01
    brightness: float = 0.10
    contrast: float = 0.10
    noise_sigma: float = 0.01
    noise_probability: float = 0.5

    @classmethod
    def from_preregistration(cls, e7: dict[str, Any]) -> FinetuneConfig:
        """Build the config from the E7 block of the pre-registration YAML."""
        t = e7["training"]
        aug = t["augmentation"]

        def leading_number(text: str) -> float:
            match = re.search(r"\d+(?:\.\d+)?", str(text))
            if match is None:
                raise ValueError(f"no number in {text!r}")
            return float(match.group())

        return cls(
            epochs=int(t["epochs"]),
            crops_per_image=int(leading_number(t["samples_per_epoch"])),
            batch_size=int(t["batch_size"]),
            drop_last=bool(t["drop_last"]),
            lr_backbone=float(t["lr"]["backbone"]),
            lr_head=float(t["lr"]["head"]),
            betas=tuple(float(b) for b in t["optimizer"]["betas"]),  # type: ignore[arg-type]
            eps=float(t["optimizer"]["eps"]),
            weight_decay=float(t["weight_decay"]["value"]),
            brightness=leading_number(aug["brightness"]) / 100,
            contrast=leading_number(aug["contrast"]) / 100,
            noise_sigma=float(aug["gaussian_noise"]["sigma"]),
            noise_probability=float(aug["gaussian_noise"]["probability"]),
        )


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and make torch deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def augment(patch: torch.Tensor, cfg: FinetuneConfig) -> torch.Tensor:
    """Random dihedral symmetry, brightness/contrast jitter and Gaussian noise.

    Args:
        patch: ``(1, H, W)`` float tensor with intensities in ``[0, 1]``.
        cfg: Augmentation strengths.

    Returns:
        Augmented tensor of the same shape, clipped to ``[0, 1]``.
    """
    k = int(torch.randint(0, 4, (1,)))
    patch = torch.rot90(patch, k, dims=(1, 2))
    if torch.rand(()) < 0.5:
        patch = torch.flip(patch, dims=(2,))
    brightness = 1 + (2 * torch.rand(()) - 1) * cfg.brightness
    contrast = 1 + (2 * torch.rand(()) - 1) * cfg.contrast
    patch = patch * brightness
    patch = patch.mean() + (patch - patch.mean()) * contrast
    if torch.rand(()) < cfg.noise_probability:
        patch = patch + torch.randn_like(patch) * cfg.noise_sigma
    return patch.clamp(0.0, 1.0)


class RandomCropDataset(Dataset):
    """``crops_per_image`` random square crops per image and epoch, augmented on the fly.

    Images are the usable areas (already cropped), stored as ``uint8`` arrays.
    Randomness comes from the global torch RNG (``num_workers=0``), which the
    checkpoints save and restore.
    """

    def __init__(
        self,
        images: list[np.ndarray],
        labels: np.ndarray,
        cfg: FinetuneConfig,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> None:
        """Store images, integer labels and augmentation settings."""
        if len(images) != len(labels):
            raise ValueError("one label per image is required")
        self.images, self.labels, self.cfg = images, labels, cfg
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        """Crops per epoch."""
        return len(self.images) * self.cfg.crops_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Random crop of image ``index % n_images``, augmented and normalised."""
        i = index % len(self.images)
        image, size = self.images[i], self.cfg.crop_size
        height, width = image.shape
        y = int(torch.randint(0, height - size + 1, (1,)))
        x = int(torch.randint(0, width - size + 1, (1,)))
        patch = torch.from_numpy(image[y : y + size, x : x + size].astype(np.float32) / 255.0)
        patch = augment(patch.unsqueeze(0), self.cfg).repeat(3, 1, 1)
        return (patch - self.mean) / self.std, int(self.labels[i])


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights ``n / (n_classes * n_c)`` from training labels."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"every class needs training images, got counts {counts.tolist()}")
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def parameter_groups(model: nn.Module, cfg: FinetuneConfig) -> list[dict[str, Any]]:
    """AdamW groups: backbone/head x decay/no-decay (biases and norm parameters undecayed)."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {
        (h, d): [] for h in (False, True) for d in (False, True)
    }
    for param in model.parameters():
        if param.requires_grad:
            groups[(id(param) in head_ids, param.ndim > 1)].append(param)
    return [
        {
            "params": params,
            "lr": cfg.lr_head if is_head else cfg.lr_backbone,
            "weight_decay": cfg.weight_decay if decay else 0.0,
            "name": f"{'head' if is_head else 'backbone'}_{'decay' if decay else 'no_decay'}",
        }
        for (is_head, decay), params in groups.items()
        if params
    ]


def lr_factor(steps_per_epoch: int, epochs: int, warmup_start: float) -> Callable[[int], float]:
    """Per-step multiplier: linear warm-up during epoch 1, then cosine decay to 0."""
    total = steps_per_epoch * epochs

    def factor(step: int) -> float:
        if step < steps_per_epoch:
            return warmup_start + (1 - warmup_start) * step / steps_per_epoch
        progress = (step - steps_per_epoch) / max(1, total - steps_per_epoch)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return factor


def capture_rng(generator: torch.Generator) -> dict[str, Any]:
    """Every RNG state that influences training."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
    }


def restore_rng(state: dict[str, Any], generator: torch.Generator) -> None:
    """Inverse of :func:`capture_rng`."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])


def save_atomic(obj: object, path: Path) -> None:
    """``torch.save`` to a temporary file, then rename (no half-written checkpoints)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@dataclass
class TrainResult:
    """Outcome of :func:`train_fold`."""

    model: nn.Module
    history: list[dict[str, float]]
    resumed_from_epoch: int


def train_fold(
    model: nn.Module,
    images: list[np.ndarray],
    labels: np.ndarray,
    n_classes: int,
    cfg: FinetuneConfig,
    seed: int,
    checkpoint_dir: Path,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Fine-tune ``model`` (already seeded and built) with per-epoch resumable checkpoints.

    Args:
        model: timm model with a fresh ``n_classes`` head.
        images: Usable-area ``uint8`` training images.
        labels: Integer label per image.
        n_classes: Number of classes.
        cfg: Hyperparameters.
        seed: Fold seed (also seeds the DataLoader generator).
        checkpoint_dir: ``.../fold<k>/``; ``last.pt`` is written there after every epoch.
        mean: Normalisation mean of the pretrained weights.
        std: Normalisation std of the pretrained weights.
        log: Progress callback.

    Returns:
        The trained model (final weights), per-epoch history and the resume epoch.
    """
    generator = torch.Generator().manual_seed(seed)
    dataset = RandomCropDataset(images, labels, cfg, mean, std)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=cfg.drop_last,
        num_workers=0,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg), betas=cfg.betas, eps=cfg.eps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_factor(len(loader), cfg.epochs, cfg.warmup_start)
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights(labels, n_classes))

    start_epoch, history = 0, []
    path = checkpoint_dir / CHECKPOINT
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], generator)
        start_epoch, history = state["epoch"], state["history"]
        log(f"resumed after epoch {start_epoch}")
    resumed_from = start_epoch

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        total, seen, correct = 0.0, 0, 0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(y)
            seen += len(y)
            correct += int((logits.argmax(1) == y).sum())
        record = {
            "epoch": epoch + 1,
            "train_loss": total / seen,
            "train_accuracy": correct / seen,
            "lr_backbone_end": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        save_atomic(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "history": history,
                "rng": capture_rng(generator),
                "seed": seed,
            },
            path,
        )
        log(f"epoch {epoch + 1}/{cfg.epochs}: loss {record['train_loss']:.4f}")
    model.eval()
    return TrainResult(model=model, history=history, resumed_from_epoch=resumed_from)


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    patches: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_size: int = 64,
) -> np.ndarray:
    """Logits of ``uint8`` patches ``(N, H, W)`` in eval mode (BatchNorm uses running stats)."""
    model.eval()
    out = [
        model(to_model_input(patches[i : i + batch_size], mean, std)).numpy()
        for i in range(0, len(patches), batch_size)
    ]
    return np.concatenate(out).astype(np.float64)
