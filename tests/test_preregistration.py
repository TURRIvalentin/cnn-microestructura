"""The Phase 2 pre-registration is frozen: changes go in dated amendment files instead."""

import hashlib
from pathlib import Path

import yaml

EXPERIMENTS = Path(__file__).resolve().parents[1] / "configs" / "experiments"
PREREG = EXPERIMENTS / "phase2_preregistration.yaml"
FROZEN_SHA256 = "a43334ac92f13d156a5c47a162c94301b052dd673d62952c0d024457ccd631a5"


def test_preregistration_is_unchanged():
    content = PREREG.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == FROZEN_SHA256, (
        "phase2_preregistration.yaml is frozen; add a dated phase2_amendment_<NN>.yaml instead"
    )


def test_fine_tuning_fixes_every_hyperparameter():
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    e7 = next(e for e in prereg["experiments"] if e["id"] == "E7")["training"]
    required = [
        "seed",
        "epochs",
        "batch_size",
        "optimizer",
        "lr",
        "weight_decay",
        "scheduler",
        "batchnorm",
        "loss",
        "augmentation",
        "initialisation",
        "regularisation",
        "checkpointing",
    ]
    assert not [k for k in required if k not in e7]


def test_amendments_are_dated_and_justified():
    for path in sorted(EXPERIMENTS.glob("phase2_amendment_*.yaml")):
        amendment = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert {"date", "changes", "reason"} <= set(amendment), path.name
