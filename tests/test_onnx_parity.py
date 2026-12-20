"""ONNX/PyTorch parity on every training image (slow; needs the exported model and torch).

Checks, over all images of the manifest:
    - the API decoder yields the same grey levels as the training loader;
    - ONNX feature maps match the PyTorch backbone (max abs diff <= 1e-4);
    - Predictor probabilities match the deployment probe applied to the cached training
      features with the same temperature (max abs diff <= 1e-5), with identical argmax.
"""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_DIR = DATA / "models" / "resnet18_logreg_v1"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="model not exported"),
]

MAPS_TOL = 1e-4
PROBS_TOL = 1e-5
CONTENT_TYPES = {".tif": "image/tiff", ".tiff": "image/tiff", ".png": "image/png"}


class Recorder:
    """Wrap a backbone and keep its last input and output."""

    def __init__(self, backbone):
        self.backbone = backbone
        self.x = self.y = None

    def __call__(self, x):
        self.x, self.y = x, self.backbone(x)
        return self.y


def test_onnx_matches_pytorch_and_the_probe():
    torch = pytest.importorskip("torch")
    joblib = pytest.importorskip("joblib")
    pd = pytest.importorskip("pandas")
    from dferrite.data.config import load_data_config
    from dferrite.data.manifest import read_manifest
    from dferrite.data.patches import load_grayscale
    from dferrite.infer.bundle import ModelBundle, OnnxBackbone
    from dferrite.infer.predict import Predictor
    from dferrite.infer.preprocess import decode_image
    from dferrite.models.backbones import create_backbone, fetch_weights, load_backbone_specs
    from dferrite.models.features import load_features

    cfg = load_data_config(ROOT / "configs" / "data" / "uhcsdb.yaml")
    manifest = read_manifest(DATA / cfg.manifest)
    patches = pd.read_csv(DATA / cfg.patches.output)
    image_root = DATA / cfg.image_root

    bundle = ModelBundle.load(MODEL_DIR)
    recorder = Recorder(OnnxBackbone(MODEL_DIR / "model.onnx"))
    predictor = Predictor(bundle, recorder)

    spec = load_backbone_specs(ROOT / "configs" / "models" / "backbones.yaml")["resnet18"]
    model = create_backbone(spec, fetch_weights(spec), num_classes=0).eval()

    meta = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
    assert float(meta["temperature"]["value"]) == pytest.approx(bundle.temperature)
    probe = joblib.load(MODEL_DIR / "probe.joblib")
    features = load_features(DATA / "features" / cfg.name / "resnet18", patches)
    logits = probe.decision_function(features) / bundle.temperature
    logits -= logits.max(axis=1, keepdims=True)
    patch_probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    order = list(probe.classes_)
    patch_probs = patch_probs[:, [order.index(c) for c in bundle.classes]]

    maps_gap, probs_gap, mismatches = 0.0, 0.0, []
    for f in manifest["filename"]:
        path = image_root / f
        data = path.read_bytes()
        ctype = CONTENT_TYPES[path.suffix.lower()]
        decoded = decode_image(data, ctype, max_pixels=predictor.max_pixels)
        np.testing.assert_array_equal(decoded.gray, load_grayscale(path), err_msg=f)

        prediction = predictor.predict(data, ctype, magnification=1000.0)
        with torch.inference_mode():
            reference = model.forward_features(torch.from_numpy(recorder.x)).numpy()
        maps_gap = max(maps_gap, float(np.abs(recorder.y - reference).max()))

        expected = patch_probs[(patches["filename"] == f).to_numpy()].mean(axis=0)
        got = np.array([prediction.probabilities[c] for c in bundle.classes])
        probs_gap = max(probs_gap, float(np.abs(got - expected).max()))
        if got.argmax() != expected.argmax():
            mismatches.append(f)

    print(f"\nmax |onnx - torch| = {maps_gap:.2e}; max |probs - probe| = {probs_gap:.2e}")
    assert maps_gap <= MAPS_TOL
    assert probs_gap <= PROBS_TOL
    assert mismatches == []
