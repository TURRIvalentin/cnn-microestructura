"""Tests for the inference package (validation, preprocessing, prediction, bundles)."""

import json

import numpy as np
import pytest
from PIL import Image

from conftest import CLASSES, FakeBackbone, encode, make_bundle
from dferrite.data.config import CropSpec
from dferrite.data.grid import patch_grid
from dferrite.infer.bundle import HEAD_FILE, META_FILE, ONNX_FILE, ModelBundle, sha256_file
from dferrite.infer.predict import Predictor, edge_band_share
from dferrite.infer.preprocess import (
    InputError,
    decode_image,
    make_patches,
    sniff_format,
    to_input,
)


def codes(prediction) -> set[str]:
    return {w.code for w in prediction.warnings}


@pytest.mark.parametrize(("fmt", "ctype"), [("PNG", "image/png"), ("TIFF", "image/tiff")])
def test_decode_roundtrip_is_lossless(micrograph, fmt, ctype):
    decoded = decode_image(encode(micrograph, fmt), ctype, max_pixels=10**7)
    np.testing.assert_array_equal(decoded.gray, micrograph)
    assert decoded.format == fmt and not decoded.was_colour


def test_decode_jpeg(micrograph):
    decoded = decode_image(encode(micrograph, "JPEG", quality=95), "image/jpeg", max_pixels=10**7)
    assert decoded.gray.shape == micrograph.shape


def test_sniff_format():
    assert sniff_format(b"\x89PNG\r\n\x1a\nxxx") == "PNG"
    assert sniff_format(b"II*\x00") == "TIFF" and sniff_format(b"MM\x00*") == "TIFF"
    assert sniff_format(b"\xff\xd8\xff\xe0") == "JPEG"
    assert sniff_format(b"GIF89a") is None


@pytest.mark.parametrize(
    ("data_fmt", "ctype"), [("PNG", "image/jpeg"), ("JPEG", "image/png"), ("PNG", "image/gif")]
)
def test_type_mismatch_or_unsupported_is_415(micrograph, data_fmt, ctype):
    with pytest.raises(InputError) as err:
        decode_image(encode(micrograph, data_fmt), ctype, max_pixels=10**7)
    assert err.value.status_code == 415


def test_corrupt_image_is_400(micrograph):
    data = encode(micrograph, "PNG")[:200]
    with pytest.raises(InputError) as err:
        decode_image(data, "image/png", max_pixels=10**7)
    assert err.value.status_code == 400


def test_pixel_limit_is_422(micrograph):
    with pytest.raises(InputError) as err:
        decode_image(encode(micrograph), "image/png", max_pixels=1000)
    assert err.value.status_code == 422


def test_multiframe_tiff_is_422(micrograph):
    import io

    buffer = io.BytesIO()
    frames = [Image.fromarray(micrograph), Image.fromarray(micrograph)]
    frames[0].save(buffer, format="TIFF", save_all=True, append_images=frames[1:])
    with pytest.raises(InputError) as err:
        decode_image(buffer.getvalue(), "image/tiff", max_pixels=10**7)
    assert err.value.status_code == 422


def test_colour_is_detected_and_grey_rgb_is_not(micrograph):
    grey_rgb = np.repeat(micrograph[..., None], 3, axis=2)
    assert not decode_image(encode(grey_rgb), "image/png", max_pixels=10**7).was_colour
    colour = grey_rgb.copy()
    colour[..., 0] = 255 - colour[..., 0]
    assert decode_image(encode(colour), "image/png", max_pixels=10**7).was_colour


def test_16_bit_is_rescaled():
    image = (np.arange(645 * 522, dtype=np.uint32).reshape(522, 645) % 65536).astype(np.uint16)
    decoded = decode_image(encode(image, "PNG"), "image/png", max_pixels=10**7)
    assert decoded.rescaled_bit_depth and decoded.gray.dtype == np.uint8
    assert decoded.gray.max() == 255


def test_make_patches_matches_the_training_grid(micrograph):
    crop = CropSpec(bottom=38)
    patches, corners, box = make_patches(micrograph, crop, 224)
    assert corners == patch_grid(645, 522, crop, 224) and len(patches) == 9
    assert box == (0, 0, 645, 484)
    x, y = corners[4]
    np.testing.assert_array_equal(patches[4], micrograph[y : y + 224, x : x + 224])
    assert patches.max() < 255  # data bar excluded


def test_too_small_image_is_422():
    with pytest.raises(InputError) as err:
        make_patches(np.zeros((200, 300), dtype=np.uint8), CropSpec(bottom=38), 224)
    assert err.value.status_code == 422


def test_to_input_matches_training_normalisation():
    torch = pytest.importorskip("torch")
    from dferrite.models.backbones import to_model_input

    patches = np.random.default_rng(0).integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    expected = to_model_input(patches, mean, std).numpy()
    np.testing.assert_array_equal(to_input(patches, mean, std), expected)
    assert isinstance(torch.__version__, str)


def test_predictor_outputs_a_distribution(micrograph):
    backbone = FakeBackbone()
    prediction = Predictor(make_bundle(), backbone).predict(
        encode(micrograph), "image/png", magnification=1000
    )
    assert backbone.calls == 1
    assert prediction.predicted_class in CLASSES
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert prediction.confidence == max(prediction.probabilities.values())
    assert prediction.n_patches == 9
    assert 0 <= prediction.edge_band_share <= 1
    assert "magnification_unknown" not in codes(prediction)


def test_magnification_warnings(micrograph):
    predictor = Predictor(make_bundle(), FakeBackbone())
    assert "magnification_unknown" in codes(predictor.predict(encode(micrograph), "image/png"))
    far = predictor.predict(encode(micrograph), "image/png", magnification=10**6)
    assert "magnification_out_of_range" in codes(far)


def test_domain_warnings(micrograph):
    bundle = make_bundle(mahalanobis_p99=0.0, intensity_std_p1=1e6, saturation_p99=-1.0)
    prediction = Predictor(bundle, FakeBackbone()).predict(
        encode(micrograph[:400, :500]), "image/png"
    )
    assert {"out_of_distribution", "low_contrast", "saturated", "size_differs"} <= codes(prediction)


def test_low_confidence_flag(micrograph):
    flat = Predictor(make_bundle(), FakeBackbone(scale=0.0)).predict(
        encode(micrograph), "image/png", magnification=1000
    )
    assert flat.confidence == pytest.approx(1 / 3)
    assert flat.low_confidence and "low_confidence" in codes(flat)


def test_crop_bottom_override(micrograph):
    predictor = Predictor(make_bundle(), FakeBackbone())
    assert predictor.predict(encode(micrograph), "image/png", crop_bottom=0).n_patches == 9
    with pytest.raises(InputError):
        predictor.predict(encode(micrograph), "image/png", crop_bottom=400)


def test_edge_band_share():
    assert edge_band_share(np.ones((100, 100))) == pytest.approx(0.10)
    m = np.zeros((100, 100))
    m[:, -3:] = 1
    assert edge_band_share(m) == pytest.approx(1.0)
    assert edge_band_share(np.zeros((5, 5))) == 0.0


def test_bundle_load_verifies_sha(tmp_path):
    (tmp_path / ONNX_FILE).write_bytes(b"onnx bytes")
    b = make_bundle()
    d = b.domain
    np.savez(
        tmp_path / HEAD_FILE,
        classes=np.array(b.classes),
        weight=b.weight,
        bias=b.bias,
        temperature=1.0,
        mean=np.array(b.mean),
        std=np.array(b.std),
        patch_size=224,
        crop_bottom=38,
        embedding_mean=d.embedding_mean,
        embedding_precision=d.embedding_precision,
        mahalanobis_p99=1.0,
        intensity_std_p1=1.0,
        saturation_p99=0.5,
        train_size=np.array([645, 522]),
        magnification_range=np.array([32.0, 98200.0]),
        edge_band_threshold=0.2,
        patch_agreement_min=0.5,
    )
    meta = {"name": "m", "onnx": {"sha256": sha256_file(tmp_path / ONNX_FILE)}}
    (tmp_path / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    loaded = ModelBundle.load(tmp_path)
    assert loaded.classes == CLASSES and loaded.domain.train_size == (645, 522)
    assert loaded.onnx_sha256 == meta["onnx"]["sha256"]

    (tmp_path / ONNX_FILE).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        ModelBundle.load(tmp_path)


def test_onnxruntime_telemetry_is_disabled(monkeypatch):
    pytest.importorskip("onnxruntime")
    from pathlib import Path

    from dferrite.infer.bundle import disable_onnxruntime_telemetry

    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
    disable_onnxruntime_telemetry()
    import os

    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")
    assert "ORT_DISABLE_TELEMETRY=1" in dockerfile
