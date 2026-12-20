"""API tests with a synthetic bundle and a fake backbone (no model files, no torch)."""

import builtins
import io
import os
import tempfile

import numpy as np
import pytest
from PIL import Image

from conftest import CLASSES, FakeBackbone, encode, make_bundle

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from dferrite.api.app import Settings, create_app  # noqa: E402
from dferrite.infer.predict import Predictor  # noqa: E402

LIMIT = 1024 * 1024
KEY = "k" * 40


def client_for(predictor=None, **settings) -> TestClient:
    options = {"max_upload_bytes": LIMIT, "api_keys": KEY, "demo_enabled": True, **settings}
    return TestClient(create_app(Settings(**options), predictor=predictor))


@pytest.fixture
def client():
    predictor = Predictor(make_bundle(), FakeBackbone(), max_pixels=2_000_000)
    with client_for(predictor) as c:
        yield c


@pytest.fixture
def no_model(tmp_path):
    with client_for(model_dir=tmp_path / "missing") as c:
        yield c


def post(client, data, ctype="image/png", **params):
    headers = {"Content-Type": ctype, "X-API-Key": KEY}
    return client.post("/predict", content=data, headers=headers, params=params)


def test_health_reports_the_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == {
        "name": "test_model",
        "version": "test_model",
        "onnx_sha256": "0" * 64,
        "classes": CLASSES,
    }
    assert len(response.headers["X-Request-ID"]) == 32


def test_without_model_health_and_predict_are_503(no_model, micrograph):
    assert no_model.get("/health").status_code == 503
    assert no_model.get("/health").json() == {"status": "unavailable", "model": None}
    assert post(no_model, encode(micrograph)).status_code == 503


def test_predict_png(client, micrograph):
    response = post(client, encode(micrograph), magnification=1000)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_class"] in CLASSES
    assert set(body["probabilities"]) == set(CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["n_patches"] == 9
    assert body["low_confidence_threshold"] == 0.6
    assert body["model"]["onnx_sha256"] == "0" * 64
    assert "magnification_unknown" not in {w["code"] for w in body["warnings"]}


def test_predict_tiff_and_content_type_parameters(client, micrograph):
    response = post(client, encode(micrograph, "TIFF"), "image/tiff; charset=binary")
    assert response.status_code == 200
    assert "magnification_unknown" in {w["code"] for w in response.json()["warnings"]}


def test_magnification_out_of_range_and_invalid(client, micrograph):
    far = post(client, encode(micrograph), magnification=500_000)
    assert "magnification_out_of_range" in {w["code"] for w in far.json()["warnings"]}
    assert post(client, encode(micrograph), magnification=0).status_code == 422
    assert post(client, encode(micrograph), magnification="abc").status_code == 422
    assert post(client, encode(micrograph), crop_bottom=-1).status_code == 422


@pytest.mark.parametrize("ctype", ["application/octet-stream", "image/gif", "text/plain", ""])
def test_unsupported_type_is_415(client, micrograph, ctype):
    assert post(client, encode(micrograph), ctype).status_code == 415


def test_declared_type_must_match_content(client, micrograph):
    assert post(client, encode(micrograph, "PNG"), "image/jpeg").status_code == 415


def test_body_over_limit_is_413(client):
    assert post(client, b"\x89PNG\r\n\x1a\n" + b"0" * LIMIT).status_code == 413


def test_streamed_body_over_limit_is_413(client):
    def chunks():
        yield b"\x89PNG\r\n\x1a\n"
        for _ in range(LIMIT // 65536 + 2):
            yield b"0" * 65536

    headers = {"Content-Type": "image/png", "X-API-Key": KEY}
    response = client.post("/predict", content=chunks(), headers=headers)
    assert response.status_code == 413


def test_empty_and_corrupt_bodies_are_400(client, micrograph):
    assert post(client, b"").status_code == 400
    assert post(client, encode(micrograph)[:300]).status_code == 400


def test_too_small_too_large_and_multiframe_are_422(client, micrograph):
    assert post(client, encode(micrograph[:150, :150])).status_code == 422
    big = np.zeros((1500, 1500), dtype=np.uint8)
    assert post(client, encode(big)).status_code == 422  # over 2e6 pixels
    buffer = io.BytesIO()
    frame = Image.fromarray(micrograph)
    frame.save(buffer, format="TIFF", save_all=True, append_images=[frame])
    assert post(client, buffer.getvalue(), "image/tiff").status_code == 422


def test_colour_image_is_converted_with_a_warning(client, micrograph):
    colour = np.repeat(micrograph[..., None], 3, axis=2)
    colour[..., 2] = 255 - colour[..., 2]
    response = post(client, encode(colour), magnification=1000)
    assert response.status_code == 200
    assert "colour_converted" in {w["code"] for w in response.json()["warnings"]}


def test_low_confidence_is_flagged(micrograph):
    predictor = Predictor(make_bundle(), FakeBackbone(scale=0.0))
    with client_for(predictor) as c:
        body = post(c, encode(micrograph), magnification=1000).json()
    assert body["low_confidence"] is True
    assert "low_confidence" in {w["code"] for w in body["warnings"]}


def test_errors_do_not_leak_internals(client, micrograph):
    body = post(client, encode(micrograph)[:300]).json()
    assert set(body) == {"detail"}
    assert "Traceback" not in body["detail"] and "\\" not in body["detail"]


WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


@pytest.fixture
def forbid_disk_writes(monkeypatch):
    """Fail on any attempt to open a file for writing or to create a temporary file."""
    attempts: list[str] = []
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            attempts.append(f"open({file!r}, {mode!r})")
            raise AssertionError(f"disk write attempted: {file!r} ({mode})")
        return real_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & WRITE_FLAGS:
            attempts.append(f"os.open({path!r})")
            raise AssertionError(f"disk write attempted: {path!r}")
        return real_os_open(path, flags, *args, **kwargs)

    def no_temp(*args, **kwargs):
        attempts.append("tempfile")
        raise AssertionError("temporary file attempted")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    for name in (
        "TemporaryFile",
        "NamedTemporaryFile",
        "SpooledTemporaryFile",
        "mkstemp",
        "mkdtemp",
        "TemporaryDirectory",
    ):
        monkeypatch.setattr(tempfile, name, no_temp)
    return attempts


def test_guard_detects_writes(tmp_path, forbid_disk_writes):
    with pytest.raises(AssertionError):
        (tmp_path / "x.bin").write_bytes(b"x")
    with pytest.raises(AssertionError), tempfile.NamedTemporaryFile():
        pass
    assert len(forbid_disk_writes) == 2


@pytest.mark.parametrize(("fmt", "ctype"), [("PNG", "image/png"), ("TIFF", "image/tiff")])
def test_predict_never_writes_to_disk(client, micrograph, forbid_disk_writes, fmt, ctype):
    response = post(client, encode(micrograph, fmt), ctype, magnification=1000)
    assert response.status_code == 200, response.text
    assert post(client, encode(micrograph)[:300]).status_code == 400
    assert post(client, b"\x89PNG\r\n\x1a\n" + b"0" * LIMIT).status_code == 413
    assert forbid_disk_writes == []
