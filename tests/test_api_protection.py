"""Protection of the public API: keys, demo limits, concurrency, timeouts, CORS, docs, logs."""

import asyncio
import hashlib
import io
import logging
from pathlib import Path

import pytest

from conftest import FakeBackbone, encode, make_bundle
from test_remote import CLIENT_ID, FakeAzure

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from dferrite.api.app import (  # noqa: E402
    ApiError,
    Settings,
    create_app,
    load_bundle_files,
    read_body,
)
from dferrite.infer.predict import Predictor  # noqa: E402

KEY = "k" * 40
MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "models" / "resnet18_logreg_v1"
OTHER = "z" * 40


def make_app(delay=0.0, **settings):
    options = {"api_keys": KEY, "demo_enabled": True, **settings}
    predictor = Predictor(make_bundle(), FakeBackbone(delay=delay))
    return create_app(Settings(**options), predictor=predictor)


@pytest.fixture
def image(micrograph):
    return encode(micrograph)


def predict(client, data, key=KEY, **headers):
    headers = {"Content-Type": "image/png", **({"X-API-Key": key} if key else {}), **headers}
    return client.post("/predict", content=data, headers=headers, params={"magnification": 1000})


def demo(client, data, **headers):
    headers = {"Content-Type": "image/png", **headers}
    return client.post("/demo/predict", content=data, headers=headers)


# --- API key -------------------------------------------------------------------------


def test_predict_requires_a_valid_key(image):
    with TestClient(make_app()) as c:
        missing = predict(c, image, key=None)
        assert missing.status_code == 401 and missing.headers["WWW-Authenticate"] == "ApiKey"
        assert predict(c, image, key=OTHER).status_code == 401
        assert predict(c, image).status_code == 200


def test_second_key_allows_rotation(image):
    with TestClient(make_app(api_keys=f"{KEY},{OTHER}")) as c:
        assert predict(c, image).status_code == 200
        assert predict(c, image, key=OTHER).status_code == 200


@pytest.mark.parametrize("keys", ["", "too-short"])
def test_no_or_invalid_keys_fail_closed(image, keys):
    with TestClient(make_app(api_keys=keys)) as c:
        assert predict(c, image, key="too-short").status_code == 401
        assert predict(c, image, key=KEY).status_code == 401


def test_key_rate_limit(image):
    with TestClient(make_app(api_rate_per_min=2)) as c:
        assert [predict(c, image).status_code for _ in range(2)] == [200, 200]
        limited = predict(c, image)
        assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
        assert predict(c, image, key=None).status_code == 401  # auth checked first


# --- demo ----------------------------------------------------------------------------


def test_demo_is_off_by_default(image):
    with TestClient(make_app(demo_enabled=False)) as c:
        assert demo(c, image).status_code == 404


def test_demo_needs_no_key_and_has_a_smaller_body_limit(image):
    with TestClient(make_app(demo_max_upload_bytes=len(image) - 1)) as c:
        assert demo(c, image).status_code == 413
    with TestClient(make_app()) as c:
        assert demo(c, image).status_code == 200


def test_demo_limit_per_ip_ignores_spoofed_entries(image):
    with TestClient(make_app(demo_rate_per_min=2, forwarded_hops=1)) as c:
        first = {"X-Forwarded-For": "6.6.6.6, 203.0.113.7"}
        spoofed = {"X-Forwarded-For": "7.7.7.7, 203.0.113.7"}
        assert demo(c, image, **first).status_code == 200
        assert demo(c, image, **spoofed).status_code == 200
        assert demo(c, image, **first).status_code == 429
        assert demo(c, image, **{"X-Forwarded-For": "198.51.100.9"}).status_code == 200


def test_demo_daily_limit(image):
    with TestClient(make_app(demo_rate_per_min=10, demo_rate_per_day=3)) as c:
        codes = [demo(c, image).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_demo_global_limit(image):
    app = make_app(demo_global_rate_per_min=2, forwarded_hops=1)
    with TestClient(app) as c:
        codes = [
            demo(c, image, **{"X-Forwarded-For": f"198.51.100.{i}"}).status_code for i in range(3)
        ]
    assert codes == [200, 200, 429]


def test_demo_rejections_do_not_read_the_body():
    with TestClient(make_app(demo_rate_per_min=1)) as c:
        assert demo(c, b"").status_code == 400  # admitted, empty body
        assert demo(c, b"").status_code == 429  # rejected before reading


# --- concurrency and timeouts --------------------------------------------------------


async def concurrent(app, requests):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.gather(*(client.post(**r) for r in requests))


def request_for(path, data, key=None, ip="198.51.100.1"):
    headers = {"Content-Type": "image/png", "X-Forwarded-For": ip}
    if key:
        headers["X-API-Key"] = key
    return {"url": path, "content": data, "headers": headers}


def test_demo_runs_one_prediction_at_a_time(image):
    app = make_app(delay=0.4, forwarded_hops=1)
    reqs = [request_for("/demo/predict", image, ip=f"198.51.100.{i}") for i in range(2)]
    responses = asyncio.run(concurrent(app, reqs))
    assert sorted(r.status_code for r in responses) == [200, 429]
    busy = next(r for r in responses if r.status_code == 429)
    assert busy.headers["Retry-After"] == "5"


def test_queue_timeout_returns_503(image):
    app = make_app(delay=0.5, max_concurrent=1, queue_timeout_s=0.05)
    reqs = [request_for("/predict", image, key=KEY) for _ in range(2)]
    responses = asyncio.run(concurrent(app, reqs))
    assert sorted(r.status_code for r in responses) == [200, 503]


def test_prediction_timeout_keeps_the_slot_until_the_work_ends(image):
    app = make_app(delay=0.3, max_concurrent=1, predict_timeout_s=0.05, queue_timeout_s=0.01)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post(**request_for("/predict", image, key=KEY))
            during = await client.post(**request_for("/predict", image, key=KEY))
            await asyncio.sleep(0.4)
            return first, during, app.state.limits.slots.locked()

    first, during, locked_after = asyncio.run(scenario())
    assert first.status_code == 504
    assert during.status_code in (503, 504)  # slot still held by the timed-out work
    assert not locked_after  # released once the work finished


class SlowRequest:
    headers: dict = {}

    async def stream(self):
        yield b"x"
        await asyncio.sleep(1)
        yield b"y"


def test_body_read_timeout():
    with pytest.raises(ApiError) as err:
        asyncio.run(read_body(SlowRequest(), 1000, timeout=0.05))
    assert err.value.status_code == 408


# --- CORS and docs -------------------------------------------------------------------


def preflight(client, origin, headers="content-type", path="/demo/predict"):
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": headers,
        },
    )


def test_cors_allows_only_the_demo_origin(image):
    with TestClient(make_app(cors_origins=("https://demo.example",))) as c:
        ok = preflight(c, "https://demo.example")
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == "https://demo.example"
        assert "access-control-allow-credentials" not in ok.headers
        assert preflight(c, "https://evil.example").status_code == 400
        assert preflight(c, "https://demo.example", "x-api-key", "/predict").status_code == 400
        simple = demo(c, image, Origin="https://demo.example")
        assert simple.headers["access-control-allow-origin"] == "https://demo.example"
        assert "Retry-After" in simple.headers["access-control-expose-headers"]


def test_no_cors_headers_by_default(image):
    with TestClient(make_app()) as c:
        assert "access-control-allow-origin" not in demo(c, image, Origin="https://x").headers


def test_docs_disabled_by_default():
    with TestClient(make_app()) as c:
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
    with TestClient(make_app(docs_enabled=True)) as c:
        assert c.get("/docs").status_code == 200
        assert "/demo/predict" in c.get("/openapi.json").json()["paths"]


# --- settings, model verification, logs ----------------------------------------------


def test_settings_from_env():
    s = Settings.from_env(
        {
            "API_KEYS": KEY,
            "DEMO_ENABLED": "true",
            "CORS_ORIGINS": "https://a.example, https://b.example",
            "FORWARDED_HOPS": "1",
            "MODEL_SHA256_ONNX": "ab" * 32,
            "DEMO_MAX_UPLOAD_MB": "5",
            "MODEL_BLOB_URL": "https://acct.blob.core.windows.net/models/v1",
        }
    )
    assert s.demo_enabled and s.forwarded_hops == 1
    assert s.cors_origins == ("https://a.example", "https://b.example")
    assert s.expected_sha256 == {"model.onnx": "ab" * 32}
    assert s.demo_max_upload_bytes == 5 * 1024 * 1024
    d = Settings.from_env({})
    assert not d.demo_enabled and not d.docs_enabled and d.cors_origins == ()
    assert d.max_upload_bytes == 10 * 1024 * 1024 and d.expected_sha256 == {}


def test_local_bundle_is_checked_against_expected_digests(tmp_path):
    for name in ("model.onnx", "head.npz", "model.json"):
        (tmp_path / name).write_bytes(name.encode())
    good = {"model.onnx": hashlib.sha256(b"model.onnx").hexdigest()}
    assert set(load_bundle_files(Settings(model_dir=tmp_path, expected_sha256=good))) == {
        "model.onnx",
        "head.npz",
        "model.json",
    }
    with pytest.raises(ValueError, match="mismatch"):
        load_bundle_files(Settings(model_dir=tmp_path, expected_sha256={"model.onnx": "0" * 64}))


def test_failed_model_load_reports_503(tmp_path):
    app = create_app(Settings(model_dir=tmp_path, api_keys=KEY, demo_enabled=True))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        r = c.post(
            "/demo/predict", content=b"\x89PNG\r\n\x1a\nxx", headers={"Content-Type": "image/png"}
        )
        assert r.status_code == 503 and r.headers["Retry-After"] == "10"


def test_logs_hold_no_key_ip_or_query(image):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger("dferrite.api")
    logger.addHandler(handler)
    try:
        with TestClient(make_app(forwarded_hops=1)) as c:
            predict(c, image, **{"X-Forwarded-For": "203.0.113.77"})
            demo(c, image, **{"X-Forwarded-For": "203.0.113.78"})
    finally:
        logger.removeHandler(handler)
    text = stream.getvalue()
    assert "path=/predict status=200" in text and "path=/demo/predict status=200" in text
    for secret in (KEY, "203.0.113.77", "203.0.113.78", "magnification"):
        assert secret not in text


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="model not exported")
def test_load_predictor_from_blob_matches_local_files():
    pytest.importorskip("onnxruntime")
    from dferrite.api.app import load_predictor
    from dferrite.infer.bundle import BUNDLE_FILES

    blobs = {name: (MODEL_DIR / name).read_bytes() for name in BUNDLE_FILES}
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}
    server = FakeAzure(blobs)
    try:
        remote = Settings(
            model_blob_url=f"{server.url}/models/v1",
            azure_client_id=CLIENT_ID,
            expected_sha256=expected,
        )
        local = Settings(model_dir=MODEL_DIR, expected_sha256=expected)
        image = (MODEL_DIR.parents[1] / "raw/uhcsdb/micrographs/micrograph1.tif").read_bytes()
        a = load_predictor(remote, server.env()).predict(image, "image/tiff", magnification=4910)
        b = load_predictor(local).predict(image, "image/tiff", magnification=4910)
        assert a.probabilities == b.probabilities

        tampered = dict(expected, **{"head.npz": "0" * 64})
        with pytest.raises(ValueError, match="head.npz SHA-256 mismatch"):
            load_predictor(Settings(model_dir=MODEL_DIR, expected_sha256=tampered))
    finally:
        server.close()
