"""Telemetry: envelope contents, privacy, non-blocking queue, and app integration."""

import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import FakeBackbone, encode, make_bundle
from dferrite.api.telemetry import ConnectionString, Telemetry, format_duration, request_item

IKEY = "00000000-1111-2222-3333-444444444444"


class Collector:
    """Fake ingestion endpoint storing every posted item."""

    def __init__(self, status=200):
        self.items: list[dict] = []
        self.paths: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.paths.append(self.path)
                outer.items.extend(json.loads(body))
                self.send_response(status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.connection_string = (
            f"InstrumentationKey={IKEY};IngestionEndpoint=http://127.0.0.1:{self.server.server_port}/;"
            "LiveEndpoint=https://example.invalid/"
        )

    def close(self):
        self.server.shutdown()


@pytest.fixture
def collector():
    c = Collector()
    yield c
    c.close()


def test_connection_string():
    cs = ConnectionString.parse(
        f"InstrumentationKey={IKEY};IngestionEndpoint=https://eastus2-3.in.applicationinsights.azure.com/"
    )
    assert cs.track_url == "https://eastus2-3.in.applicationinsights.azure.com/v2.1/track"
    with pytest.raises(ValueError):
        ConnectionString.parse("InstrumentationKey=x")
    assert Telemetry.from_connection_string("") is None
    assert Telemetry.from_connection_string("garbage") is None
    assert (
        Telemetry.from_connection_string(
            f"InstrumentationKey={IKEY};IngestionEndpoint=http://example.com"
        )
        is None
    )


def test_format_duration():
    assert format_duration(0.1784) == "00:00:00.178400"
    assert format_duration(3723.5) == "01:02:03.500000"
    assert format_duration(90_000) == "1.01:00:00.000000"


def test_request_item_holds_only_the_allowed_fields():
    item = request_item(
        IKEY,
        request_id="abc",
        method="POST",
        path="/predict",
        status=200,
        duration_s=0.2,
        predicted_class="pearlite",
        when=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
    )
    assert item["time"] == "2026-12-20T12:00:00.000Z"
    assert item["tags"]["ai.location.ip"] == "0.0.0.0"
    base = item["data"]["baseData"]
    assert base["name"] == "POST /predict" and base["responseCode"] == "200" and base["success"]
    assert base["properties"] == {"predicted_class": "pearlite"}
    assert set(base) == {
        "ver",
        "id",
        "name",
        "duration",
        "responseCode",
        "success",
        "url",
        "properties",
    }


def test_sender_posts_batches(collector):
    t = Telemetry(ConnectionString.parse(collector.connection_string), interval_s=60)
    for i in range(3):
        t.track_request(
            request_id=str(i), method="GET", path="/health", status=200, duration_s=0.01
        )
    t.close()
    assert collector.paths == ["/v2.1/track"] and len(collector.items) == 3 and t.sent == 3


def test_queue_is_bounded_and_failures_are_dropped():
    t = Telemetry(
        ConnectionString.parse(f"InstrumentationKey={IKEY};IngestionEndpoint=http://127.0.0.1:9"),
        max_queue=2,
        interval_s=60,
        timeout_s=0.5,
    )
    for i in range(5):
        t.track_request(request_id=str(i), method="GET", path="/health", status=200, duration_s=0.0)
    assert t.dropped == 3
    t.close()
    assert t.failed == 2 and t.sent == 0


def test_app_sends_route_templates_without_query_ip_or_key(collector, micrograph):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from dferrite.api.app import Settings, create_app
    from dferrite.infer.predict import Predictor

    key = "k" * 40
    settings = Settings(
        api_keys=key,
        demo_enabled=True,
        forwarded_hops=1,
        appinsights_connection_string=collector.connection_string,
    )
    app = create_app(settings, predictor=Predictor(make_bundle(), FakeBackbone()))
    with TestClient(app) as c:
        c.post(
            "/predict?magnification=1000",
            content=encode(micrograph),
            headers={
                "Content-Type": "image/png",
                "X-API-Key": key,
                "X-Forwarded-For": "203.0.113.9",
            },
        )
        c.get("/health")
        c.get("/wp-admin/secret-path?token=abc")
    # closing the client runs the shutdown, which flushes the queue
    text = json.dumps(collector.items)
    names = [i["data"]["baseData"]["name"] for i in collector.items]
    assert names == ["POST /predict", "GET /health", "GET unmatched"]
    assert collector.items[0]["data"]["baseData"]["properties"]["predicted_class"]
    for leaked in (key, "203.0.113.9", "magnification", "secret-path", "token"):
        assert leaked not in text
