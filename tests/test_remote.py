"""Tests for fetching the model bundle from Blob Storage, against a local fake server."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from dferrite.infer.bundle import BUNDLE_FILES, verify_files
from dferrite.infer.remote import (
    STORAGE_RESOURCE,
    ManagedIdentity,
    RemoteError,
    check_url,
    download_blob,
    fetch_files,
)

TOKEN = "fake-token"
IDENTITY_HEADER = "header-secret"
CLIENT_ID = "11111111-2222-3333-4444-555555555555"


class FakeAzure:
    """Identity endpoint at /msi/token and blobs at /models/v1/<name>."""

    def __init__(self, blobs: dict[str, bytes], fail_first: int = 0):
        self.blobs = blobs
        self.fail_first = fail_first
        self.requests: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                outer.requests.append(self.path)
                parts = urlsplit(self.path)
                if parts.path == "/msi/token":
                    q = parse_qs(parts.query)
                    ok = (
                        self.headers.get("X-IDENTITY-HEADER") == IDENTITY_HEADER
                        and q.get("resource") == [STORAGE_RESOURCE]
                        and q.get("api-version") == ["2019-08-01"]
                        and q.get("client_id") == [CLIENT_ID]
                    )
                    return self.reply(
                        200 if ok else 400, json.dumps({"access_token": TOKEN}).encode()
                    )
                if outer.fail_first > 0:
                    outer.fail_first -= 1
                    return self.reply(500, b"")
                name = parts.path.removeprefix("/models/v1/")
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    return self.reply(403, b"")
                if not self.headers.get("x-ms-version"):
                    return self.reply(400, b"")
                if name not in outer.blobs:
                    return self.reply(404, b"")
                return self.reply(200, outer.blobs[name])

            def reply(self, code, body):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def env(self):
        return {"IDENTITY_ENDPOINT": f"{self.url}/msi/token", "IDENTITY_HEADER": IDENTITY_HEADER}

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake():
    server = FakeAzure({"model.onnx": b"onnx", "head.npz": b"head", "model.json": b"{}"})
    yield server
    server.close()


def test_check_url():
    check_url("https://acct.blob.core.windows.net/models/v1")
    check_url("http://127.0.0.1:42356/msi/token")
    check_url("http://localhost/x")
    for bad in ("http://acct.blob.core.windows.net/m", "ftp://localhost/x", "file:///etc/passwd"):
        with pytest.raises(RemoteError):
            check_url(bad)


def test_managed_identity_token(fake):
    identity = ManagedIdentity.from_env(fake.env(), CLIENT_ID)
    assert identity() == TOKEN


def test_managed_identity_requires_environment():
    with pytest.raises(RemoteError):
        ManagedIdentity.from_env({}, CLIENT_ID)
    with pytest.raises(RemoteError):
        ManagedIdentity.from_env({"IDENTITY_ENDPOINT": "x", "IDENTITY_HEADER": "y"}, "")


def test_wrong_identity_header_fails(fake):
    identity = ManagedIdentity(f"{fake.url}/msi/token", "wrong", CLIENT_ID)
    with pytest.raises(RemoteError, match="token request failed"):
        identity()


def test_fetch_files(fake):
    identity = ManagedIdentity.from_env(fake.env(), CLIENT_ID)
    files = fetch_files(f"{fake.url}/models/v1/", BUNDLE_FILES, identity)
    assert files == {"model.onnx": b"onnx", "head.npz": b"head", "model.json": b"{}"}


def test_fetch_retries_then_succeeds(fake):
    fake.fail_first = 2
    delays = []
    identity = ManagedIdentity.from_env(fake.env(), CLIENT_ID)
    files = fetch_files(f"{fake.url}/models/v1", ["model.onnx"], identity, sleep=delays.append)
    assert files["model.onnx"] == b"onnx" and delays == [1.0, 2.0]


def test_fetch_gives_up(fake):
    identity = ManagedIdentity.from_env(fake.env(), CLIENT_ID)
    with pytest.raises(RemoteError, match="giving up after 3 attempts.*HTTP 404"):
        fetch_files(f"{fake.url}/models/v1", ["missing.bin"], identity, sleep=lambda s: None)


def test_errors_do_not_leak_the_token(fake):
    with pytest.raises(RemoteError) as err:
        download_blob(f"{fake.url}/models/v1/model.onnx", "wrong-token")
    assert "wrong-token" not in str(err.value) and "HTTP 403" in str(err.value)


def test_size_cap(fake):
    with pytest.raises(RemoteError, match="larger than"):
        download_blob(f"{fake.url}/models/v1/model.onnx", TOKEN, max_bytes=2)


def test_verify_files():
    files = {"a": b"1", "b": b"2"}
    verify_files(files, {"a": hashlib.sha256(b"1").hexdigest()})
    with pytest.raises(ValueError, match="a SHA-256 mismatch; c missing"):
        verify_files(files, {"a": "0" * 64, "c": "0" * 64})
