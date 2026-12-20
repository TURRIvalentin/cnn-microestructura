"""Minimal request telemetry to Application Insights (standard library only).

Enabled only when ``APPLICATIONINSIGHTS_CONNECTION_STRING`` is set. Each HTTP request
becomes one ``RequestData`` item with: method and path (never the query string), status,
duration, success and, for predictions, the predicted class. No body, no client address
(``ai.location.ip`` is forced to ``0.0.0.0``), no headers, no keys.

Items are queued in memory (bounded: when full, new items are dropped, never blocking the
request) and posted in batches by a daemon thread to ``<IngestionEndpoint>/v2.1/track``.
Failures are counted and dropped: telemetry must never affect serving.

Why not the Azure Monitor OpenTelemetry distro: it brings ``azure-core``, ``azure-identity``
and several OpenTelemetry packages into an image whose dependencies are hash-pinned and
audited; this service needs one kind of item. See docs/adr/0001.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from dferrite.infer.remote import check_url

logger = logging.getLogger("dferrite.api.telemetry")

ROLE = "dferrite-api"


@dataclass(frozen=True)
class ConnectionString:
    """The parts of an Application Insights connection string this exporter uses."""

    instrumentation_key: str
    ingestion_endpoint: str

    @classmethod
    def parse(cls, value: str) -> ConnectionString:
        """Parse ``Key=Value;...`` pairs.

        Raises:
            ValueError: ``InstrumentationKey`` or ``IngestionEndpoint`` is missing.
        """
        parts = dict(
            p.split("=", 1) for p in value.split(";") if "=" in p
        )  # values (URLs) may contain '=' only after the first
        key = parts.get("InstrumentationKey", "").strip()
        endpoint = parts.get("IngestionEndpoint", "").strip().rstrip("/")
        if not key or not endpoint:
            raise ValueError("connection string needs InstrumentationKey and IngestionEndpoint")
        check_url(endpoint)
        return cls(instrumentation_key=key, ingestion_endpoint=endpoint)

    @property
    def track_url(self) -> str:
        """Ingestion URL."""
        return f"{self.ingestion_endpoint}/v2.1/track"


def format_duration(seconds: float) -> str:
    """Application Insights duration: ``[d.]hh:mm:ss.ffffff``."""
    micros = max(int(round(seconds * 1e6)), 0)
    days, rem = divmod(micros, 86_400 * 10**6)
    hours, rem = divmod(rem, 3600 * 10**6)
    minutes, rem = divmod(rem, 60 * 10**6)
    secs, micro = divmod(rem, 10**6)
    prefix = f"{days}." if days else ""
    return f"{prefix}{hours:02d}:{minutes:02d}:{secs:02d}.{micro:06d}"


def request_item(
    ikey: str,
    *,
    request_id: str,
    method: str,
    path: str,
    status: int,
    duration_s: float,
    predicted_class: str | None = None,
    when: datetime | None = None,
) -> dict[str, object]:
    """One ``RequestData`` envelope (only the fields listed in the module docstring)."""
    name = f"{method} {path}"
    properties = {"predicted_class": predicted_class} if predicted_class else {}
    return {
        "name": "Microsoft.ApplicationInsights.Request",
        "time": (when or datetime.now(UTC))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "iKey": ikey,
        "tags": {
            "ai.cloud.role": ROLE,
            "ai.operation.id": request_id,
            "ai.operation.name": name,
            "ai.location.ip": "0.0.0.0",
        },
        "data": {
            "baseType": "RequestData",
            "baseData": {
                "ver": 2,
                "id": request_id or uuid.uuid4().hex,
                "name": name,
                "duration": format_duration(duration_s),
                "responseCode": str(status),
                "success": status < 500,
                "url": path,
                "properties": properties,
            },
        },
    }


class Telemetry:
    """Bounded queue + background sender."""

    def __init__(
        self,
        connection: ConnectionString,
        *,
        max_queue: int = 1000,
        batch_size: int = 100,
        interval_s: float = 5.0,
        timeout_s: float = 5.0,
    ) -> None:
        """Start the sender thread."""
        self.connection = connection
        self.queue: queue.Queue[dict[str, object]] = queue.Queue(maxsize=max_queue)
        self.batch_size = batch_size
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self.dropped = 0
        self.failed = 0
        self.sent = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="telemetry", daemon=True)
        self._thread.start()

    @classmethod
    def from_connection_string(cls, value: str | None, **kwargs: float) -> Telemetry | None:
        """A sender, or ``None`` when the connection string is unset or invalid."""
        if not value:
            return None
        try:
            return cls(ConnectionString.parse(value), **kwargs)  # type: ignore[arg-type]
        except Exception as exc:  # telemetry is optional: never block start-up
            logger.error("telemetry disabled: %s", type(exc).__name__)
            return None

    def track_request(self, **fields: object) -> None:
        """Queue one request item (dropped if the queue is full)."""
        item = request_item(self.connection.instrumentation_key, **fields)  # type: ignore[arg-type]
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def flush(self) -> None:
        """Send everything queued now (used at shutdown and in tests)."""
        while not self.queue.empty():
            self._send(self._drain())

    def close(self) -> None:
        """Stop the thread after a final flush."""
        self._stop.set()
        self._thread.join(timeout=self.timeout_s + 1)
        self.flush()

    def _drain(self) -> list[dict[str, object]]:
        batch = []
        while len(batch) < self.batch_size:
            try:
                batch.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send(self, batch: list[dict[str, object]]) -> None:
        if not batch:
            return
        request = urllib.request.Request(
            self.connection.track_url,
            data=json.dumps(batch).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                response.read()
            self.sent += len(batch)
        except (urllib.error.URLError, TimeoutError, OSError):
            self.failed += len(batch)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            started = time.monotonic()
            while not self.queue.empty() and time.monotonic() - started < self.interval_s:
                self._send(self._drain())
