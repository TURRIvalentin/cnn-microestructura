"""Fetch a model bundle from Azure Blob Storage into memory (standard library only).

Authentication uses the managed identity endpoint that Azure Container Apps exposes to the
container (``IDENTITY_ENDPOINT`` and ``IDENTITY_HEADER``)::

    GET {IDENTITY_ENDPOINT}?resource=https://storage.azure.com/&api-version=2019-08-01
        &client_id=<user-assigned identity client id>
    X-IDENTITY-HEADER: {IDENTITY_HEADER}

and the returned bearer token is sent to the Blob service with ``x-ms-version``. Files are
read into memory with a size cap, never written to disk. Blob URLs must use HTTPS; plain
HTTP is accepted only for loopback hosts (the identity endpoint and local tests).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

STORAGE_RESOURCE = "https://storage.azure.com/"
IDENTITY_API_VERSION = "2019-08-01"
BLOB_API_VERSION = "2023-11-03"
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
DEFAULT_MAX_BYTES = 256 * 1024 * 1024

TokenProvider = Callable[[], str]


class RemoteError(RuntimeError):
    """A download or token request failed (message safe to log: no tokens, no secrets)."""


def check_url(url: str) -> None:
    """Reject URLs that are not HTTPS, except plain HTTP on loopback hosts.

    Raises:
        RemoteError: The URL is not allowed.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname in LOOPBACK:
        return
    raise RemoteError("model URL must use HTTPS (plain HTTP only on loopback)")


def _read_capped(response: object, max_bytes: int) -> bytes:
    chunks, total = [], 0
    while True:
        chunk = response.read(1 << 20)  # type: ignore[attr-defined]
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            raise RemoteError(f"download larger than {max_bytes} bytes")
        chunks.append(chunk)


@dataclass(frozen=True)
class ManagedIdentity:
    """Token provider for a user-assigned managed identity in Azure Container Apps."""

    endpoint: str
    header: str
    client_id: str
    resource: str = STORAGE_RESOURCE
    timeout: float = 10.0

    @classmethod
    def from_env(cls, env: Mapping[str, str], client_id: str) -> ManagedIdentity:
        """Read ``IDENTITY_ENDPOINT`` and ``IDENTITY_HEADER``.

        Raises:
            RemoteError: The variables are missing (not running with a managed identity).
        """
        endpoint, header = env.get("IDENTITY_ENDPOINT"), env.get("IDENTITY_HEADER")
        if not endpoint or not header:
            raise RemoteError("IDENTITY_ENDPOINT/IDENTITY_HEADER not set")
        if not client_id:
            raise RemoteError("client id of the user-assigned identity not set")
        return cls(endpoint=endpoint, header=header, client_id=client_id)

    def __call__(self) -> str:
        """Request a token for the storage resource."""
        check_url(self.endpoint)
        query = urllib.parse.urlencode(
            {
                "resource": self.resource,
                "api-version": IDENTITY_API_VERSION,
                "client_id": self.client_id,
            }
        )
        request = urllib.request.Request(
            f"{self.endpoint}?{query}", headers={"X-IDENTITY-HEADER": self.header}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(_read_capped(response, 1 << 20))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise RemoteError(f"token request failed: {type(exc).__name__}") from None
        token = body.get("access_token") if isinstance(body, dict) else None
        if not token:
            raise RemoteError("token response without access_token")
        return str(token)


def download_blob(
    url: str, token: str, *, max_bytes: int = DEFAULT_MAX_BYTES, timeout: float = 30.0
) -> bytes:
    """Download one blob into memory with a bearer token.

    Raises:
        RemoteError: Disallowed URL, HTTP error, timeout or size cap exceeded.
    """
    check_url(url)
    request = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}", "x-ms-version": BLOB_API_VERSION}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _read_capped(response, max_bytes)
    except urllib.error.HTTPError as exc:
        raise RemoteError(f"blob download failed: HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RemoteError(f"blob download failed: {type(exc).__name__}") from None


def fetch_files(
    base_url: str,
    names: Iterable[str],
    token_provider: TokenProvider,
    *,
    attempts: int = 3,
    backoff: float = 1.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, bytes]:
    """Download ``base_url/<name>`` for every name, retrying the whole set on failure.

    Args:
        base_url: Container URL plus prefix, e.g. ``https://acct.blob.core.windows.net/models/v1``.
        names: File names under the prefix.
        token_provider: Returns a bearer token (called once per attempt).
        attempts: Total attempts.
        backoff: First delay between attempts in seconds (doubled each time).
        max_bytes: Size cap per file.
        sleep: Injected for tests.

    Returns:
        The file contents by name.

    Raises:
        RemoteError: Every attempt failed (the last error is reported).
    """
    names = list(names)
    base = base_url.rstrip("/")
    check_url(base)
    last: RemoteError | None = None
    for attempt in range(attempts):
        try:
            token = token_provider()
            return {
                n: download_blob(f"{base}/{urllib.parse.quote(n)}", token, max_bytes=max_bytes)
                for n in names
            }
        except RemoteError as exc:
            last = exc
            if attempt + 1 < attempts:
                sleep(backoff * 2**attempt)
    raise RemoteError(f"giving up after {attempts} attempts: {last}")
