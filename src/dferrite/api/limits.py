"""Abuse protection: rate limits, API keys and the client address.

Everything here is in memory and per process (one uvicorn worker per replica), so limits
apply per replica. All functions are called from the event loop only, so no locking is
needed.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from starlette.requests import Request

Clock = Callable[[], float]
MIN_KEY_LENGTH = 32


@dataclass(frozen=True)
class Rate:
    """``limit`` requests per ``period`` seconds (token bucket of capacity ``limit``)."""

    limit: int
    period: float

    def __post_init__(self) -> None:
        """Validate."""
        if self.limit < 1 or self.period <= 0:
            raise ValueError("rate limit and period must be positive")


class RateLimiter:
    """Token buckets per key for one or more rates, with a bounded key table.

    A request is admitted only if every rate has a token; tokens are then taken from all of
    them, so a rejected request consumes nothing.
    """

    def __init__(
        self, rates: Sequence[Rate], *, max_keys: int = 10_000, clock: Clock = time.monotonic
    ) -> None:
        """Create the limiter; the least-recently-used key is evicted beyond ``max_keys``."""
        if not rates:
            raise ValueError("at least one rate is required")
        self.rates = tuple(rates)
        self.max_keys = max_keys
        self.clock = clock
        self._buckets: OrderedDict[str, tuple[list[float], float]] = OrderedDict()

    def __len__(self) -> int:
        """Number of tracked keys."""
        return len(self._buckets)

    def acquire(self, key: str) -> float:
        """Try to admit one request for ``key``.

        Returns:
            0.0 if admitted, otherwise the seconds to wait before retrying.
        """
        now = self.clock()
        tokens, last = self._buckets.pop(key, ([float(r.limit) for r in self.rates], now))
        elapsed = max(now - last, 0.0)
        tokens = [
            min(float(r.limit), t + elapsed * r.limit / r.period)
            for t, r in zip(tokens, self.rates, strict=True)
        ]
        wait = max(
            (
                (1.0 - t) * r.period / r.limit
                for t, r in zip(tokens, self.rates, strict=True)
                if t < 1.0
            ),
            default=0.0,
        )
        if wait == 0.0:
            tokens = [t - 1.0 for t in tokens]
        self._buckets[key] = (tokens, now)
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return wait


def retry_after(seconds: float) -> str:
    """``Retry-After`` header value (whole seconds, at least 1)."""
    return str(max(1, math.ceil(seconds)))


class ApiKeys:
    """API keys compared in constant time on their SHA-256 digests."""

    def __init__(self, keys: Iterable[str]) -> None:
        """Store digests only.

        Raises:
            ValueError: A key is shorter than ``MIN_KEY_LENGTH`` characters.
        """
        cleaned = [k.strip() for k in keys if k.strip()]
        if any(len(k) < MIN_KEY_LENGTH for k in cleaned):
            raise ValueError(f"API keys must have at least {MIN_KEY_LENGTH} characters")
        self._digests = [hashlib.sha256(k.encode()).digest() for k in cleaned]

    @classmethod
    def parse(cls, value: str | None) -> ApiKeys:
        """Comma-separated keys (empty or ``None``: no keys, every request is rejected)."""
        return cls((value or "").split(","))

    def __bool__(self) -> bool:
        """Whether any key is configured."""
        return bool(self._digests)

    def identify(self, candidate: str | None) -> str | None:
        """Return a short non-secret id of the matching key, or ``None``.

        Every configured key is compared, so the time does not depend on which one matches.
        """
        if not candidate:
            return None
        digest = hashlib.sha256(candidate.encode()).digest()
        match = None
        for d in self._digests:
            if hmac.compare_digest(d, digest):
                match = d.hex()[:12]
        return match


def client_ip(request: Request, forwarded_hops: int) -> str:
    """Client address, trusting ``forwarded_hops`` proxies that append to X-Forwarded-For.

    With ``forwarded_hops=0`` the socket peer is used. Otherwise the entry added by the
    outermost trusted proxy is taken, counting from the right: entries further left are
    controlled by the client and are ignored.
    """
    peer = request.client.host if request.client else "unknown"
    if forwarded_hops <= 0:
        return peer
    header = request.headers.get("x-forwarded-for", "")
    entries = [e.strip() for e in header.split(",") if e.strip()]
    if len(entries) < forwarded_hops:
        return entries[0] if entries else peer
    return entries[-forwarded_hops]
