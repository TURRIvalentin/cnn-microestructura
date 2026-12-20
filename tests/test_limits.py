"""Tests for rate limiting, API keys and the client address."""

import pytest

pytest.importorskip("starlette")

from starlette.requests import Request  # noqa: E402

from dferrite.api.limits import ApiKeys, Rate, RateLimiter, client_ip, retry_after  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_bucket_allows_burst_then_waits_and_refills():
    clock = Clock()
    limiter = RateLimiter([Rate(3, 60.0)], clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = limiter.acquire("a")
    assert wait == pytest.approx(20.0)  # one token every 20 s
    clock.now += 20.0
    assert limiter.acquire("a") == 0.0
    assert limiter.acquire("b") == 0.0  # keys are independent


def test_rejected_requests_consume_nothing():
    clock = Clock()
    limiter = RateLimiter([Rate(1, 10.0)], clock=clock)
    assert limiter.acquire("a") == 0.0
    for _ in range(5):
        assert limiter.acquire("a") > 0
    clock.now += 10.0
    assert limiter.acquire("a") == 0.0


def test_all_rates_must_admit():
    clock = Clock()
    limiter = RateLimiter([Rate(5, 60.0), Rate(6, 86_400.0)], clock=clock)
    admitted = 0
    for _ in range(20):
        if limiter.acquire("ip") == 0.0:
            admitted += 1
        clock.now += 60.0
    assert admitted == 6  # the daily rate binds
    assert limiter.acquire("ip") > 3600


def test_key_table_is_bounded():
    limiter = RateLimiter([Rate(1, 60.0)], max_keys=3, clock=Clock())
    for i in range(10):
        limiter.acquire(f"ip{i}")
    assert len(limiter) == 3


def test_invalid_rates():
    with pytest.raises(ValueError):
        Rate(0, 60.0)
    with pytest.raises(ValueError):
        RateLimiter([])


def test_retry_after_rounds_up():
    assert retry_after(0.2) == "1" and retry_after(19.01) == "20"


def test_api_keys():
    a, b = "a" * 32, "b" * 40
    keys = ApiKeys.parse(f" {a} , {b} ")
    assert keys and keys.identify(a) and keys.identify(b)
    assert keys.identify(a) != keys.identify(b)
    assert keys.identify("a" * 31) is None and keys.identify(None) is None
    assert a not in keys.identify(a)  # the id is not the key
    assert not ApiKeys.parse("") and not ApiKeys.parse(None)
    with pytest.raises(ValueError, match="at least"):
        ApiKeys.parse("short")


def make_request(xff=None, peer="10.0.0.1"):
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


def test_client_ip():
    assert client_ip(make_request("1.1.1.1"), 0) == "10.0.0.1"
    assert client_ip(make_request("6.6.6.6, 203.0.113.7"), 1) == "203.0.113.7"  # spoofed left
    assert client_ip(make_request("203.0.113.7, 10.1.1.1"), 2) == "203.0.113.7"
    assert client_ip(make_request(None), 1) == "10.0.0.1"
