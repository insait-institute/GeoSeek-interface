"""Tests for the politeness primitives. No real network."""
from __future__ import annotations

import threading
import time

import pytest

from eodata_fetchers.io import net
from eodata_fetchers.io.net import (
    CircuitBreaker,
    HostPolicy,
    NetClient,
    SingleFlight,
    TokenBucket,
)


# --------------------------------------------------------------------------- #
# Fake clock
# --------------------------------------------------------------------------- #
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(net, "_now", c)
    # also patch time.sleep to advance the fake clock instead of really sleeping
    monkeypatch.setattr(net.time, "sleep", lambda s: c.advance(s))
    return c


# --------------------------------------------------------------------------- #
# TokenBucket
# --------------------------------------------------------------------------- #
def test_token_bucket_initial_burst(clock):
    tb = TokenBucket.per_minute(60)  # 1/s, burst 60
    # capacity == burst == 60, so 60 immediate acquires succeed without waiting
    for _ in range(60):
        assert tb.acquire(1.0, timeout=0)


def test_token_bucket_refills_over_time(clock):
    tb = TokenBucket(rate_per_sec=2.0, burst=2.0)
    assert tb.acquire(2.0, timeout=0)      # drain
    assert not tb.acquire(1.0, timeout=0)  # empty now
    clock.advance(1.0)                     # +2 tokens
    assert tb.acquire(2.0, timeout=0)


def test_token_bucket_blocks_then_succeeds(clock):
    tb = TokenBucket(rate_per_sec=1.0, burst=1.0)
    assert tb.acquire(1.0, timeout=0)
    # empty; acquire with timeout should advance fake clock via patched sleep
    assert tb.acquire(1.0, timeout=10.0)
    assert clock.t >= 1001.0


# --------------------------------------------------------------------------- #
# CircuitBreaker
# --------------------------------------------------------------------------- #
def test_breaker_opens_after_threshold(clock):
    cb = CircuitBreaker(threshold=3, cool_s=60)
    assert not cb.is_open()
    cb.record_failure(); cb.record_failure()
    assert not cb.is_open()      # 2 < 3
    cb.record_failure()
    assert cb.is_open()          # 3 == threshold


def test_breaker_recloses_after_cooldown(clock):
    cb = CircuitBreaker(threshold=1, cool_s=30)
    cb.record_failure()
    assert cb.is_open()
    clock.advance(31)
    assert not cb.is_open()      # cooled off


def test_breaker_success_resets(clock):
    cb = CircuitBreaker(threshold=2, cool_s=30)
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    assert not cb.is_open()      # count was reset by success


# --------------------------------------------------------------------------- #
# SingleFlight
# --------------------------------------------------------------------------- #
def test_single_flight_collapses_calls():
    sf = SingleFlight()
    calls = {"n": 0}
    started = threading.Event()
    release = threading.Event()

    def slow():
        calls["n"] += 1
        started.set()
        release.wait(2.0)
        return "result"

    results = []

    def worker():
        results.append(sf.do("k", slow))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    started.wait(2.0)
    time.sleep(0.05)     # let the others queue up on the same key
    release.set()
    for t in threads:
        t.join(2.0)

    assert calls["n"] == 1                     # only the leader executed
    assert results == ["result"] * 5           # all got the shared result


def test_single_flight_propagates_error():
    sf = SingleFlight()

    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError):
        sf.do("k", boom)
    # key is cleared afterwards -> a fresh call runs again
    with pytest.raises(ValueError):
        sf.do("k", boom)


# --------------------------------------------------------------------------- #
# NetClient with a fake session
# --------------------------------------------------------------------------- #
class FakeResp:
    def __init__(self, status, content=b"", headers=None, json_data=None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}
        self._json = json_data

    def json(self):
        return self._json

    def raise_for_status(self):
        raise AssertionError(f"unexpected status {self.status_code}")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = 0

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_netclient_retries_on_429_then_succeeds(clock):
    sess = FakeSession([
        FakeResp(429, headers={"Retry-After": "2"}),
        FakeResp(200, content=b"ok"),
    ])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_concurrency=4, max_retries=3),
        session=sess,
    )
    out = client.get_bytes("http://x/a", host_key="h")
    assert out == b"ok"
    assert sess.calls == 2
    assert clock.t >= 1002.0   # honored Retry-After=2 via patched sleep


def test_netclient_auth_error_is_raised(clock):
    sess = FakeSession([FakeResp(403)])
    client = NetClient(session=sess)
    from eodata_fetchers.core.errors import AuthError

    with pytest.raises(AuthError):
        client.get_bytes("http://x/a", host_key="h")


def test_netclient_gives_up_after_max_retries_on_500(clock):
    sess = FakeSession([FakeResp(500) for _ in range(10)])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_retries=2), session=sess
    )
    from eodata_fetchers.core.errors import TransientNetwork

    with pytest.raises(TransientNetwork):
        client.get_bytes("http://x/a", host_key="h")
    assert sess.calls == 3     # initial + 2 retries


def test_netclient_503_treated_as_rate_limited(clock):
    sess = FakeSession([FakeResp(503) for _ in range(10)])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_retries=2), session=sess
    )
    from eodata_fetchers.core.errors import RateLimited

    with pytest.raises(RateLimited):
        client.get_bytes("http://x/a", host_key="h")


# --------------------------------------------------------------------------- #
# Every failure must land inside the error taxonomy: a raw requests.HTTPError
# escapes the pipeline's fail-over and kills the whole request.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("status", [404, 410])
def test_netclient_404_is_no_coverage(clock, status):
    from eodata_fetchers.core.errors import NoCoverage

    sess = FakeSession([FakeResp(status)])
    client = NetClient(session=sess)
    with pytest.raises(NoCoverage):
        client.get_bytes("http://x/tile.png", host_key="h")
    assert sess.calls == 1                     # not retryable


@pytest.mark.parametrize("status", [400, 405, 415, 422])
def test_netclient_other_4xx_is_misconfigured(clock, status):
    from eodata_fetchers.core.errors import Misconfigured

    client = NetClient(session=FakeSession([FakeResp(status)]))
    with pytest.raises(Misconfigured):
        client.get_bytes("http://x/a", host_key="h")


def test_netclient_host_nocoverage_statuses(clock):
    """A host can declare extra "not here" statuses (e.g. 400 outside a
    layer's grid); the default still treats 400 as Misconfigured."""
    from eodata_fetchers.core.errors import Misconfigured, NoCoverage

    sess = FakeSession([FakeResp(400) for _ in range(5)])
    client = NetClient(
        policies={"gwc": HostPolicy(rpm=6000, breaker_threshold=2,
                                    nocoverage_statuses=(400,))},
        session=sess,
    )
    for i in range(3):
        with pytest.raises(NoCoverage):
            client.get_bytes(f"http://x/{i}", host_key="gwc")
    assert sess.calls == 3                     # not retried, breaker untouched
    with pytest.raises(Misconfigured):
        client.get_bytes("http://x/other", host_key="other")


def test_netclient_no_failure_escapes_as_requests_error(clock):
    """Whatever the status, the exception is ours."""
    from eodata_fetchers.core.errors import EODataError

    for status in (400, 401, 403, 404, 409, 410, 418, 429, 500, 503):
        client = NetClient(
            default_policy=HostPolicy(rpm=6000, max_retries=0),
            session=FakeSession([FakeResp(status) for _ in range(4)]),
        )
        with pytest.raises(EODataError):
            client.get_bytes("http://x/a", host_key="h")


def test_netclient_408_is_retried_then_transient(clock):
    from eodata_fetchers.core.errors import TransientNetwork

    sess = FakeSession([FakeResp(408) for _ in range(10)])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_retries=2), session=sess
    )
    with pytest.raises(TransientNetwork):
        client.get_bytes("http://x/a", host_key="h")
    assert sess.calls == 3     # initial + 2 retries


def test_netclient_404_does_not_trip_the_breaker(clock):
    """A 404 is a well-formed answer; it says nothing about host health."""
    from eodata_fetchers.core.errors import NoCoverage

    sess = FakeSession([FakeResp(404) for _ in range(5)] + [FakeResp(200, b"ok")])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, breaker_threshold=3), session=sess
    )
    for i in range(5):
        with pytest.raises(NoCoverage):
            client.get_bytes(f"http://x/{i}", host_key="h")
    assert client.get_bytes("http://x/ok", host_key="h") == b"ok"


def test_netclient_accepts_2xx_other_than_200(clock):
    client = NetClient(session=FakeSession([FakeResp(206, content=b"partial")]))
    assert client.get_bytes("http://x/a", host_key="h") == b"partial"


# --------------------------------------------------------------------------- #
# Hardening
# --------------------------------------------------------------------------- #
def test_long_retry_after_fails_over_instead_of_parking_a_worker(clock):
    """Wait if within budget, else next source + open the breaker."""
    from eodata_fetchers.core.errors import RateLimited

    sess = FakeSession([FakeResp(429, headers={"Retry-After": "3600"})])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_retries=4, retry_after_max_s=120),
        session=sess,
    )
    t0 = clock.t
    with pytest.raises(RateLimited) as ei:
        client.get_bytes("http://x/a", host_key="h")
    assert ei.value.retry_after == 3600
    assert sess.calls == 1                 # gave up immediately
    assert clock.t - t0 < 1.0              # and did not sleep through it


def test_retry_after_within_budget_is_still_honoured(clock):
    sess = FakeSession([
        FakeResp(429, headers={"Retry-After": "5"}),
        FakeResp(200, content=b"ok"),
    ])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_retries=3, retry_after_max_s=120),
        session=sess,
    )
    t0 = clock.t
    assert client.get_bytes("http://x/a", host_key="h") == b"ok"
    assert clock.t - t0 >= 5.0


def test_long_retry_after_opens_the_breaker(clock):
    from eodata_fetchers.core.errors import RateLimited

    sess = FakeSession([FakeResp(429, headers={"Retry-After": "3600"})
                        for _ in range(10)])
    client = NetClient(
        default_policy=HostPolicy(rpm=6000, breaker_threshold=1,
                                  retry_after_max_s=10),
        session=sess,
    )
    with pytest.raises(RateLimited):
        client.get_bytes("http://x/a", host_key="h")
    before = sess.calls
    with pytest.raises(RateLimited, match="circuit open"):
        client.get_bytes("http://x/b", host_key="h")
    assert sess.calls == before            # failed fast, no request issued


def test_semaphore_is_released_on_an_unexpected_error(clock):
    """A stranded permit would silently shrink the host's concurrency forever."""
    class Exploding(FakeSession):
        def get(self, *a, **kw):
            raise KeyError("not a RequestException")

    client = NetClient(
        default_policy=HostPolicy(rpm=6000, max_concurrency=1), session=Exploding([])
    )
    for _ in range(3):
        with pytest.raises(KeyError):
            client.get_bytes("http://x/a", host_key="h")
    st = client._state("h")
    assert st.sem.acquire(blocking=False), "permit was not returned"
    st.sem.release()


def test_get_json_goes_through_single_flight(clock):
    """Wiring check: SingleFlight's own collapsing is covered separately.

    Deterministic on purpose — a thread-race version of this can pass by luck.
    """
    keys = []
    real_do = None

    class S(FakeSession):
        def get(self, url, headers=None, params=None, timeout=None):
            return FakeResp(200, json_data={"ok": True})

    client = NetClient(default_policy=HostPolicy(rpm=6000), session=S([]))
    real_do = client._flight.do
    client._flight.do = lambda key, fn: (keys.append(key), real_do(key, fn))[1]

    assert client.get_json("http://x/s", host_key="h", params={"a": 1}) == {"ok": True}
    assert len(keys) == 1
    assert keys[0] != "http://x/s", "the key must cover the query string too"


def test_get_json_distinguishes_different_params(clock):
    seen = []

    class S(FakeSession):
        def get(self, url, headers=None, params=None, timeout=None):
            seen.append(params)
            return FakeResp(200, json_data={})

    client = NetClient(default_policy=HostPolicy(rpm=6000), session=S([]))
    client.get_json("http://x/s", host_key="h", params={"bbox": "a"})
    client.get_json("http://x/s", host_key="h", params={"bbox": "b"})
    assert len(seen) == 2


# --------------------------------------------------------------------------- #
# gate(): politeness for HTTP this client doesn't perform (pystac-client)
# --------------------------------------------------------------------------- #
def test_gate_charges_the_host_bucket(clock):
    client = NetClient(default_policy=HostPolicy(rpm=60, burst=2))
    st = client._state("pc")
    before = st.buckets[0]._tokens
    with client.gate("pc"):
        pass
    assert st.buckets[0]._tokens < before


def test_gate_respects_an_open_breaker(clock):
    from eodata_fetchers.core.errors import RateLimited

    client = NetClient(default_policy=HostPolicy(rpm=6000, breaker_threshold=1))
    st = client._state("pc")
    st.breaker.record_failure()
    with pytest.raises(RateLimited, match="circuit open"):
        with client.gate("pc"):
            pass


def test_gate_records_failure_and_releases(clock):
    client = NetClient(default_policy=HostPolicy(rpm=6000, max_concurrency=1,
                                                 breaker_threshold=5))
    with pytest.raises(ValueError):
        with client.gate("pc"):
            raise ValueError("search blew up")
    st = client._state("pc")
    assert st.breaker._failures == 1
    assert st.sem.acquire(blocking=False)
    st.sem.release()


# --------------------------------------------------------------------------- #
# host policies declared by the source modules
# --------------------------------------------------------------------------- #
def test_every_source_module_is_listed_for_its_host_policies():
    import pathlib

    from eodata_fetchers import sources

    files = {p.stem for p in pathlib.Path(sources.__file__).parent.glob("*.py") if p.stem != "__init__"}
    assert files == set(sources.SOURCE_MODULES)
    pols = sources.host_policies()
    assert "pc:cog" in pols


def test_a_host_policy_declared_twice_is_an_error(monkeypatch):
    from eodata_fetchers import sources
    from eodata_fetchers.sources import gibs

    monkeypatch.setattr(gibs, "HOST_POLICIES", {"pc": HostPolicy()})
    with pytest.raises(ValueError, match="'pc' declared twice"):
        sources.host_policies()



def test_foreground_does_not_join_a_background_flight():
    sf = SingleFlight()
    started, release = threading.Event(), threading.Event()

    def slow_bg():
        started.set()
        release.wait(2.0)
        return "bg"

    out = []
    t = threading.Thread(target=lambda: _in_bg(lambda: out.append(sf.do("k", slow_bg))))
    t.start()
    started.wait(2.0)
    try:
        assert sf.do("k", lambda: "fg") == "fg"         # runs its own, without waiting on the background one
    finally:
        release.set()
        t.join(2.0)
    assert out == ["bg"]


def test_background_joins_a_foreground_flight():
    sf = SingleFlight()
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow_fg():
        calls.append("fg")
        started.set()
        release.wait(2.0)
        return "fg"

    out = []
    t = threading.Thread(target=lambda: out.append(sf.do("k", slow_fg)))
    t.start()
    started.wait(2.0)
    joiner = threading.Thread(target=lambda: _in_bg(lambda: out.append(sf.do("k", lambda: calls.append("bg")))))
    joiner.start()
    time.sleep(0.05)
    release.set()
    t.join(2.0)
    joiner.join(2.0)
    assert calls == ["fg"] and out == ["fg", "fg"]


def _in_bg(fn):
    with net.background():
        fn()
