"""Prefetch budget cap and background-priority network lane. No real network."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.errors import RateLimited
from eodata_fetchers.core.prefetch import PrefetchConfig, _Budget
from eodata_fetchers.io import net
from eodata_fetchers.io.net import (
    HostPolicy,
    NetClient,
    TrafficTag,
    background,
    bind_context,
    is_background,
)
from eodata_fetchers.transforms.base import RasterStack

from .test_net import FakeClock, FakeResp
from .test_prefetch import REQ, _spec


class OkSession:
    def __init__(self, gate=None):
        self.headers = {}
        self.calls = 0
        self.gate = gate             # optional (started, release) events
        self._lock = threading.Lock()

    def get(self, url, headers=None, params=None, timeout=None):
        with self._lock:
            self.calls += 1
        if self.gate is not None and url.endswith("/slow"):
            started, release = self.gate
            started.set()
            assert release.wait(5)
        return FakeResp(200, content=b"ok")


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(net, "_now", c)
    monkeypatch.setattr(net.time, "sleep", lambda s: c.advance(s))
    return c


# --------------------------------------------------------------------------- #
# NetClient background lane
# --------------------------------------------------------------------------- #
def test_background_is_throttled_to_its_share_and_foreground_is_not(clock):
    client = NetClient(default_policy=HostPolicy(rpm=60, burst=4), session=OkSession(),
                       bg_share=0.25)
    for _ in range(3):
        client.get_bytes(f"http://x/fg{_}", host_key="h")
    assert clock.t == pytest.approx(1000.0)            # within the main burst

    client2 = NetClient(default_policy=HostPolicy(rpm=60, burst=4), session=OkSession(),
                        bg_share=0.25)
    with background():
        for i in range(3):
            client2.get_bytes(f"http://x/bg{i}", host_key="h")
    # bg bucket: burst 1, 15 rpm -> one free, then 4 s per request
    assert clock.t - 1000.0 == pytest.approx(8.0, abs=0.01)


def test_foreground_keeps_a_connection_while_background_saturates():
    started, release = threading.Event(), threading.Event()
    sess = OkSession(gate=(started, release))
    client = NetClient(default_policy=HostPolicy(rpm=60000, burst=1000, max_concurrency=2),
                       session=sess, bg_share=1.0, bg_reserve=1)
    with background():
        blocked = threading.Thread(target=bind_context(
            lambda: client.get_bytes("http://x/slow", host_key="h")))
    blocked.start()
    assert started.wait(5)
    # A second background request must wait for the single bg slot...
    second_done = threading.Event()

    def second():
        with background():
            client.get_bytes("http://x/bg2", host_key="h")
        second_done.set()

    t2 = threading.Thread(target=second)
    t2.start()
    assert not second_done.wait(0.2)
    # ...while a foreground request goes straight through.
    assert client.get_bytes("http://x/fg", host_key="h") == b"ok"
    release.set()
    blocked.join(5)
    t2.join(5)
    assert second_done.is_set()


def test_gate_counts_and_throttles_background(clock):
    client = NetClient(default_policy=HostPolicy(rpm=60, burst=4), bg_share=0.25)
    seen = []
    with background(TrafficTag(lambda: seen.append(1))):
        for _ in range(2):
            with client.gate("h"):
                pass
    assert seen == [1, 1]
    assert clock.t - 1000.0 == pytest.approx(4.0, abs=0.01)


def test_tag_counts_every_http_attempt(clock):
    from .test_net import FakeSession

    sess = FakeSession([FakeResp(500), FakeResp(200, content=b"ok")])
    client = NetClient(default_policy=HostPolicy(rpm=6000, max_retries=3), session=sess)
    seen = []
    with background(TrafficTag(lambda: seen.append(1))):
        client.get_bytes("http://x/a", host_key="h")
    assert len(seen) == 2                    # the retry is a request too


def test_bind_context_carries_the_marker_into_pool_threads():
    with background():
        with ThreadPoolExecutor(2) as ex:
            bound = list(ex.map(bind_context(lambda _: is_background()), range(4)))
            unbound = list(ex.map(lambda _: is_background(), range(4)))
    assert bound == [True] * 4
    assert unbound == [False] * 4
    assert not is_background()


def test_bg_share_must_be_a_fraction():
    with pytest.raises(ValueError):
        NetClient(bg_share=0)


# --------------------------------------------------------------------------- #
# Prefetcher budget
# --------------------------------------------------------------------------- #
class BytesReader:
    """Reports ``nbytes`` fetched per read, and whether it ran in background."""

    def __init__(self, nbytes=100):
        self.nbytes = nbytes
        self.reads = []
        self.bg = []

    def read(self, asset, bands, grid, prov, *, exact_grid=False):
        self.reads.append(asset.id)
        self.bg.append(is_background())
        prov.cache["bytes_fetched"] = prov.cache.get("bytes_fetched", 0) + self.nbytes
        arr = np.zeros((grid.height, grid.width), np.float32)
        return RasterStack(bands={b: arr.copy() for b in bands}, crs=grid.crs,
                           transform=grid.transform)


def _ctx(tmp_path, reader, **cfg):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig(**cfg))
    spec = _spec(reader)
    spec.sources[0].discovery.n = 6
    ctx._specs["m"] = spec
    return ctx


def test_budget_stops_fan_out_and_later_fan_outs(tmp_path):
    reader = BytesReader(nbytes=100)
    ctx = _ctx(tmp_path, reader, max_scenes=6, max_bytes=150, max_requests=None)
    spec = ctx._specs["m"]
    h = ctx.prefetcher.fan_out(spec, REQ, None, "none-served")
    h.wait(timeout=5)
    assert len(reader.reads) == 2              # 100, 200 >= 150 -> stop (soft cap)
    assert ctx.prefetcher.stats()["bytes"] == 200
    assert ctx.prefetcher.stats()["exhausted"]
    assert ctx.prefetcher.fan_out(spec, REQ, None, None) is None


def test_fan_out_runs_at_background_priority(tmp_path):
    reader = BytesReader()
    ctx = _ctx(tmp_path, reader, max_scenes=3)
    ctx.fetch("m", REQ)
    h = ctx.prefetcher.fan_out(ctx._specs["m"], REQ, None, "x")
    h.wait(timeout=5)
    assert reader.bg[0] is False               # the foreground fetch
    assert all(reader.bg[1:]) and len(reader.bg) > 1


def test_explicit_prefetch_is_not_capped_but_runs_in_background(tmp_path):
    reader = BytesReader(nbytes=10**9)
    ctx = _ctx(tmp_path, reader, max_bytes=1)
    ctx.prefetcher.budget.charge_bytes(10)     # exhausted
    h = ctx.prefetch("m", [REQ, REQ], background=True)
    h.wait(timeout=5)
    assert len(reader.reads) == 2
    assert all(reader.bg)


def test_budget_request_limit():
    b = _Budget(max_bytes=None, max_requests=2)
    b.count_request()
    assert not b.exhausted
    b.count_request()
    assert b.exhausted


def test_context_applies_net_share_to_its_own_client(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c",
                         prefetch=PrefetchConfig(net_share=0.5, bg_concurrency_reserve=2))
    assert ctx.net.bg_share == 0.5 and ctx.net.bg_reserve == 2


def test_single_connection_hosts_refuse_background_work():
    # With max_concurrency=1 the background slot would be the host's only one.
    client = NetClient(policies={"a": HostPolicy(rpm=6000, max_concurrency=1)})
    with net.background():
        with pytest.raises(RateLimited):
            with client.gate("a"):
                pass
    with client.gate("a"):                         # foreground still goes through
        pass
    assert not client._state("a").breaker.is_open()
