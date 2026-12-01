"""Fetch server: scheduler priority, the yielding background lane, and client <-> server calls over a local port.
No real network: the served modality is a fake."""
from __future__ import annotations

import datetime as _dt
import pickle
import threading

import pytest
from shapely.geometry import box

from eodata_fetchers.core import context as context_mod
from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.errors import AuthError, NoCoverage, NoDataAvailable, RateLimited
from eodata_fetchers.core.remote import RemoteContext
from eodata_fetchers.core.server import Scheduler, make_server
from eodata_fetchers.core.types import AssetRef, ImageRequest, StorageKind
from eodata_fetchers.io.net import HostPolicy, NetClient, TokenBucket, background, is_background

from eodata_fetchers.io import net

from .test_net import FakeClock
from .test_prefetch import REQ, RecordingReader, _spec

TOKEN = "t0ken"


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(net, "_now", c)
    monkeypatch.setattr(net.time, "sleep", lambda s: c.advance(s))
    return c


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #
def test_a_waiting_fetch_starts_before_queued_prefetches():
    s = Scheduler(workers=1, max_background=1)
    order, release = [], threading.Event()
    s.submit(lambda: release.wait(5) and order.append("busy"))
    bg = [s.submit(lambda i=i: order.append(f"bg{i}"), background_job=True) for i in range(2)]
    fg = s.submit(lambda: order.append("fg"))
    release.set()
    for f in bg + [fg]:
        f.result(5)
    assert order == ["busy", "fg", "bg0", "bg1"]
    s.shutdown()


def test_prefetches_never_take_the_workers_kept_for_fetches():
    s = Scheduler(workers=3, max_background=1)
    started, release = threading.Event(), threading.Event()
    bg = [s.submit(lambda: started.set() or release.wait(5), background_job=True) for _ in range(3)]
    assert started.wait(5)
    assert s.submit(lambda: "fetched").result(5) == "fetched"     # runs while the prefetches hold their worker
    st = s.stats()
    assert st["running_prefetch"] == 1 and st["queued_prefetch"] == 2
    release.set()
    for f in bg:
        f.result(5)
    s.shutdown()


def test_prefetch_jobs_run_at_background_priority_and_fetches_do_not():
    s = Scheduler(workers=2, max_background=1)
    assert s.submit(is_background, background_job=True).result(5) is True
    assert s.submit(is_background).result(5) is False
    s.shutdown()


# --------------------------------------------------------------------------- #
# Background lane that yields
# --------------------------------------------------------------------------- #
def test_a_low_priority_caller_yields_while_a_normal_one_waits(clock):
    b = TokenBucket(1.0, burst=2)
    b._waiting = 1                                   # a normal caller is waiting for tokens
    assert b.acquire(1, timeout=1.0, low_priority=True) is False
    assert b.acquire(1, timeout=0) is True           # the normal caller is served
    b._waiting = 0
    assert b.acquire(1, timeout=0, low_priority=True) is True


def test_with_bg_yield_background_uses_the_full_rate_when_nothing_waits(clock):
    yielding = NetClient(default_policy=HostPolicy(rpm=60, burst=4), bg_yield=True)
    with background():
        for _ in range(4):
            with yielding.gate("h"):
                pass
    assert clock.t - 1000.0 == pytest.approx(0.0, abs=0.01)          # the burst, no background share

    shared = NetClient(default_policy=HostPolicy(rpm=60, burst=4), bg_share=0.25)
    with background():
        for _ in range(4):
            with shared.gate("h"):
                pass
    assert clock.t - 1000.0 > 1.0                                     # the fixed share throttles


def test_bg_yield_needs_the_in_process_limiter(tmp_path):
    with pytest.raises(ValueError):
        NetClient(bg_yield=True, shared_limiter_dir=tmp_path)


# --------------------------------------------------------------------------- #
# Errors cross the wire whole
# --------------------------------------------------------------------------- #
def test_errors_keep_their_fields_through_pickle():
    e = pickle.loads(pickle.dumps(RateLimited("429", retry_after=7.0)))
    assert isinstance(e, RateLimited) and e.retry_after == 7.0 and str(e) == "429"
    n = pickle.loads(pickle.dumps(NoDataAvailable("all failed", {"a": NoCoverage("x")})))
    assert isinstance(n.reasons["a"], NoCoverage) and str(n).startswith("all failed [a: NoCoverage")


# --------------------------------------------------------------------------- #
# Client <-> server
# --------------------------------------------------------------------------- #
class BgRecordingReader(RecordingReader):
    def __init__(self):
        super().__init__()
        self.background = []
        self.grids = []

    def read(self, asset, bands, grid, prov, *, exact_grid=False):
        self.background.append(is_background())
        self.grids.append(grid)
        return super().read(asset, bands, grid, prov, exact_grid=exact_grid)


class NoCoverageReader(RecordingReader):
    def read(self, asset, bands, grid, prov, *, exact_grid=False):
        raise NoCoverage(f"{asset.id} misses the AOI")


@pytest.fixture
def served(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    reader = BgRecordingReader()
    ctx._specs["m"] = _spec(reader)
    ctx._specs["empty"] = _spec(NoCoverageReader(), name="empty")
    httpd, app = make_server(ctx, TOKEN, host="127.0.0.1", port=0, workers=2, background_workers=1)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    remote = RemoteContext(f"127.0.0.1:{httpd.server_address[1]}", TOKEN)
    yield remote, ctx, reader, httpd
    httpd.shutdown()
    httpd.server_close()
    app.close()


def test_a_fetch_runs_on_the_server_and_returns_the_result(served):
    remote, _, reader, _ = served
    res = remote.fetch("m", REQ)
    assert res.provenance.source_id == "fake" and res.provenance.asset_ids == ["scene-2"]   # the newest
    assert res.image.size == (100, 100)
    assert reader.background == [False]


def test_server_errors_reach_the_client_with_their_type(served):
    remote = served[0]
    with pytest.raises(NoDataAvailable) as ei:
        remote.fetch("empty", REQ)
    assert isinstance(ei.value.reasons["fake"], NoCoverage)
    with pytest.raises(KeyError):
        remote.fetch("no_such_modality", REQ)


def test_a_wrong_token_is_refused(served):
    remote, *_ , httpd = served
    with pytest.raises(AuthError):
        RemoteContext(f"127.0.0.1:{httpd.server_address[1]}", "wrong").ping()
    assert remote.ping()


def test_prefetch_runs_on_the_server_in_the_background(served):
    remote, _, reader, _ = served
    reqs = [ImageRequest(lat=46.0 + i * 0.1, lon=8.0, radius_m=500.0, gsd=10.0) for i in range(3)]
    h = remote.prefetch("m", reqs)
    h.wait(timeout=10)
    assert h.done()
    assert reader.reads == ["scene-2"] * 3 and reader.background == [True] * 3
    assert remote.server_stats()["queued_prefetch"] == 0


def test_a_cancelled_prefetch_runs_no_more_requests(served):
    remote, ctx, reader, _ = served
    gate = threading.Event()
    blocker = ctx.prefetcher                          # hold the one background worker
    orig = blocker.prefetch
    blocker.prefetch = lambda *a, **k: gate.wait(5) and orig(*a, **k)
    h = remote.prefetch("m", [REQ] * 4)
    h.cancel()
    gate.set()
    h.wait(timeout=10)
    assert len(reader.reads) <= 1                     # at most the one already running


def test_the_default_context_is_the_server_when_eodata_server_is_set(served, monkeypatch):
    httpd = served[3]
    monkeypatch.setattr(context_mod, "_DEFAULT", None)
    monkeypatch.setenv("EODATA_SERVER", f"127.0.0.1:{httpd.server_address[1]}")
    monkeypatch.setenv("EODATA_SERVER_TOKEN", TOKEN)
    ctx = context_mod.default_context()
    assert isinstance(ctx, RemoteContext) and context_mod.remote_default() is ctx
    assert ctx.fetch("m", REQ).provenance.source_id == "fake"


def test_an_address_file_is_read(served, tmp_path):
    httpd = served[3]
    f = tmp_path / "addr"
    f.write_text(f"127.0.0.1:{httpd.server_address[1]}\n")
    assert RemoteContext(str(f), TOKEN).ping()


def test_inventory_is_listed_on_the_server_with_the_callers_retry_pauses(served, monkeypatch):
    from eodata_fetchers.core import inventory as inv
    remote = served[0]
    seen = {}
    real = inv.inventory

    def recording(lat, lon, radius_m, *, ctx=None, **kw):
        if getattr(ctx, "remote", False):
            return real(lat, lon, radius_m, ctx=ctx, **kw)
        seen.update(kw, waits=inv._retry_waits(), local=ctx is served[1])
        return {"m": []}

    monkeypatch.setattr(inv, "inventory", recording)
    monkeypatch.setattr(inv, "RETRY_WAITS_S", (1, 2))
    out = inv.inventory(46.0, 8.0, 500.0, time=(None, None), modalities=["m"], gsd=10.0, ctx=remote)
    assert out == {"m": []}
    assert seen["waits"] == (1, 2) and seen["local"] and seen["modalities"] == ["m"] and seen["gsd"] == 10.0


def test_cloud_over_bbox_reads_on_the_server(served, monkeypatch):
    from eodata_fetchers.core import cloud
    remote = served[0]
    calls = []
    monkeypatch.setattr(cloud, "qa_preset", lambda a: calls.append(a.id))   # None: nothing to read
    ref = AssetRef("s1", "fake", None, box(8, 46, 8.1, 46.1), "EPSG:4326", 10.0, {}, StorageKind.HTTP)
    assert cloud.cloud_over_bbox(ref, (8, 46, 8.1, 46.1), ctx=remote) is None
    assert calls == ["s1"]


def test_a_strict_prefetch_raises_its_failure_and_a_lenient_one_does_not(served):
    remote = served[0]
    with pytest.raises(NoCoverage):
        remote.prefetch("empty", [REQ], strict=True, background=False)
    remote.prefetch("empty", [REQ], background=False)                 # best-effort: logged, not raised
    h = remote.prefetch("empty", [REQ, REQ], strict=True)
    with pytest.raises(NoCoverage):
        h.wait(timeout=10)


def test_a_strict_local_prefetch_without_any_scene_says_why(tmp_path):
    from eodata_fetchers.core.spec import SourcePlan
    from eodata_fetchers.core.spec import ModalitySpec

    class NoScenes:
        source_id = "none"

        def discover(self, query):
            raise NoCoverage("nothing here")

    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    plan = SourcePlan(id="none", quality="t", discovery=NoScenes(), reader=RecordingReader(), transforms=[], bands=["gray"])
    ctx._specs["n"] = ModalitySpec(name="n", sources=[plan], default_gsd=10.0)
    with pytest.raises(NoDataAvailable) as ei:
        ctx.prefetch("n", [REQ], background=False, strict=True)
    assert isinstance(ei.value.reasons["none"], NoCoverage)


def test_radius_factor_one_warms_exactly_the_request_grid(served):
    from eodata_fetchers.core.geometry import resolve_target_grid
    remote, _, reader, _ = served
    remote.prefetch("m", [REQ], radius_factor=1.0, background=False)
    remote.prefetch("m", [REQ], background=False)                     # the config's 1.5
    exact = resolve_target_grid(REQ, 10.0, None)
    assert reader.grids[0] == exact and reader.grids[1].width > exact.width


def test_seed_times_travel_to_the_server(served, monkeypatch):
    from eodata_fetchers.core import inventory as inv
    remote = served[0]
    seen = {}
    real = inv.inventory

    def recording(lat, lon, radius_m, *, ctx=None, **kw):
        if getattr(ctx, "remote", False):
            return real(lat, lon, radius_m, ctx=ctx, **kw)
        seen.update(kw)
        return {}

    monkeypatch.setattr(inv, "inventory", recording)
    t = _dt.datetime(2024, 6, 1, 12)
    inv.inventory(46.0, 8.0, 500.0, time=(t, t), modalities=["m"], seed_times=[t], ctx=remote)
    assert seen["seed_times"] == [t]


# --------------------------------------------------------------------------- #
# per-call deadline (a call that hangs must not hold its worker and its client)
# --------------------------------------------------------------------------- #
def test_hung_call_is_answered_and_its_worker_replaced():
    import threading as _th
    import time as _t
    from eodata_fetchers.core.errors import TransientNetwork
    from eodata_fetchers.core.server import Scheduler
    release = _th.Event()
    sched = Scheduler(workers=1, max_background=0, call_timeout_s=1.0)
    hung = sched.submit(lambda: release.wait(30) and "late")
    t0 = _t.monotonic()
    try:
        hung.result(timeout=10)
        raise AssertionError("the hung call should have been answered with TransientNetwork")
    except TransientNetwork:
        pass
    assert _t.monotonic() - t0 < 5
    nxt = sched.submit(lambda: "next")                 # the only worker is still hung: a replacement must serve this
    assert nxt.result(timeout=5) == "next"
    st = sched.stats()
    assert st["abandoned_calls"] == 1 and st["running_fetch"] == 0
    release.set()                                      # the hung thread finishes; its late result is dropped
    _t.sleep(0.2)
    assert sched.submit(lambda: 3).result(timeout=5) == 3
    sched.shutdown()


def test_no_deadline_when_disabled():
    from eodata_fetchers.core.server import Scheduler
    sched = Scheduler(workers=1, max_background=0, call_timeout_s=None)
    assert sched.submit(lambda: __import__("time").sleep(1.2) or "ok").result(timeout=5) == "ok"
    assert sched.stats()["abandoned_calls"] == 0
    sched.shutdown()


# --------------------------------------------------------------------------- #
# worker processes and the request log
# --------------------------------------------------------------------------- #
class _FakeWorkerCtx:
    """A worker's context: modality "hang" never returns, anything else answers with the worker's pid."""
    net = None

    def fetch(self, modality, req, variant=None):
        import os
        import time
        if modality == "hang":
            time.sleep(120)
        return ("fetched", modality, os.getpid())

    def close(self):
        pass


def _fake_worker_ctx():
    return _FakeWorkerCtx()


def _dead(pid, within_s=10.0):
    import os
    import time
    end = time.monotonic() + within_s
    while time.monotonic() < end:
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().split(")")[-1].split()[0] in ("Z", "X"):
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.2)
    return False


def test_process_mode_kills_the_worker_of_a_hung_call_and_logs_every_request(tmp_path):
    import json
    import os
    import time
    from eodata_fetchers.core.errors import TransientNetwork
    from eodata_fetchers.core.server import FetchServer
    log = tmp_path / "requests.jsonl"
    srv = FetchServer(_FakeWorkerCtx(), workers=1, background_workers=0, call_timeout_s=2.0, processes=True,
                      worker_context=f"{__name__}:_fake_worker_ctx", request_log=log)
    try:
        _, _, pid1 = srv.call("fetch", ("ok", None), {}, client="c1")
        assert pid1 != os.getpid()                       # the call ran in a worker process
        t0 = time.monotonic()
        with pytest.raises(TransientNetwork):
            srv.call("fetch", ("hang", None), {}, client="c1")
        assert time.monotonic() - t0 < 10
        assert _dead(pid1)                               # the hung call's worker was killed, not left running
        _, _, pid2 = srv.call("fetch", ("ok", None), {}, client="c1")
        assert pid2 not in (pid1, os.getpid())           # a fresh worker serves the next call
    finally:
        srv.close()
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["ok", "TransientNetwork", "ok"]
    assert all(r["op"] == "fetch" and r["client"] == "c1" and r["run_s"] is not None for r in rows)
    assert rows[1]["run_s"] >= 2.0
