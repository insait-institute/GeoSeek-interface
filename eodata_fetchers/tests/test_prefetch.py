"""Tests for prefetch (network lane): temporal fan-out + explicit API.

Deterministic: fake sources + background=False, and fan-out futures are awaited.
No network.
"""
from __future__ import annotations

import datetime as _dt
import threading
import time

import numpy as np
from shapely.geometry import box

from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.prefetch import PrefetchConfig
from eodata_fetchers.core.spec import ModalitySpec, SourcePlan
from eodata_fetchers.core.types import AssetRef, ImageRequest, StorageKind
from eodata_fetchers.discovery.base import DiscoveryQuery
from eodata_fetchers.transforms.base import Phase, RasterStack, Transform


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class FakeDiscovery:
    def __init__(self, source_id, n_scenes=3):
        self.source_id = source_id
        self.n = n_scenes

    def discover(self, query):
        return [
            AssetRef(f"scene-{i}", self.source_id, _dt.datetime(2024, 6, 1 + i),
                     box(*query.bbox), "EPSG:32632", 10.0, {"gray": f"mem-{i}"},
                     StorageKind.HTTP, props={"eo:cloud_cover": float(i)})
            for i in range(self.n)
        ]


class RecordingReader:
    def __init__(self):
        self.reads = []

    def read(self, asset, bands, grid, prov, *, exact_grid=False):
        self.reads.append(asset.id)
        arr = np.zeros((grid.height, grid.width), np.float32)
        return RasterStack(bands={b: arr.copy() for b in bands}, crs=grid.crs,
                           transform=grid.transform)


class Gray(Transform):
    phase = Phase.POST_WARP

    def apply(self, stack, ctx):
        g = np.clip(stack.bands["gray"], 0, 255).astype(np.uint8)
        return RasterStack(bands={"R": g, "G": g, "B": g}, crs=stack.crs,
                           transform=stack.transform)


def _spec(reader, name="m"):
    plan = SourcePlan(id="fake", quality="t", discovery=FakeDiscovery("fake"),
                      reader=reader, transforms=[Gray()], bands=["gray"])
    return ModalitySpec(name=name, sources=[plan], default_gsd=10.0)


REQ = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)


# --------------------------------------------------------------------------- #
# temporal fan-out
# --------------------------------------------------------------------------- #
def test_fan_out_warms_other_scenes(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig(max_scenes=3))
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)

    result = ctx.fetch("m", REQ)          # foreground reads best scene (scene-0)
    handle = ctx.prefetcher.fan_out(ctx._specs["m"], REQ, None,
                                    result.provenance.asset_ids[0])
    handle.wait(timeout=5)

    assert "scene-0" in reader.reads
    assert "scene-1" in reader.reads and "scene-2" in reader.reads


def test_fan_out_disabled_when_max_scenes_1(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c",
                         prefetch=PrefetchConfig(max_scenes=1))
    ctx._specs["m"] = _spec(RecordingReader())
    assert ctx.prefetcher.fan_out(ctx._specs["m"], REQ, None, "scene-0") is None


def test_fan_out_disabled_when_prefetch_off(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    ctx.fetch("m", REQ)
    assert len(reader.reads) == 1          # only the foreground read; no fan-out


class RecordingDiscovery(FakeDiscovery):
    def __init__(self, source_id, n_scenes=3):
        super().__init__(source_id, n_scenes)
        self.bboxes = []

    def discover(self, query):
        self.bboxes.append(query.bbox)
        return super().discover(query)


class NoCoverageReader(RecordingReader):
    def read(self, asset, bands, grid, prov, *, exact_grid=False):
        from eodata_fetchers.core.errors import NoCoverage
        self.reads.append(asset.id)
        raise NoCoverage(f"{asset.id} misses the AOI")


def _fetch_with_fan_out(ctx, name, req):
    """``ctx.fetch`` and wait for the fan-out it starts."""
    handles = []
    orig = ctx.prefetcher.fan_out
    ctx.prefetcher.fan_out = lambda *a, **k: handles.append(orig(*a, **k)) or handles[-1]
    result = ctx.fetch(name, req)
    handles[0].wait(timeout=5)
    return result


def test_fan_out_discovers_with_the_fetch_box_and_warms_the_wider_one(tmp_path):
    # The fan-out's discovery query must be the fetch's (same window entry, no
    # second search); only the warm read is widened by radius_factor.
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig(max_scenes=3))
    reader, disc = RecordingReader(), RecordingDiscovery("fake")
    ctx._specs["m"] = _spec(reader)
    ctx._specs["m"].sources[0].discovery = disc
    grids = []
    orig = reader.read
    reader.read = lambda a, b, g, p, **k: grids.append(g) or orig(a, b, g, p, **k)
    _fetch_with_fan_out(ctx, "m", REQ)
    assert len(disc.bboxes) == 2 and disc.bboxes[0] == disc.bboxes[1]
    assert grids[1].width > grids[0].width            # the warm read covers the wider box


def test_fan_out_warms_the_plan_that_served(tmp_path):
    # Plan "a" finds scenes but cannot read them; "b" serves the fetch. The
    # fan-out must warm b's other scenes, not a's.
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig(max_scenes=3))
    ra, rb = NoCoverageReader(), RecordingReader()
    plans = [SourcePlan(id=sid, quality="t", discovery=FakeDiscovery(sid), reader=r,
                        transforms=[Gray()], bands=["gray"]) for sid, r in (("a", ra), ("b", rb))]
    ctx._specs["m"] = ModalitySpec(name="m", sources=plans, default_gsd=10.0)
    result = _fetch_with_fan_out(ctx, "m", REQ)
    assert result.provenance.source_id == "b"
    assert len(ra.reads) == 3                          # the fetch's tries only; nothing warmed from "a"
    assert sorted(rb.reads) == ["scene-0", "scene-1", "scene-2"]


def test_fan_out_honours_the_request_max_cloud_and_pins(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig(max_scenes=3))
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    spec = ctx._specs["m"]
    # scene-1 and scene-2 (cloud 1 and 2 %) are above the request's ceiling
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0, max_cloud=0.5)
    ctx.prefetcher.fan_out(spec, req, None, None, "fake").wait(timeout=5)
    assert reader.reads == ["scene-0"]
    # pinned: only the pinned scenes, no discovery
    reader.reads.clear()
    pinned = FakeDiscovery("fake").discover(DiscoveryQuery(bbox=(7.99, 45.99, 8.01, 46.01)))[1:]
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0, scenes=pinned)
    ctx.prefetcher.fan_out(spec, req, None, None, "fake").wait(timeout=5)
    assert sorted(reader.reads) == ["scene-1", "scene-2"]


# --------------------------------------------------------------------------- #
# explicit prefetch API
# --------------------------------------------------------------------------- #
def test_prefetch_batch_warms_best_scene(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig())
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    reqs = [ImageRequest(lat=46.0, lon=8.0, radius_m=500, gsd=10),
            ImageRequest(lat=46.1, lon=8.1, radius_m=500, gsd=10)]
    ctx.prefetch("m", reqs, background=False)
    # time=None -> "latest"; the fixture makes scene-2 newest (and cloudiest),
    # so warming must agree with what the foreground would have served.
    assert reader.reads.count("scene-2") == 2     # best scene per request


def test_prefetch_batch_discovers_with_the_fetch_box(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig())
    disc = RecordingDiscovery("fake")
    ctx._specs["m"] = _spec(RecordingReader())
    ctx._specs["m"].sources[0].discovery = disc
    ctx.prefetch("m", [REQ], background=False)
    ctx.fetch("m", REQ)
    assert len(disc.bboxes) == 2 and disc.bboxes[0] == disc.bboxes[1]


def test_prefetch_event_warms_multiple_modalities(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig())
    r1, r2 = RecordingReader(), RecordingReader()
    ctx._specs["a"] = _spec(r1, "a")
    ctx._specs["b"] = _spec(r2, "b")
    ctx.prefetch_event(46.0, 8.0, 500, modalities=["a", "b"],
                       time_window=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)),
                       max_scenes_per_modality=2, background=False)
    assert len(r1.reads) == 2 and len(r2.reads) == 2   # top-2 scenes each


def test_prefetch_event_discovers_over_the_widened_box(tmp_path):
    # No fetch entry to share: the event's neighbourhood is discovered as a whole.
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig())
    disc = RecordingDiscovery("fake")
    ctx._specs["m"] = _spec(RecordingReader())
    ctx._specs["m"].sources[0].discovery = disc
    ctx.prefetch_event(46.0, 8.0, 500, modalities=["m"], radius_factor=2.0, background=False)
    ctx.fetch("m", ImageRequest(lat=46.0, lon=8.0, radius_m=500.0))
    (w0, _, e0, _), (w1, _, e1, _) = disc.bboxes
    assert e0 - w0 > 1.5 * (e1 - w1)


def test_prefetch_cancel_flag(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=PrefetchConfig())
    ctx._specs["m"] = _spec(RecordingReader())
    h = ctx.prefetch("m", [REQ], background=True)
    h.cancel()
    h.wait(timeout=5)
    assert h.cancelled


# --------------------------------------------------------------------------- #
# Automatic fan-out is opt-in: it is speculative traffic (max_scenes extra
# scenes over an inflated area) after *every* foreground fetch. The session
# budget bounds it (see test_prefetch_budget.py).
# --------------------------------------------------------------------------- #
def test_default_context_does_not_fan_out(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c")     # no prefetch argument
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    ctx.fetch("m", REQ)
    assert len(reader.reads) == 1                       # foreground read only
    assert ctx.prefetcher.cfg.enabled is False


def test_prefetch_true_opts_in(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=True)
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    ctx.fetch("m", REQ)
    handle = ctx.prefetcher.fan_out(ctx._specs["m"], REQ, None, "scene-0")
    assert handle is not None
    handle.wait(timeout=5)
    assert len(reader.reads) > 1


def test_explicit_prefetch_api_works_with_fanout_off(tmp_path):
    """Turning off automatic warming must not disable the deliberate call."""
    ctx = FetcherContext(cache_root=tmp_path / "c")     # fan-out off
    reader = RecordingReader()
    ctx._specs["m"] = _spec(reader)
    ctx.prefetch("m", [REQ], background=False)
    assert len(reader.reads) == 1


# --------------------------------------------------------------------------- #
# Lifecycle: speculative work must never hold the interpreter open.
#
# ThreadPoolExecutor can't provide this -- concurrent.futures joins its
# non-daemon workers from threading._shutdown(), which CPython runs *before*
# atexit handlers, so an atexit hook is already too late.
# --------------------------------------------------------------------------- #
def test_prefetch_pool_threads_are_daemon(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=True)
    assert ctx.prefetcher._net._threads
    assert all(t.daemon for t in ctx.prefetcher._net._threads)


def test_shutdown_is_observable_by_a_running_job(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=True)
    started, saw_stop = threading.Event(), threading.Event()

    def job():
        started.set()
        for _ in range(200):
            if ctx.prefetcher.stopping:
                saw_stop.set()
                return
            time.sleep(0.01)

    ctx.prefetcher._net.submit(job)
    assert started.wait(2)
    ctx.close()
    assert saw_stop.wait(2), "a running job must see the shutdown flag"


def test_shutdown_cancels_queued_work(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=True)
    ran = []
    release = threading.Event()

    # occupy every worker so the rest of the work sits in the queue
    for _ in range(ctx.prefetcher.cfg.net_workers):
        ctx.prefetcher._net.submit(lambda: release.wait(2))
    queued = [ctx.prefetcher._net.submit(lambda: ran.append(1)) for _ in range(5)]

    ctx.close()
    release.set()
    assert all(f.cancelled() for f in queued)
    assert ran == []


def test_submit_after_shutdown_returns_a_cancelled_future(tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=True)
    ctx.close()
    assert ctx.prefetcher._net.submit(lambda: 1).cancelled()


def test_close_is_idempotent_and_context_manager_works(tmp_path):
    with FetcherContext(cache_root=tmp_path / "c", prefetch=True) as ctx:
        assert ctx.prefetcher.stopping is False
    assert ctx.prefetcher.stopping is True
    ctx.close()                       # second call must not raise


def test_shutdown_does_not_orphan_a_dequeued_future():
    """A worker that dequeues a real item after _stop is set must resolve its
    future (cancel), not leave it PENDING — else handle.wait() would hang."""
    import time as _t
    from concurrent.futures import Future
    from eodata_fetchers.core.prefetch import _DaemonPool

    pool = _DaemonPool(1, "race-test")
    started, release = threading.Event(), threading.Event()

    def block():
        started.set()
        release.wait(5)

    pool.submit(block)
    assert started.wait(5)                 # the one worker is busy
    pool._stop.set()                       # shutdown flag flips...
    orphan = Future()
    pool._q.put((orphan, lambda: 1, (), {}))   # ...and a real item is still queued
    pool._q.put(None)                      # let the worker exit afterwards
    release.set()                          # worker finishes block(), dequeues orphan

    for _ in range(100):
        if orphan.done():
            break
        _t.sleep(0.02)
    assert orphan.done()                   # resolved (cancelled), never PENDING
