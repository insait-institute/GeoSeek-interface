"""Prefetch: warm the block/tile cache for the neighborhood of a request.

Access is bursty and local — an agent revisits the same place across dates and
sensors around an event — so warming the spatiotemporal neighborhood turns later
requests into cache hits.

Per the project's policy (batched + polite API use beats latency), the network
lane is a bounded pool running *async* to the foreground: the user's own image
returns first, then temporal fan-out and the explicit ``prefetch`` /
``prefetch_event`` API warm the neighborhood — always through the NetClient
politeness layer, so warming can never trip a rate limit.

Background jobs run at **background priority** (:func:`~..io.net.background`):
per host they get at most ``net_share`` of the request rate and leave one
connection free for foreground calls. Automatic fan-out is also capped by a
per-session **budget** (``max_bytes`` / ``max_requests``), checked between
assets and charged when an asset finishes, so it may overshoot by about one
asset per ``net_workers`` job running at once. The explicit calls are what
the caller asked for, so they run at background priority but are not capped.

(Resolution prefetch for zoom-out — warming coarser overviews of the wider area
— is not implemented: downsampling a small-AOI block cannot fill the wider
coarse cells a zoom-out needs.)

Everything is best-effort: failures are logged and swallowed.
"""
from __future__ import annotations

import atexit
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from loguru import logger

from ..io.net import TrafficTag, background
from .errors import FailOverError, NoDataAvailable, TooCloudy
from .geometry import ground_gsd, resolve_target_grid
from .spec import ModalitySpec, SourcePlan
from .types import ImageRequest, Provenance, TargetGrid


@dataclass
class PrefetchConfig:
    enabled: bool = True
    net_workers: int = 2          # bounded network prefetch concurrency
    max_scenes: int = 4           # temporal fan-out breadth (per source)
    radius_factor: float = 1.5    # spatial over-fetch for warming (pans hit)
    # Per-session ceiling on automatic fan-out (None = unbounded).
    max_bytes: Optional[int] = 2 * 1024 ** 3
    max_requests: Optional[int] = 2000
    # Background share of each host's rate, and connections kept for the
    # foreground. Applied to the context's own NetClient (not a caller's).
    net_share: float = 0.25
    bg_concurrency_reserve: int = 1


class _Budget:
    """Thread-safe byte/request counters for one session's automatic fan-out."""

    def __init__(self, max_bytes: Optional[int], max_requests: Optional[int]):
        self.max_bytes = max_bytes
        self.max_requests = max_requests
        self.bytes = 0
        self.requests = 0
        self._lock = threading.Lock()

    def charge_bytes(self, n: int) -> None:
        with self._lock:
            self.bytes += n

    def count_request(self) -> None:
        with self._lock:
            self.requests += 1

    @property
    def exhausted(self) -> bool:
        return ((self.max_bytes is not None and self.bytes >= self.max_bytes) or
                (self.max_requests is not None and self.requests >= self.max_requests))


@dataclass
class PrefetchHandle:
    """Awaitable/cancellable handle for a background prefetch job."""

    futures: List[Future] = field(default_factory=list)
    _cancel: threading.Event = field(default_factory=threading.Event)
    budget: Optional[_Budget] = None      # set for automatic fan-out only
    strict: bool = False                  # wait() raises the job's failure instead of swallowing it

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def wait(self, timeout: Optional[float] = None) -> None:
        for f in self.futures:
            try:
                f.result(timeout=timeout)
            except Exception:  # best-effort, unless strict
                if self.strict:
                    raise

    def done(self) -> bool:
        return all(f.done() for f in self.futures)


class _DaemonPool:
    """Bounded pool of **daemon** workers handing back ``Future``s.

    Deliberately not a ``ThreadPoolExecutor``. Its workers are non-daemon and
    ``concurrent.futures`` joins them from ``threading._shutdown()``, which
    CPython runs *before* ``atexit`` handlers — so no atexit hook can stop
    speculative warming from holding the interpreter open. (Measured: a 1 s job
    delays exit by 1 s and the atexit callback fires afterwards.) Daemon threads
    simply don't get joined, so an abandoned prefetch costs nothing at exit.
    """

    def __init__(self, workers: int, name: str):
        self._q: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._run, name=f"{name}-{i}", daemon=True)
            for i in range(max(1, workers))
        ]
        for t in self._threads:
            t.start()

    def submit(self, fn, *args, **kwargs) -> Future:
        fut: Future = Future()
        if self._stop.is_set():
            fut.cancel()
            return fut
        self._q.put((fut, fn, args, kwargs))
        return fut

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fut, fn, args, kwargs = item
            if self._stop.is_set():
                # Shutdown raced us after we dequeued this item: it wasn't in the
                # queue for shutdown() to cancel, so resolve it here or a
                # handle.wait() with no timeout would block on it forever.
                fut.cancel()
                continue
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as exc:  # noqa: BLE001 - delivered to the future
                fut.set_exception(exc)

    def shutdown(self) -> None:
        self._stop.set()
        while True:                      # cancel queued work so waiters unblock
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        for _ in self._threads:
            self._q.put(None)


class Prefetcher:
    def __init__(self, ctx, config: Optional[PrefetchConfig] = None):
        self.ctx = ctx
        self.cfg = config or PrefetchConfig()
        self._net = _DaemonPool(self.cfg.net_workers, "eodata-prefetch-net")
        self._stopping = threading.Event()
        self.budget = _Budget(self.cfg.max_bytes, self.cfg.max_requests)
        atexit.register(self.shutdown)

    def shutdown(self) -> None:
        """Stop accepting work and unwind in-flight jobs at their next checkpoint.

        Queued jobs are cancelled outright; the ``_stopping`` event is what lets
        a job that is already running bail out between assets rather than
        finishing the whole scene.
        """
        self._stopping.set()
        self._net.shutdown()

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    def _aborted(self, handle: PrefetchHandle) -> bool:
        """Checkpoint: cancelled, shutting down, or out of budget."""
        if self._stopping.is_set() or handle.cancelled:
            return True
        if handle.budget is not None and handle.budget.exhausted:
            logger.debug(f"prefetch budget exhausted: {self.stats()}")
            return True
        return False

    def stats(self) -> dict:
        """Automatic fan-out usage this session, against its limits."""
        b = self.budget
        return {"bytes": b.bytes, "requests": b.requests,
                "max_bytes": b.max_bytes, "max_requests": b.max_requests,
                "exhausted": b.exhausted}

    def submit_background(self, fn, budget: Optional[_Budget] = None) -> Future:
        """Run ``fn`` on the prefetch pool at background priority (requests
        charged to ``budget`` when given); its ``Future``."""
        return self._net.submit(self._in_background(fn, budget))

    @staticmethod
    def _in_background(fn, budget: Optional[_Budget]):
        tag = TrafficTag(budget.count_request if budget is not None else None)

        def run():
            with background(tag):
                return fn()

        return run

    # ------------------------------------------------------------------ #
    # Network lane: temporal fan-out (auto, async)
    # ------------------------------------------------------------------ #
    def fan_out(self, spec: ModalitySpec, req: ImageRequest, variant: Optional[str],
                served_asset_id: Optional[str],
                served_plan_id: Optional[str] = None) -> Optional[PrefetchHandle]:
        """Warm the other nearby scenes for the winning source (fire-and-forget).

        ``served_plan_id`` is the plan that served the fetch; without it, the
        first plan with qualifying scenes is warmed.
        """
        if not self.cfg.enabled or self.cfg.max_scenes <= 1:
            return None
        if self.budget.exhausted:
            return None
        handle = PrefetchHandle(budget=self.budget)
        handle.futures.append(self.submit_background(
            lambda: self._fan_out_job(spec, req, variant, served_asset_id, served_plan_id, handle),
            self.budget))
        return handle

    def _fan_out_job(self, spec, req, variant, served_asset_id, served_plan_id, handle):
        plans = [p for p in spec.sources_for(variant)
                 if served_plan_id is None or p.id == served_plan_id]
        warm_grid = self._warm_grid(req, spec)
        for plan in plans:
            assets = self._select(spec, plan, req, relax=served_plan_id is not None)
            if not assets:
                continue
            for asset in assets[: self.cfg.max_scenes]:
                if self._aborted(handle):
                    return
                if asset.id == served_asset_id:
                    continue
                self._warm_asset(plan, asset, warm_grid, handle.budget)
            return   # only the winning source

    # ------------------------------------------------------------------ #
    # Network lane: explicit API
    # ------------------------------------------------------------------ #
    def prefetch(self, modality: str, requests: Sequence[ImageRequest],
                 variant: Optional[str] = None, *, background: bool = True,
                 radius_factor: Optional[float] = None, strict: bool = False) -> PrefetchHandle:
        """Warm the cache for an explicit batch of requests (dataset generation).

        ``radius_factor`` widens each read (default ``PrefetchConfig.radius_factor``; 1.0 reads exactly the
        request's grid). ``strict``: a request no source can warm -- no scene anywhere (``NoDataAvailable``
        with each source's reason) or a failed read -- stops the batch and is raised, from this call when
        ``background=False``, else from ``handle.wait()``.
        """
        spec = self.ctx.get_modality(modality)
        handle = PrefetchHandle(strict=strict)

        def job():
            for req in requests:
                if self._aborted(handle):
                    return
                v = variant or spec.default_variant
                reasons: dict = {}
                for plan in spec.sources_for(v):
                    assets = self._select(spec, plan, req, reasons=reasons)
                    if assets:
                        self._warm_asset(plan, assets[0], self._warm_grid(req, spec, radius_factor),
                                         strict=strict)
                        break
                else:
                    if strict:
                        raise NoDataAvailable(f"prefetch: no source of '{modality}' has a scene", reasons)

        return self._launch(job, handle, background)

    def prefetch_event(
        self, lat: float, lon: float, radius_m: float, *,
        time_window=None, modalities: Sequence[str],
        max_scenes_per_modality: int = 3, radius_factor: Optional[float] = None,
        gsd: Optional[float] = None, background: bool = True,
    ) -> PrefetchHandle:
        """Warm an area x time-window x modalities neighborhood around an event.

        Unlike fan-out, discovery runs over the widened box itself: the event's
        requests are not made yet, so there is no fetch entry to share.
        """
        factor = radius_factor if radius_factor is not None else self.cfg.radius_factor
        handle = PrefetchHandle()

        def job():
            for name in modalities:
                if self._aborted(handle):
                    return
                spec = self.ctx.get_modality(name)
                req = ImageRequest(
                    lat=lat, lon=lon, radius_m=radius_m * factor,
                    time=time_window, gsd=gsd or spec.default_gsd,
                )
                grid = resolve_target_grid(req, spec.default_gsd,
                                           spec.default_size)
                for plan in spec.sources_for(spec.default_variant):
                    assets = self._select(spec, plan, req, grid=grid)
                    if not assets:
                        continue
                    for asset in assets[:max_scenes_per_modality]:
                        if self._aborted(handle):
                            return
                        self._warm_asset(plan, asset, grid)
                    break

        return self._launch(job, handle, background)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _launch(self, job, handle: PrefetchHandle, background: bool) -> PrefetchHandle:
        if background:
            handle.futures.append(self.submit_background(job))
        else:
            job()
        return handle

    def _warm_grid(self, req: ImageRequest, spec: ModalitySpec,
                   radius_factor: Optional[float] = None) -> TargetGrid:
        """Grid inflated by ``radius_factor`` (default the config's) at the request's resolution; the request's
        own grid at 1."""
        factor = self.cfg.radius_factor if radius_factor is None else radius_factor
        base = resolve_target_grid(req, spec.default_gsd, spec.default_size)
        if factor == 1:
            return base
        gsd = ground_gsd(base)
        inflated = ImageRequest(
            lat=req.lat, lon=req.lon, radius_m=req.radius_m * factor,
            time=req.time, gsd=gsd, crs=req.crs, resampling=req.resampling,
        )
        return resolve_target_grid(inflated, spec.default_gsd, spec.default_size)

    def _select(self, spec: ModalitySpec, plan: SourcePlan, req: ImageRequest,
                *, grid: Optional[TargetGrid] = None,
                relax: bool = False, reasons: Optional[dict] = None):
        """The scenes ``fetch`` would try for ``req`` with ``plan``, best first; None
        if none qualify.

        Same selection and same discovery query as the foreground (the request's
        own grid unless ``grid`` is given), so the discovery is a cache hit and
        the warmed scene is the one ``fetch`` reads. ``relax``: the plan is known
        to have served this request, so if every scene is too cloudy the fetch
        took the relaxed-cloud retry; select as it did.
        """
        from .pipeline import select_scenes
        grid = grid or resolve_target_grid(req, spec.default_gsd, spec.default_size)
        relaxed = relax and spec.relax_cloud_if_all_fail and req.max_cloud is None
        try:
            try:
                return select_scenes(plan, req, grid)
            except TooCloudy:
                if not relaxed:
                    raise
                return select_scenes(plan, req, grid, max_cloud=None)
        except FailOverError as e:
            logger.debug(f"prefetch discover skipped {plan.id}: {e!r}")
            if reasons is not None:
                reasons[plan.id] = e
            return None

    def _warm_asset(self, plan: SourcePlan, asset, grid: TargetGrid,
                    budget: Optional[_Budget] = None, *, strict: bool = False) -> None:
        """Populate the cache for one asset by running the reader (no transforms); a failure is logged, or raised
        when ``strict``."""
        prov = Provenance(plan.id, plan.quality)
        try:
            bands = list(plan.bands) or list(asset.assets.keys())
            plan.reader.read(asset, bands, grid, prov)
            logger.debug(f"prefetch warmed {plan.id}/{asset.id}")
        except Exception as e:  # best-effort, unless strict
            logger.debug(f"prefetch warm failed {plan.id}/{asset.id}: {e!r}")
            if strict:
                raise
        finally:
            if budget is not None:
                budget.charge_bytes(int(prov.cache.get("bytes_fetched", 0) or 0))
