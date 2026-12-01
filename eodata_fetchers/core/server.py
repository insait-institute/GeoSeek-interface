"""Fetch server: one process makes every request of many client processes, under one budget.

Each process normally keeps its own rate limiter and cache index (or shares them through lock
files, :mod:`io.shared_limiter`). Instead, one server process on one node can own a single
:class:`~.context.FetcherContext` and run the network calls of every client: ``fetch``,
``inventory``, ``cloud_over_bbox``, ``prefetch`` and ``prefetch_event``. Clients set ``EODATA_SERVER`` and
:func:`~.context.default_context` hands them a :class:`~.remote.RemoteContext`; the public calls are unchanged.

    python -m eodata_fetchers.core.server --port 8765            # on one node
    export EODATA_SERVER=~/.config/eodata_fetchers/server_address  # in every client (or host:port)

**Priority.** Every call is a job on one :class:`Scheduler`. Foreground jobs (everything but prefetch) always
start before a waiting background job, and background jobs hold at most ``background_workers`` of the workers,
so the rest stay free for the foreground. A prefetch batch is one job per request (``prefetch_event``: per
modality), so a fetch never waits behind a whole batch. Background jobs run inside :func:`~..io.net.background`,
and the server's ``NetClient`` is built with ``bg_yield``: per host, a background request takes a token only
while no foreground request is waiting for one, so prefetch uses whatever capacity the fetches leave idle.

**Wire.** ``POST /`` with a pickled ``(op, args, kwargs)``; the answer is a pickled ``("ok", value)`` or
``("err", exception)``, so results (``FetchResult``, ``AssetRef``) and the error taxonomy cross unchanged. A body
is unpickled only after its ``Authorization: Bearer <token>`` matched the server's token: unpickling runs code,
so the token is what keeps the port from being a remote shell. The token comes from ``EODATA_SERVER_TOKEN`` or
a file (``--token-file``, created owner-only when missing).
"""
from __future__ import annotations

import argparse
import hmac
import importlib
import itertools
import json
import os
import pickle
import secrets
import signal
import socket
import threading
import time
from collections import deque
from concurrent.futures import Future, InvalidStateError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
from concurrent.futures import wait as wait_futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, Optional

from loguru import logger

from ..io.net import background
from .errors import EODataError, NoDataAvailable, TransientNetwork

CONFIG_DIR = Path.home() / ".config" / "eodata_fetchers"
DEFAULT_ADDRESS_FILE = CONFIG_DIR / "server_address"
DEFAULT_TOKEN_FILE = CONFIG_DIR / "server_token"
DEFAULT_PORT = 8765
GROUP_KEEP_S = 3600.0          # a finished prefetch group is forgotten this long after it was submitted


# --------------------------------------------------------------------------- #
# Token
# --------------------------------------------------------------------------- #
def read_token(path: Optional[os.PathLike] = None) -> Optional[str]:
    """``EODATA_SERVER_TOKEN``, else the token file (``EODATA_SERVER_TOKEN_FILE`` or the default); None if neither."""
    tok = os.environ.get("EODATA_SERVER_TOKEN")
    if tok:
        return tok.strip()
    p = Path(path or os.environ.get("EODATA_SERVER_TOKEN_FILE") or DEFAULT_TOKEN_FILE).expanduser()
    try:
        return p.read_text().strip() or None
    except FileNotFoundError:
        return None


def ensure_token(path: Optional[os.PathLike] = None) -> str:
    """The server's token: :func:`read_token`, or a new random one written owner-only to the token file."""
    tok = read_token(path)
    if tok:
        return tok
    p = Path(path or os.environ.get("EODATA_SERVER_TOKEN_FILE") or DEFAULT_TOKEN_FILE).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(32)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok + "\n")
    logger.info(f"[server] new token written to {p} (owner-only; share the file to let others in)")
    return tok


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #
CALL_TIMEOUT_S = float(os.environ.get("EODATA_SERVER_CALL_TIMEOUT_S", 600))   # a call's longest run on the server


def _settle(fut: Future, value=None, exc: Optional[BaseException] = None) -> None:
    """Deliver a job's outcome, unless the watchdog already answered the call."""
    try:
        if exc is None:
            fut.set_result(value)
        else:
            fut.set_exception(exc)
    except InvalidStateError:
        pass
class Scheduler:
    """A worker pool with two queues: a waiting foreground job always starts before a waiting background one, and
    background jobs run on at most ``max_background`` workers at once. Background jobs run inside
    :func:`~..io.net.background`, so their requests are background traffic too.

    ``call_timeout_s`` bounds a job's run time: a watchdog answers a job still running after it with
    :class:`TransientNetwork` (the caller retries) and starts a replacement worker, so a call that hangs (a network
    read with no deadline) costs one thread, never the caller and never the pool's capacity. The hung thread exits
    when its call finally returns; its result is dropped."""

    def __init__(self, workers: int = 16, max_background: int = 4, call_timeout_s: Optional[float] = None):
        if workers < 1 or not 0 <= max_background <= workers:
            raise ValueError("need workers >= 1 and 0 <= max_background <= workers")
        self.workers = workers
        self.max_background = max_background
        self.call_timeout_s = call_timeout_s
        self._fg: deque = deque()
        self._bg: deque = deque()
        self._cv = threading.Condition()
        self._running = {"fg": 0, "bg": 0}
        self._active: Dict[int, list] = {}         # thread ident -> [start, future, lane, abandoned]
        self._abandoned = 0
        self._ids = itertools.count()
        self._stop = False
        self.on_abandon: Optional[Callable[[int], None]] = None   # FetchServer kills the abandoned thread's worker process
        self._threads = [self._spawn() for _ in range(workers)]
        if call_timeout_s:
            threading.Thread(target=self._watchdog, name="eodata-server-watchdog", daemon=True).start()

    def _spawn(self) -> threading.Thread:
        t = threading.Thread(target=self._run, name=f"eodata-server-{next(self._ids)}", daemon=True)
        t.start()
        return t

    def _watchdog(self) -> None:
        tick = max(1.0, min(10.0, self.call_timeout_s / 10))
        while not self._stop:
            time.sleep(tick)
            now = time.monotonic()
            with self._cv:
                frames = None
                for ident, entry in self._active.items():
                    start, fut, lane, abandoned = entry
                    if abandoned or now - start <= self.call_timeout_s:
                        continue
                    entry[3] = True
                    self._abandoned += 1
                    self._running[lane] -= 1
                    try:
                        fut.set_exception(TransientNetwork(
                            f"fetch-server call ran over {self.call_timeout_s:.0f} s; abandoned on the server, retry"))
                    except InvalidStateError:
                        pass
                    self._spawn()                   # keep the pool's capacity
                    if self.on_abandon is not None:
                        threading.Thread(target=self.on_abandon, args=(ident,), daemon=True).start()
                    if frames is None:
                        import sys
                        import traceback
                        frames = sys._current_frames()
                    stack = "".join(traceback.format_stack(frames[ident])[-12:]) if ident in frames else "(gone)"
                    logger.warning(f"[server] a {lane} call ran over {self.call_timeout_s:.0f} s: answered with "
                                   f"TransientNetwork, worker replaced ({self._abandoned} abandoned so far); "
                                   f"call: {getattr(fut, 'label', '')}\nwhere it hangs:\n{stack}")
                self._cv.notify_all()

    def submit(self, fn: Callable[[], object], *, background_job: bool = False, label: str = "") -> Future:
        fut: Future = Future()
        fut.label = label                        # what the watchdog logs if this call hangs
        with self._cv:
            if self._stop:
                fut.cancel()
                return fut
            (self._bg if background_job else self._fg).append((fut, fn))
            self._cv.notify()
        return fut

    def _next(self):
        """The next job and its lane, or None at shutdown (call under the lock)."""
        while not self._stop:
            if self._fg:
                return self._fg.popleft(), "fg"
            if self._bg and self._running["bg"] < self.max_background:
                return self._bg.popleft(), "bg"
            self._cv.wait()
        return None

    def _run(self) -> None:
        me = threading.get_ident()
        while True:
            with self._cv:
                nxt = self._next()
                if nxt is None:
                    return
                (fut, fn), lane = nxt
                self._running[lane] += 1
                entry = self._active[me] = [time.monotonic(), fut, lane, False]
            try:
                if fut.set_running_or_notify_cancel():
                    try:
                        if lane == "bg":
                            with background():
                                value = fn()
                        else:
                            value = fn()
                        _settle(fut, value=value)
                    except BaseException as exc:  # noqa: BLE001 - delivered to the future
                        _settle(fut, exc=exc)
            finally:
                with self._cv:
                    self._active.pop(me, None)
                    if entry[3]:                 # the watchdog answered this call and replaced this worker
                        return
                    self._running[lane] -= 1
                    self._cv.notify_all()        # a freed background slot may unblock a queued background job

    def running(self) -> list:
        """The calls running now: label, lane, seconds running (longest first)."""
        now = time.monotonic()
        with self._cv:
            rows = [{"label": getattr(fut, "label", ""), "lane": lane, "running_s": round(now - start, 1)}
                    for start, fut, lane, abandoned in self._active.values() if not abandoned]
        return sorted(rows, key=lambda r: -r["running_s"])

    def stats(self) -> dict:
        with self._cv:
            return {"workers": self.workers, "max_background": self.max_background,
                    "queued_fetch": len(self._fg), "queued_prefetch": len(self._bg),
                    "running_fetch": self._running["fg"], "running_prefetch": self._running["bg"],
                    "call_timeout_s": self.call_timeout_s, "abandoned_calls": self._abandoned}

    def shutdown(self) -> None:
        with self._cv:
            self._stop = True
            for q in (self._fg, self._bg):
                while q:
                    q.popleft()[0].cancel()
            self._cv.notify_all()


# --------------------------------------------------------------------------- #
# Prefetch groups (what a client's PrefetchHandle points at)
# --------------------------------------------------------------------------- #
class _Group:
    def __init__(self, strict: bool = False):
        self.futures = []
        self.cancel = threading.Event()
        self.strict = strict              # the first failure stops the group and is raised by wait
        self.created = time.monotonic()

    def done(self) -> bool:
        return all(f.done() for f in self.futures)

    def failure(self) -> Optional[BaseException]:
        """The first job's failure, in submission order (a strict group's)."""
        for f in self.futures:
            if f.done() and not f.cancelled() and f.exception() is not None:
                return f.exception()
        return None


# --------------------------------------------------------------------------- #
# Worker processes (--processes)
# --------------------------------------------------------------------------- #
# The fetch stack's native libraries (GDAL/PROJ through rasterio, decoders) are not safe under concurrent calls in one
# process: a threads-only server dies of heap corruption ("malloc(): unaligned tcache chunk detected").
# With processes, every call runs in a worker PROCESS that runs one call at a time; the scheduler's threads only wait
# for them, so priorities, the background cap and the watchdog are unchanged. Each worker builds its own context
# (--worker-context); give it a shared limiter directory (io.shared_limiter) so the workers keep ONE budget.
_WORKER_CTX = None
_GATES: dict = {}


def _proc_init(spec: Optional[str]) -> None:
    global _WORKER_CTX
    os.environ.pop("EODATA_SERVER", None)        # a worker fetches itself; it must never call the server
    from .context import set_default_context
    _WORKER_CTX = _load_factory(spec)() if spec else default_server_context()
    set_default_context(_WORKER_CTX)
    # count every request this worker charges to a host budget (the request log reports them per call)
    net = getattr(_WORKER_CTX, "net", None)
    if net is not None and hasattr(net, "gate"):
        orig_gate = net.gate

        def counted_gate(host_key, *a, **k):
            _GATES[host_key] = _GATES.get(host_key, 0) + 1
            return orig_gate(host_key, *a, **k)
        net.gate = counted_gate
        if hasattr(net, "_acquire"):
            orig_acq = net._acquire

            def counted_acquire(st, *a, **k):
                key = getattr(getattr(st, "policy", None), "host", None) or getattr(st, "key", "?")
                _GATES[f"acq:{key}"] = _GATES.get(f"acq:{key}", 0) + 1
                return orig_acq(st, *a, **k)
            net._acquire = counted_acquire


def _proc_main(conn, spec: Optional[str]) -> None:
    """A dedicated worker process: one call at a time from its scheduler thread, over a pipe. SIGUSR1 writes every
    thread's stack to stderr (the server log) -- the watchdog sends it before killing a hung worker."""
    import faulthandler
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    _proc_init(spec)
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        _GATES.clear()
        try:
            value = _proc_call(*msg)
            conn.send((True, (value, dict(_GATES))))
        except BaseException as exc:  # noqa: BLE001 - _proc_call raises picklable errors
            try:
                conn.send((False, exc))
            except Exception:  # noqa: BLE001
                conn.send((False, EODataError(f"worker error does not pickle: {exc!r}")))


_CALL_GATES = threading.local()


class _ProcWorker:
    """The worker process of one scheduler thread. A call the watchdog abandons is ended by killing this process
    (a shared pool could not: each abandoned call would keep a pool process busy, and the pool would starve)."""

    def __init__(self, spec: Optional[str]):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_proc_main, args=(child, spec), daemon=True)
        self.proc.start()
        child.close()

    def call(self, op, args, kwargs, bg):
        self.conn.send((op, args, kwargs, bg))
        ok, value = self.conn.recv()
        if ok:
            value, gates = value
            _CALL_GATES.gates = gates                         # read by FetchServer.call for the request log
            return value
        raise value

    def alive(self) -> bool:
        return self.proc.is_alive()

    def dump_and_kill(self) -> None:
        try:
            os.kill(self.proc.pid, signal.SIGUSR1)            # its stacks to the server log, then end it
            time.sleep(1.0)
        except Exception:  # noqa: BLE001
            pass
        self.proc.kill()


def _proc_call(op: str, args: tuple, kwargs: dict, bg: bool = False):
    """One call in a worker process; exceptions come back picklable."""
    ctx = _WORKER_CTX

    def run():
        if op == "fetch":
            return ctx.fetch(*args, **kwargs)
        if op == "inventory":
            from . import inventory as inv
            waits = kwargs.pop("retry_waits", ())
            with inv.retry_waits(waits):
                return inv.inventory(*args, ctx=ctx, **kwargs)
        if op == "cloud_over_bbox":
            from .cloud import cloud_over_bbox
            return cloud_over_bbox(*args, ctx=ctx, **kwargs)
        if op == "prefetch":
            return ctx.prefetcher.prefetch(*args, background=False, **kwargs)
        if op == "prefetch_event":
            return ctx.prefetcher.prefetch_event(*args, background=False, **kwargs)
        raise EODataError(f"unknown worker op {op!r}")
    try:
        if bg:
            with background():
                return run()
        return run()
    except BaseException as exc:  # noqa: BLE001
        raise _picklable_error(exc)


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #
class FetchServer:
    """Runs the client calls on ``ctx`` through a :class:`Scheduler`; :meth:`call` is the whole protocol."""

    FOREGROUND_OPS = ("fetch", "inventory", "cloud_over_bbox")

    def __init__(self, ctx, *, workers: int = 16, background_workers: int = 4,
                 call_timeout_s: Optional[float] = CALL_TIMEOUT_S, processes: bool = False,
                 worker_context: Optional[str] = None, request_log: Optional[os.PathLike] = None):
        self.ctx = ctx
        # one JSON line per request (fetch ops and prefetch jobs): when, what, from whom, queued / run time, outcome
        self._rlog = open(request_log, "a", buffering=1) if request_log else None
        self._rlog_lock = threading.Lock()
        self.worker_context = worker_context
        # one worker process per scheduler thread, killed when the watchdog abandons its call
        self.n_procs = workers if processes else 0
        self._procs = bool(processes)
        self._workers: Dict[int, _ProcWorker] = {}
        self._workers_lock = threading.Lock()
        self.scheduler = Scheduler(workers, background_workers, call_timeout_s)
        if processes:
            self.scheduler.on_abandon = self._kill_worker
        self._groups: Dict[str, _Group] = {}
        self._groups_lock = threading.Lock()
        self._ids = itertools.count(1)
        self.started = time.time()

    # -- dispatch ---------------------------------------------------------- #
    def _log_request(self, **row) -> None:
        if self._rlog is None:
            return
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}
        try:
            line = json.dumps(row, default=repr)
        except Exception:  # noqa: BLE001
            line = json.dumps({k: repr(v) for k, v in row.items()})
        with self._rlog_lock:
            self._rlog.write(line + "\n")

    @staticmethod
    def _label(op, args, kwargs) -> str:
        return f"{op} {', '.join(repr(a)[:400] for a in args)} {repr(kwargs)[:400]}"

    @staticmethod
    def _summary(value) -> str:
        if isinstance(value, (list, tuple, dict)):
            return f"{type(value).__name__}[{len(value)}]"
        shape = getattr(value, "shape", None)
        return f"{type(value).__name__}{list(shape) if shape is not None else ''}"

    def call(self, op: str, args: tuple, kwargs: dict, client: Optional[str] = None):
        if op in self.FOREGROUND_OPS:
            fn = getattr(self, f"_op_{op}")
            label = self._label(op, args, kwargs)
            t_submit = time.time(); t = {}

            def run():
                t["start"] = time.time()
                _CALL_GATES.gates = None
                try:
                    return fn(*args, **kwargs)
                finally:
                    t["gates"] = getattr(_CALL_GATES, "gates", None)
            fut = self.scheduler.submit(run, label=label)
            status, err, value = "ok", None, None
            try:
                value = fut.result()
                return value
            except BaseException as exc:  # noqa: BLE001
                status, err = type(exc).__name__, str(exc)[:500]
                raise
            finally:
                end = time.time(); start = t.get("start")
                self._log_request(op=op, client=client, args=label, status=status, error=err,
                                  queued_s=round((start or end) - t_submit, 2),
                                  run_s=round(end - start, 2) if start else None, total_s=round(end - t_submit, 2),
                                  result=self._summary(value) if status == "ok" else None, budget=t.get("gates"))
        if op in ("prefetch", "prefetch_event", "cancel"):
            self._log_request(op=op, client=client, args=self._label(op, args, kwargs), status="submitted")
        if op in ("prefetch", "prefetch_event", "wait", "cancel", "done", "stats", "ping"):
            return getattr(self, f"_op_{op}")(*args, **kwargs)
        raise EODataError(f"unknown fetch-server op {op!r}")

    # -- worker processes -------------------------------------------------- #
    def _kill_worker(self, ident: int) -> None:
        with self._workers_lock:
            w = self._workers.pop(ident, None)
        if w is not None:
            logger.warning(f"[server] killing the worker process {w.proc.pid} of an abandoned call (its stacks follow)")
            w.dump_and_kill()

    def _in_proc(self, op, args, kwargs, bg=False):
        """Run one call in this scheduler thread's worker process (started on first use, restarted if it died). A
        dead or killed worker answers the call with TransientNetwork, so the client retries."""
        ident = threading.get_ident()
        with self._workers_lock:
            w = self._workers.get(ident)
            if w is None or not w.alive():
                w = self._workers[ident] = _ProcWorker(self.worker_context)
        try:
            return w.call(op, args, kwargs, bg)
        except (EOFError, OSError, BrokenPipeError) as exc:
            with self._workers_lock:
                if self._workers.get(ident) is w:
                    del self._workers[ident]
            raise TransientNetwork(f"a fetch-server worker process ended during the call ({type(exc).__name__}); retry")

    # -- foreground -------------------------------------------------------- #
    def _op_fetch(self, modality, req, variant=None):
        if self._procs:
            return self._in_proc("fetch", (modality, req, variant), {})
        return self.ctx.fetch(modality, req, variant)

    def _op_inventory(self, lat, lon, radius_m, *, retry_waits=(), **kw):
        if self._procs:
            return self._in_proc("inventory", (lat, lon, radius_m), {**kw, "retry_waits": retry_waits})
        from . import inventory as inv
        with inv.retry_waits(retry_waits):       # the client's RETRY_WAITS_S, for this call only
            return inv.inventory(lat, lon, radius_m, ctx=self.ctx, **kw)

    def _op_cloud_over_bbox(self, asset, bbox, **kw):
        if self._procs:
            return self._in_proc("cloud_over_bbox", (asset, bbox), kw)
        from .cloud import cloud_over_bbox
        return cloud_over_bbox(asset, bbox, ctx=self.ctx, **kw)

    # -- background -------------------------------------------------------- #
    def _new_group(self, jobs, strict: bool = False) -> str:
        gid = f"g{next(self._ids)}"
        group = _Group(strict)

        def guarded(job):
            def run():
                if group.cancel.is_set():
                    return
                t0 = time.time(); status, err = "ok", None
                try:
                    job()
                except BaseException as exc:
                    status, err = type(exc).__name__, str(exc)[:500]
                    if strict:
                        group.cancel.set()           # a strict batch stops at its first failure, as a local one does
                    raise
                finally:
                    self._log_request(op="prefetch_job", group=gid, status=status, error=err, run_s=round(time.time() - t0, 2))
            return run

        group.futures = [self.scheduler.submit(guarded(j), background_job=True) for j in jobs]
        now = time.monotonic()
        with self._groups_lock:
            for k in [k for k, g in self._groups.items() if g.done() and now - g.created > GROUP_KEEP_S]:
                del self._groups[k]
            self._groups[gid] = group
        return gid

    def _op_prefetch(self, modality, requests, variant=None, *, radius_factor=None, strict=False):
        self.ctx.get_modality(modality)          # an unknown modality fails here, in the caller's call
        if self._procs:
            return self._new_group([lambda r=r: self._in_proc("prefetch", (modality, [r], variant),
                                                              {"radius_factor": radius_factor, "strict": strict}, bg=True)
                                    for r in requests], strict=strict)
        pf = self.ctx.prefetcher
        return self._new_group([lambda r=r: pf.prefetch(modality, [r], variant, background=False,
                                                        radius_factor=radius_factor, strict=strict)
                                for r in requests], strict=strict)

    def _op_prefetch_event(self, lat, lon, radius_m, *, modalities, **kw):
        for m in modalities:
            self.ctx.get_modality(m)
        if self._procs:
            return self._new_group([lambda m=m: self._in_proc("prefetch_event", (lat, lon, radius_m),
                                                              {"modalities": [m], **kw}, bg=True)
                                    for m in modalities])
        pf = self.ctx.prefetcher
        return self._new_group([lambda m=m: pf.prefetch_event(lat, lon, radius_m, modalities=[m],
                                                              background=False, **kw)
                                for m in modalities])

    # -- control ----------------------------------------------------------- #
    def _group(self, gid: str) -> Optional[_Group]:
        with self._groups_lock:
            return self._groups.get(gid)

    def _op_wait(self, gid, timeout=None) -> bool:
        """Block until the group is done or ``timeout`` passed; whether it is done. A done strict group raises its
        failure. A group the server no longer knows finished long ago."""
        g = self._group(gid)
        if g is None:
            return True
        wait_futures(g.futures, timeout=timeout)
        if not g.done():
            return False
        if g.strict and g.failure() is not None:
            raise g.failure()
        return True

    def _op_done(self, gid) -> bool:
        g = self._group(gid)
        return g is None or g.done()

    def _op_cancel(self, gid) -> None:
        g = self._group(gid)
        if g is not None:
            g.cancel.set()
            for f in g.futures:
                f.cancel()

    def _op_stats(self) -> dict:
        with self._groups_lock:
            open_groups = sum(not g.done() for g in self._groups.values())
        return {**self.scheduler.stats(), "running": self.scheduler.running(), "prefetch_groups_open": open_groups, "worker_processes": len(self._workers),
                "uptime_s": round(time.time() - self.started), "pid": os.getpid(),
                "host": socket.gethostname()}

    def _op_ping(self) -> str:
        return "pong"

    def close(self) -> None:
        self.scheduler.shutdown()
        with self._workers_lock:
            for w in self._workers.values():
                w.proc.kill()
            self._workers.clear()
        self.ctx.close()


def _picklable_error(exc: BaseException) -> BaseException:
    """``exc`` if it pickles; else the nearest stand-in that does (a NoDataAvailable keeps its picklable reasons)."""
    try:
        pickle.dumps(exc)
        return exc
    except Exception:  # noqa: BLE001 - any pickling failure
        pass
    if isinstance(exc, NoDataAvailable):
        reasons = {k: _picklable_error(v) for k, v in exc.reasons.items()}
        return NoDataAvailable(exc._message, reasons)
    try:
        stand_in = type(exc)(str(exc))
        pickle.dumps(stand_in)
        return stand_in
    except Exception:  # noqa: BLE001
        return EODataError(repr(exc))


def make_handler(server: FetchServer, token: str):
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 - http.server's naming
            given = (self.headers.get("Authorization") or "").encode()
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            if not hmac.compare_digest(given, expected):
                self._reply(403, b"bad token")   # checked before anything is unpickled
                return
            try:
                op, args, kwargs = pickle.loads(body)
                out = ("ok", server.call(op, tuple(args), dict(kwargs), client=self.client_address[0]))
            except BaseException as exc:  # noqa: BLE001 - sent to the client
                out = ("err", _picklable_error(exc))
            try:
                payload = pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc:  # noqa: BLE001 - a result that does not pickle
                payload = pickle.dumps(("err", EODataError(f"result of {op!r} does not pickle: {exc!r}")))
            self._reply(200, payload)

        def _reply(self, status: int, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):  # route http.server's access log to loguru
            logger.debug(f"[server] {self.address_string()} {fmt % args}")

    return Handler


def default_server_context():
    """The context a server runs on when no ``--context`` is given: default policies, background yielding."""
    from ..io.net import NetClient
    from .context import FetcherContext, default_host_policies
    return FetcherContext(net_client=NetClient(policies=default_host_policies(), bg_yield=True))


def _load_factory(spec: str) -> Callable:
    mod, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"--context wants module:function, got {spec!r}")
    return getattr(importlib.import_module(mod), attr)


def make_server(ctx, token: str, *, host: str = "0.0.0.0", port: int = DEFAULT_PORT, workers: int = 16,
                background_workers: int = 4, call_timeout_s: Optional[float] = CALL_TIMEOUT_S,
                processes: bool = False, worker_context: Optional[str] = None, request_log: Optional[os.PathLike] = None):
    """The bound HTTP server and the :class:`FetchServer` behind it; ``httpd.serve_forever()`` starts serving."""
    app = FetchServer(ctx, workers=workers, background_workers=background_workers, call_timeout_s=call_timeout_s,
                      processes=processes, worker_context=worker_context, request_log=request_log)
    httpd = ThreadingHTTPServer((host, port), make_handler(app, token))
    httpd.daemon_threads = True
    return httpd, app


def serve(ctx=None, *, host: str = "0.0.0.0", port: int = DEFAULT_PORT, token: Optional[str] = None,
          workers: int = 16, background_workers: int = 4, call_timeout_s: Optional[float] = CALL_TIMEOUT_S,
          address_file: Optional[os.PathLike] = DEFAULT_ADDRESS_FILE, processes: bool = False,
          worker_context: Optional[str] = None, request_log: Optional[os.PathLike] = None) -> None:
    """Serve until interrupted (Ctrl-C or SIGTERM). ``address_file`` gets ``<hostname>:<port>`` while serving (the bound
    address itself when ``host`` is the loopback interface)."""
    from .context import set_default_context
    # Calls inside the server run on its own context; an inherited EODATA_SERVER would point it at itself.
    os.environ.pop("EODATA_SERVER", None)
    ctx = ctx or default_server_context()
    if not processes and not getattr(ctx.net, "bg_yield", False):
        logger.warning("[server] the context's NetClient has no bg_yield: prefetch keeps its fixed share of each host")
    set_default_context(ctx)
    httpd, app = make_server(ctx, token or ensure_token(), host=host, port=port, workers=workers,
                             background_workers=background_workers, call_timeout_s=call_timeout_s,
                             processes=processes, worker_context=worker_context, request_log=request_log)
    # A server bound to the loopback interface is reachable under that address only, not under the host's name.
    loopback = host in ("localhost", "::1") or host.startswith("127.")
    address = f"{host if loopback else socket.gethostname()}:{httpd.server_address[1]}"
    if address_file:
        address_file = Path(address_file).expanduser()
        address_file.parent.mkdir(parents=True, exist_ok=True)
        address_file.write_text(address + "\n")
    if threading.current_thread() is threading.main_thread():
        # A job scheduler stops a job with SIGTERM: shut down cleanly (shutdown() must not run on the serving thread).
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=httpd.shutdown, daemon=True).start())
    # printed, not logged: a --context module may have raised the log level
    print(f"eodata_fetchers server on {address} ({workers} workers{' in ' + str(app.n_procs) + ' processes' if processes else ''}, "
          f"at most {background_workers} prefetching, "
          f"calls cut at {call_timeout_s or 'no limit'} s)",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        app.close()
        if address_file:
            try:
                if address_file.read_text().strip() == address:   # not a newer server's
                    address_file.unlink()
            except OSError:
                pass
        logger.info("[server] stopped")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="eodata_fetchers fetch server: one budget for many clients")
    ap.add_argument("--host", default="0.0.0.0", help="interface to bind (default: all)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="0 picks a free port")
    ap.add_argument("--workers", type=int, default=16, help="calls running at once")
    ap.add_argument("--background-workers", type=int, default=4, help="of those, at most this many prefetching")
    ap.add_argument("--call-timeout", type=float, default=CALL_TIMEOUT_S,
                    help="a call still running after this many seconds is answered with TransientNetwork and its worker "
                         "replaced (default $EODATA_SERVER_CALL_TIMEOUT_S or 600; 0 = no limit)")
    ap.add_argument("--token-file", default=None, help=f"default: $EODATA_SERVER_TOKEN_FILE or {DEFAULT_TOKEN_FILE}")
    ap.add_argument("--address-file", default=str(DEFAULT_ADDRESS_FILE), help="written with host:port while serving")
    ap.add_argument("--context", default=None,
                    help="module:function returning the FetcherContext to serve (give its NetClient bg_yield=True)")
    ap.add_argument("--processes", action="store_true",
                    help="run every call in a worker process (one call per process at a time): needed when the fetch "
                         "stack's native libraries are not thread-safe")
    ap.add_argument("--worker-context", default=None,
                    help="with --processes: module:function giving each worker's FetcherContext (default: --context's); "
                         "give it a shared_limiter_dir so the workers keep one budget")
    ap.add_argument("--request-log", default=None, help="append one JSON line per request (op, args, client, queued/run time, outcome)")
    a = ap.parse_args(argv)
    ctx = _load_factory(a.context)() if a.context else None
    serve(ctx, host=a.host, port=a.port, token=ensure_token(a.token_file), workers=a.workers,
          background_workers=a.background_workers, call_timeout_s=a.call_timeout or None,
          address_file=a.address_file or None, processes=a.processes,
          worker_context=a.worker_context or a.context, request_log=a.request_log)


if __name__ == "__main__":
    main()
