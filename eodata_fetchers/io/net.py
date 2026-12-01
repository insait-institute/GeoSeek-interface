"""Central politeness layer for all outbound network requests.

Every HTTP fetch in the package should go through a :class:`NetClient` so that
rate limiting, concurrency caps, single-flight de-duplication, retry/backoff and
circuit breaking are enforced uniformly and independently of the (threaded)
concurrency model above it.

Design notes
------------
* **Token-bucket rate limiter** per host key. A host may declare more than one
  bucket (e.g. a requests/min cap *and* a second per-minute quota);
  a request must acquire from *all* of them.
* **Concurrency semaphore** per host key caps simultaneous connections.
* **Single-flight**: concurrent requests sharing a ``flight_key`` collapse into a
  single network call; the rest await the shared result.
* **Retry** honors ``Retry-After`` on 429/503, otherwise exponential backoff
  with jitter, and never retry-storms.
* **Every failure exits as an** :class:`~eodata_fetchers.core.errors.EODataError`.
  Nothing raises a raw ``requests`` exception, because those bypass the
  pipeline's fail-over: 404/410 (plus a host's ``nocoverage_statuses``) ->
  ``NoCoverage``, other 4xx -> ``Misconfigured``,
  401/403 -> ``AuthError``, 429/503 -> ``RateLimited``, 5xx/timeouts ->
  ``TransientNetwork``.
* **Circuit breaker**: after repeated rate-limit/auth failures a host key is put
  in a cooling state and requests fail fast (feeding source fail-over).
* **Background priority**: work running inside :func:`background` (prefetch)
  must also take a token from a per-host background bucket refilling at
  ``bg_share`` of the host's rate, and may hold at most ``max_concurrency -
  bg_reserve`` connections. So speculation never uses more than its share of
  a host's budget, and foreground calls always find a free connection. A host
  with no connection to spare (``max_concurrency <= bg_reserve``) refuses
  background work with ``RateLimited``.
  With ``bg_yield`` (the fetch server's client) there is no fixed share:
  background work draws on the host's own buckets, but only while no
  foreground request is waiting for a token there, so it uses whatever the
  foreground leaves idle. The connection reserve still applies.
  The marker is a ``contextvars`` value; worker pools that run requests
  on behalf of a caller submit through :func:`bind_context` to keep it.
* **Shared across processes** (opt-in): with ``shared_limiter_dir`` a host's
  bucket, connection slots and breaker live in lock files there
  (:mod:`io.shared_limiter`), so concurrent builds, on one node or several,
  share one budget. The background share stays per process.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import requests
from loguru import logger

from ..core.errors import (
    AuthError,
    Misconfigured,
    NoCoverage,
    RateLimited,
    TransientNetwork,
)

# --------------------------------------------------------------------------- #
# Time source (indirection makes rate/breaker logic testable)
# --------------------------------------------------------------------------- #
_now = time.monotonic


# --------------------------------------------------------------------------- #
# Background (low-priority) traffic marker
# --------------------------------------------------------------------------- #
class TrafficTag:
    """Marks the current work as background; counts the requests it makes.

    ``on_request`` (optional) is called once per HTTP attempt or gated call,
    which is how a prefetch budget learns the exact request count.
    """

    def __init__(self, on_request: Optional[Callable[[], None]] = None):
        self.on_request = on_request


_TRAFFIC: "contextvars.ContextVar[Optional[TrafficTag]]" = contextvars.ContextVar(
    "eodata_traffic", default=None)


@contextmanager
def background(tag: Optional[TrafficTag] = None):
    """Run the enclosed requests at background priority."""
    token = _TRAFFIC.set(tag or TrafficTag())
    try:
        yield
    finally:
        _TRAFFIC.reset(token)


def is_background() -> bool:
    return _TRAFFIC.get() is not None


def bind_context(fn: Callable) -> Callable:
    """Wrap ``fn`` to run in the *caller's* context, for pool submission.

    Pool threads start with an empty context, so without this a prefetch's
    tile requests would run at foreground priority. Each call runs
    in its own copy because one Context cannot be entered by two threads.
    """
    parent = contextvars.copy_context()

    def run(*args, **kwargs):
        return parent.copy().run(fn, *args, **kwargs)

    return run


# --------------------------------------------------------------------------- #
# Token bucket
# --------------------------------------------------------------------------- #
_YIELD_POLL_S = 0.05


class TokenBucket:
    """Thread-safe token bucket. ``rate`` tokens/sec, capacity ``burst``."""

    def __init__(self, rate_per_sec: float, burst: Optional[float] = None):
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self.rate = rate_per_sec
        self.capacity = burst if burst is not None else max(1.0, rate_per_sec)
        self._tokens = self.capacity
        self._last = _now()
        self._lock = threading.Lock()
        self._waiting = 0              # normal-priority callers waiting for tokens

    @classmethod
    def per_minute(cls, rpm: float, burst: Optional[float] = None) -> "TokenBucket":
        return cls(rpm / 60.0, burst=burst if burst is not None else max(1.0, rpm))

    def _refill(self) -> None:
        t = _now()
        elapsed = t - self._last
        self._last = t
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)

    def acquire(self, cost: float = 1.0, timeout: Optional[float] = None, *,
                low_priority: bool = False) -> bool:
        """Block until ``cost`` tokens are available (or ``timeout`` elapses).

        ``low_priority``: take tokens only while no normal-priority caller is
        waiting for them, so a low-priority caller gets what the others leave idle.
        """
        deadline = None if timeout is None else _now() + timeout
        counted = False
        try:
            while True:
                with self._lock:
                    self._refill()
                    if self._tokens >= cost and not (low_priority and self._waiting):
                        self._tokens -= cost
                        return True
                    if not low_priority and not counted:
                        self._waiting += 1
                        counted = True
                    deficit = cost - self._tokens
                    # Yielding with tokens in hand: look again shortly, after the waiter took them.
                    wait = deficit / self.rate if deficit > 0 else _YIELD_POLL_S
                if deadline is not None:
                    remaining = deadline - _now()
                    if remaining <= 0:
                        return False
                    wait = min(wait, remaining)
                time.sleep(max(0.0, wait))
        finally:
            if counted:
                with self._lock:
                    self._waiting -= 1


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #
class CircuitBreaker:
    """Opens (fails fast) after ``threshold`` failures; recloses after ``cool_s``."""

    def __init__(self, threshold: int = 3, cool_s: float = 60.0):
        self.threshold = threshold
        self.cool_s = cool_s
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def is_open(self) -> bool:
        with self._lock:
            if self._open_until and _now() < self._open_until:
                return True
            if self._open_until and _now() >= self._open_until:
                # cooled off -> half-open: reset
                self._open_until = 0.0
                self._failures = 0
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = 0.0

    def record_failure(self, cool_s: Optional[float] = None) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = _now() + (cool_s if cool_s is not None else self.cool_s)


# --------------------------------------------------------------------------- #
# Single-flight
# --------------------------------------------------------------------------- #
class _Flight:
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result = None
        self.error: Optional[BaseException] = None


class SingleFlight:
    """Collapse concurrent calls sharing a key into one execution.

    A background caller joins a foreground flight, but a foreground caller never
    joins a background one: it would wait behind the background share of the
    host's budget and inherit errors that only background work gets (e.g. the
    ``RateLimited`` refusal on a host with no connection to spare). It leads its
    own flight instead, which later background callers then join.
    """

    def __init__(self) -> None:
        self._inflight: Dict[object, _Flight] = {}
        self._lock = threading.Lock()

    def do(self, key: str, fn: Callable[[], object]) -> object:
        own = ("bg", key) if is_background() else key
        with self._lock:
            flight = self._inflight.get(key)        # a foreground flight serves everyone
            if flight is None and own != key:
                flight = self._inflight.get(own)
            leader = flight is None
            if leader:
                flight = _Flight()
                self._inflight[own] = flight
        if not leader:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.result
        try:
            flight.result = fn()
            return flight.result
        except BaseException as exc:  # noqa: BLE001 - re-raised to all waiters
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(own, None)
            flight.event.set()


# --------------------------------------------------------------------------- #
# Host policy + client
# --------------------------------------------------------------------------- #
@dataclass
class HostPolicy:
    """Per-host politeness policy."""

    rpm: float = 60.0                       # requests per minute (primary bucket)
    max_concurrency: int = 4
    burst: Optional[float] = None           # bucket capacity; None -> == rpm
    breaker_threshold: int = 3
    breaker_cool_s: float = 60.0
    timeout_s: float = 30.0
    max_retries: int = 4
    # Longest Retry-After we will actually sit through. Beyond this, waiting is
    # worse than failing over: the thread is parked and the caller has other
    # sources to try: "wait if within budget, else next source +
    # open circuit breaker".
    retry_after_max_s: float = 120.0
    backoff_base_s: float = 0.5
    backoff_max_s: float = 30.0
    # Extra statuses that mean "not here" for this host, on top of 404/410.
    # A tile server may answer a tile outside a layer's grid extent with 400, which
    # would otherwise be Misconfigured and sink a whole mosaic at a coverage
    # border instead of masking one tile.
    nocoverage_statuses: Tuple[int, ...] = ()
    # False for CDNs serving signed URLs: a 401/403 there means *that* link
    # expired, not that the host refuses us, so it must not open the breaker
    # (which would also block the fresh links a re-search brings).
    auth_trips_breaker: bool = True

    def build(self, shared_dir: Optional[Path] = None, host_key: str = "default") -> "_HostState":
        """The host's live state: in-process by default; with ``shared_dir`` the bucket, the concurrency slots and
        the breaker live in files there (:mod:`io.shared_limiter`), shared by every process and node using that
        directory."""
        if shared_dir is None:
            return _HostState(
                buckets=[TokenBucket.per_minute(self.rpm, burst=self.burst)],
                sem=threading.BoundedSemaphore(self.max_concurrency),
                breaker=CircuitBreaker(self.breaker_threshold, self.breaker_cool_s),
                policy=self,
            )
        from .shared_limiter import FileCircuitBreaker, FileSemaphore, FileTokenBucket, safe_name
        base = Path(shared_dir) / safe_name(host_key)
        burst = self.burst if self.burst is not None else max(1.0, self.rpm)
        return _HostState(
            buckets=[FileTokenBucket(base.with_suffix(".bucket"), self.rpm / 60.0, burst)],
            sem=FileSemaphore(base, self.max_concurrency),
            breaker=FileCircuitBreaker(base.with_suffix(".breaker"), self.breaker_threshold, self.breaker_cool_s),
            policy=self,
        )


@dataclass
class _HostState:
    buckets: List[object]          # TokenBucket | FileTokenBucket (same acquire())
    sem: object                    # threading.BoundedSemaphore | FileSemaphore (acquire()/release())
    breaker: object                # CircuitBreaker | FileCircuitBreaker
    policy: HostPolicy
    # Background share: rate and concurrency caps for work inside background().
    bg_bucket: Optional[TokenBucket] = None
    bg_sem: Optional[threading.BoundedSemaphore] = None


DEFAULT_POLICY = HostPolicy()


class NetClient:
    """Threaded, polite HTTP client shared across the package."""

    def __init__(
        self,
        policies: Optional[Dict[str, HostPolicy]] = None,
        default_policy: HostPolicy = DEFAULT_POLICY,
        session: Optional[requests.Session] = None,
        user_agent: str = "eodata_fetchers/0.1 (+research; polite)",
        bg_share: float = 0.25,
        bg_reserve: int = 1,
        shared_limiter_dir: Optional[Path] = None,
        bg_yield: bool = False,
    ):
        """``shared_limiter_dir``: a directory on a filesystem every cooperating process mounts (a shared NFS path
        for several nodes, a node-local one for several processes). Every host's budget, concurrency cap and
        circuit breaker then live there (:mod:`io.shared_limiter`), so concurrent builds share one budget instead
        of each spending the whole of it; the background share (``bg_share``, ``bg_reserve``) stays per process.
        None (default): in-process state.

        ``bg_yield``: background work has no fixed share (``bg_share`` is ignored); it takes the host's own
        tokens whenever no foreground request is waiting for them. In-process limiter only."""
        if not 0 < bg_share <= 1:
            raise ValueError("bg_share must be in (0, 1]")
        if bg_yield and shared_limiter_dir:
            raise ValueError("bg_yield needs the in-process limiter (no shared_limiter_dir)")
        self.bg_share = bg_share
        self.bg_reserve = max(0, bg_reserve)
        self.bg_yield = bg_yield
        self._policies = policies or {}
        self._default_policy = default_policy
        self._shared_dir = Path(shared_limiter_dir) if shared_limiter_dir else None
        if self._shared_dir is not None:
            self._shared_dir.mkdir(parents=True, exist_ok=True)
        self._states: Dict[str, _HostState] = {}
        self._states_lock = threading.Lock()
        self._flight = SingleFlight()
        self._session = session or requests.Session()
        # NB: a fresh Session already carries a ``python-requests/x`` User-Agent,
        # so setdefault would be a no-op. Force our identifying UA (some hosts
        # block the default python-requests UA).
        self._session.headers["User-Agent"] = user_agent

    # -- host-state management -------------------------------------------- #
    def _state(self, host_key: str) -> _HostState:
        with self._states_lock:
            st = self._states.get(host_key)
            if st is None:
                pol = self._policies.get(host_key, self._default_policy)
                st = pol.build(shared_dir=self._shared_dir, host_key=host_key)
                if not self.bg_yield:
                    st.bg_bucket = TokenBucket.per_minute(
                        pol.rpm * self.bg_share,
                        burst=max(1.0, (pol.burst or pol.rpm) * self.bg_share))
                # No slot to spare (max_concurrency <= bg_reserve, a
                # single connection): background work is refused there.
                slots = pol.max_concurrency - self.bg_reserve
                st.bg_sem = threading.BoundedSemaphore(slots) if slots > 0 else None
                self._states[host_key] = st
            return st

    # -- public API -------------------------------------------------------- #
    def get_bytes(
        self,
        url: str,
        *,
        host_key: str,
        flight_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, object]] = None,
        cost: float = 1.0,
    ) -> bytes:
        """GET ``url`` politely and return the response body as bytes."""
        key = flight_key or url
        return self._flight.do(  # type: ignore[return-value]
            key,
            lambda: self._get_bytes_inner(
                url, host_key, headers, params, cost
            ),
        )

    def get_json(
        self,
        url: str,
        *,
        host_key: str,
        flight_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, object]] = None,
        cost: float = 1.0,
        max_retries: Optional[int] = None,
    ) -> object:
        """GET ``url`` politely and return the parsed JSON body.

        Single-flighted like :meth:`get_bytes` — concurrent identical searches
        (the same AOI hitting the same API from several threads) collapse
        into one call instead of each burning quota. ``max_retries`` overrides
        the host policy for this call (e.g. 0 for a probe whose failure is
        expected and handled by the caller, to avoid a retry storm).
        """
        key = flight_key or _params_key(url, params)
        return self._flight.do(
            key,
            lambda: self._request_json(url, host_key, headers, params, cost,
                                       max_retries),
        )

    def post(
        self,
        url: str,
        *,
        host_key: str,
        json: object,
        flight_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        cost: float = 1.0,
        max_retries: Optional[int] = None,
    ) -> requests.Response:
        """POST ``json`` politely; the whole response (callers read headers too).

        Same retries, rate limits, breaker and error taxonomy as :meth:`get_bytes`;
        ``max_retries`` overrides the host's (0 for a metered request that must not
        be sent twice). Single-flighted only when given a ``flight_key`` (a POST body
        is not a URL).
        """
        run = lambda: self._do_with_retries(  # noqa: E731
            url, host_key, headers, None, cost, max_retries,
            method="POST", json=json)
        return run() if flight_key is None else self._flight.do(flight_key, run)

    def single_flight(self, key: str, fn: Callable[[], object]) -> object:
        """Run ``fn`` once for concurrent callers sharing ``key``; all get its result.

        For work this client doesn't perform itself (a pystac-client search),
        which :meth:`gate` can rate-limit but not de-duplicate.
        """
        return self._flight.do(key, fn)

    @contextmanager
    def gate(self, host_key: str, cost: float = 1.0):
        """Apply a host's politeness policy to work this client doesn't perform.

        Some libraries insist on owning their own HTTP — ``pystac-client`` builds
        and POSTs its own search requests — so the bytes can't be routed through
        :meth:`get_bytes`. Wrapping the call in this gate still charges the
        host's token bucket, respects its concurrency cap, and feeds its circuit
        breaker. Our retry/backoff is missing (the library brings its own), and
        single-flight is the caller's job: see :meth:`single_flight`.

        ``NoCoverage`` and ``Misconfigured`` raised inside are not failures of
        the host (a missing asset, a bad request) and leave the breaker alone,
        just as a 404 does in :meth:`get_bytes`. ``AuthError`` counts only when
        the policy's ``auth_trips_breaker`` says so, as it does there.
        """
        st = self._state(host_key)
        if st.breaker.is_open():
            raise RateLimited(f"circuit open for host '{host_key}'")
        self._acquire(st, cost)
        self._enter(st)
        try:
            yield
        except (NoCoverage, Misconfigured):
            raise
        except AuthError:
            if st.policy.auth_trips_breaker:
                st.breaker.record_failure()
            raise
        except Exception:
            st.breaker.record_failure()
            raise
        else:
            st.breaker.record_success()
        finally:
            self._leave(st)

    # -- internals --------------------------------------------------------- #
    def _acquire(self, st: _HostState, cost: float):
        tag = _TRAFFIC.get()
        if tag is not None:
            if st.bg_sem is None:
                raise RateLimited(
                    "no background traffic on a host with "
                    f"max_concurrency={st.policy.max_concurrency}")
            # Background first: waiting here must not hold main-bucket tokens.
            if st.bg_bucket is not None:
                st.bg_bucket.acquire(cost)
            if tag.on_request is not None:
                tag.on_request()
        low = tag is not None and self.bg_yield
        for bucket in st.buckets:
            if low:
                bucket.acquire(cost, low_priority=True)
            else:
                bucket.acquire(cost)

    @staticmethod
    def _enter(st: _HostState) -> None:
        """Take a connection slot; background work first takes a bg slot."""
        if _TRAFFIC.get() is not None:
            st.bg_sem.acquire()
            try:
                st.sem.acquire()
            except BaseException:
                st.bg_sem.release()
                raise
        else:
            st.sem.acquire()

    @staticmethod
    def _leave(st: _HostState) -> None:
        st.sem.release()
        if _TRAFFIC.get() is not None:
            st.bg_sem.release()

    def _get_bytes_inner(self, url, host_key, headers, params, cost) -> bytes:
        resp = self._do_with_retries(url, host_key, headers, params, cost)
        return resp.content

    def _request_json(self, url, host_key, headers, params, cost,
                      max_retries=None) -> object:
        resp = self._do_with_retries(url, host_key, headers, params, cost,
                                     max_retries)
        return resp.json()

    def _do_with_retries(
        self, url, host_key, headers, params, cost, max_retries=None,
        *, method: str = "GET", json: object = None,
    ) -> requests.Response:
        st = self._state(host_key)
        pol = st.policy
        mr = pol.max_retries if max_retries is None else max_retries
        if st.breaker.is_open():
            raise RateLimited(f"circuit open for host '{host_key}'")

        attempt = 0
        while True:
            attempt += 1
            if attempt > 1 and st.breaker.is_open():
                raise RateLimited(f"circuit open for host '{host_key}'")
            self._acquire(st, cost)
            self._enter(st)
            try:
                if method == "POST":
                    resp = self._session.post(
                        url, headers=headers, params=params, json=json, timeout=pol.timeout_s
                    )
                else:
                    resp = self._session.get(
                        url, headers=headers, params=params, timeout=pol.timeout_s
                    )
            except requests.RequestException as exc:
                if attempt > mr:
                    st.breaker.record_failure()
                    raise TransientNetwork(f"{url}: {exc}") from exc
                self._sleep_backoff(pol, attempt)
                continue
            finally:
                # finally, not the except/else arms: an unexpected exception
                # here would otherwise strand a permit and shrink the host's
                # effective concurrency for the life of the process.
                self._leave(st)

            status = resp.status_code
            if 200 <= status < 300:
                st.breaker.record_success()
                return resp
            if status in (429, 503):
                retry_after = _parse_retry_after(resp)
                too_long = (retry_after is not None
                            and retry_after > pol.retry_after_max_s)
                if too_long or attempt > mr:
                    # Don't park a worker for the server's requested cooldown --
                    # open the breaker for it so later requests fail fast, and
                    # let the caller's priority chain move on.
                    st.breaker.record_failure(cool_s=retry_after)
                    raise RateLimited(f"{url}: HTTP {status}", retry_after=retry_after)
                self._sleep_rate_limited(pol, attempt, retry_after)
                continue
            if status in (401, 403):
                if pol.auth_trips_breaker:
                    st.breaker.record_failure()
                raise AuthError(f"{url}: HTTP {status}")
            if 500 <= status < 600:
                if attempt > mr:
                    st.breaker.record_failure()
                    raise TransientNetwork(f"{url}: HTTP {status}")
                self._sleep_backoff(pol, attempt)
                continue
            if status in (408, 425):    # request timeout / too early: retryable
                if attempt > mr:
                    st.breaker.record_failure()
                    raise TransientNetwork(f"{url}: HTTP {status}")
                self._sleep_backoff(pol, attempt)
                continue
            # Remaining 4xx are not retryable, but they must still land inside
            # the error taxonomy: a raw requests.HTTPError would escape the
            # pipeline's fail-over and kill the whole request. 404/410 is the
            # common one (a WMTS layer that doesn't serve this date/area), and
            # it means "not here", not "broken" -- so the breaker is left alone.
            if status in (404, 410) or status in pol.nocoverage_statuses:
                raise NoCoverage(f"{url}: HTTP {status}")
            if 400 <= status < 500:
                raise Misconfigured(f"{url}: HTTP {status}")
            raise TransientNetwork(f"{url}: unexpected HTTP {status}")

    def _sleep_backoff(self, pol: HostPolicy, attempt: int) -> None:
        delay = min(pol.backoff_max_s, pol.backoff_base_s * (2 ** (attempt - 1)))
        delay += random.uniform(0, pol.backoff_base_s)  # jitter
        logger.debug(f"backoff {delay:.2f}s (attempt {attempt})")
        time.sleep(delay)

    def _sleep_rate_limited(
        self, pol: HostPolicy, attempt: int, retry_after: Optional[float]
    ) -> None:
        if retry_after is not None:
            # Callers past retry_after_max_s never reach here (they fail over),
            # so this sleep is bounded by construction.
            time.sleep(min(retry_after, pol.retry_after_max_s)
                       + random.uniform(0, 0.25))
        else:
            self._sleep_backoff(pol, attempt)


def _params_key(url: str, params: Optional[Dict[str, object]]) -> str:
    """Single-flight key covering the query string, not just the path."""
    if not params:
        return url
    body = json.dumps({k: str(v) for k, v in params.items()}, sort_keys=True)
    return f"{url}?{hashlib.sha256(body.encode()).hexdigest()[:16]}"


def _parse_retry_after(resp: requests.Response) -> Optional[float]:
    val = resp.headers.get("Retry-After")
    if not val:
        return None
    try:
        return float(val)  # seconds form
    except ValueError:
        # HTTP-date form
        try:
            from email.utils import parsedate_to_datetime

            dt = parsedate_to_datetime(val)
            import datetime as _d

            return max(0.0, (dt - _d.datetime.now(dt.tzinfo)).total_seconds())
        except Exception:
            return None
