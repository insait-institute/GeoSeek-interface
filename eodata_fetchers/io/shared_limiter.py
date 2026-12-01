"""Cross-process, cross-node politeness state on a shared filesystem.

The in-memory limiter of :mod:`io.net` (token bucket, concurrency semaphore, circuit breaker) lives in one process.
Several builds fetching at once -- separate jobs, possibly on different nodes -- would each spend a host's
whole budget. These three classes keep the same state in small files under one directory on a filesystem every
build mounts, so the budget is shared by everything that points at that directory:

* :class:`FileTokenBucket`   ``<dir>/<host>.bucket``   "tokens last_refill" under a POSIX byte-range lock
* :class:`FileSemaphore`     ``<dir>/<host>.slot<i>``   one lock file per concurrency slot; a slot is held exactly
                             while its lock is held, so the kernel (or the NFS server) frees it when the holder dies
* :class:`FileCircuitBreaker` ``<dir>/<host>.breaker``  "failures open_until": a 429 seen by one build pauses all

Locks are ``fcntl.lockf`` (POSIX): on NFS they go through the network lock manager, which is what makes them hold
across nodes (verified on NFSv3: a lock taken on a compute node blocks the login node). Taking a POSIX lock also
invalidates the client's cached pages for the file and releasing it flushes them, so lock -> read -> write -> unlock
is coherent despite the mount's attribute cache. Two NFS weaknesses are handled explicitly:

* a lock held by a node that died hard stays until that node reboots (NFSv3). Every lock wait is therefore bounded:
  a bucket or breaker lock not obtained within ``lock_timeout_s`` falls back to the process's own in-memory copy
  (logged once per host); a slot wait longer than ``slot_timeout_s`` proceeds without a slot (logged).
* node clocks may differ by a little. The bucket clamps the elapsed time it credits to the bucket's own fill time,
  so a skew can at most grant one extra burst, never a runaway.

POSIX locks are owned by the PROCESS, not the thread: a second thread "locking" the same file succeeds at once, and
closing any descriptor of the file drops the process's lock. So inside a process the threads are serialised on a
per-path mutex before the file lock is touched, and the semaphore remembers which slots this process holds so no
thread opens a slot file a sibling thread is holding.

Nothing here is imported unless :class:`io.net.NetClient` is given ``shared_limiter_dir``; without it the in-memory
limiter is used.
"""
from __future__ import annotations

import errno
import fcntl
import os
import random
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

from loguru import logger

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_name(host_key: str) -> str:
    return _SAFE.sub("_", host_key) or "default"


class LockTimeout(OSError):
    """The shared lock could not be taken within the allowed time."""


_PROC_LOCKS: dict = {}
_PROC_LOCKS_GUARD = threading.Lock()


def _proc_lock(path: Path) -> threading.Lock:
    """The in-process mutex for a lock file (POSIX locks do not separate the threads of one process)."""
    key = str(path)
    with _PROC_LOCKS_GUARD:
        lk = _PROC_LOCKS.get(key)
        if lk is None:
            lk = _PROC_LOCKS[key] = threading.Lock()
        return lk


@contextmanager
def locked_file(path: Path, timeout_s: float, poll_s: float = 0.01) -> Iterator[int]:
    """Exclusive POSIX lock on ``path`` (created if missing) for the duration of the block; yields the fd.

    Non-blocking attempts are polled so that a lock orphaned by a dead NFS client cannot hang the caller forever:
    after ``timeout_s`` :class:`LockTimeout` is raised and the caller falls back.
    """
    deadline = time.monotonic() + timeout_s
    mutex = _proc_lock(path)
    if not mutex.acquire(timeout=timeout_s):
        raise LockTimeout(f"in-process lock on {path} not obtained within {timeout_s:g}s")
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    except BaseException:
        mutex.release()
        raise
    try:
        while True:
            try:
                fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as ex:
                if ex.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                if time.monotonic() >= deadline:
                    raise LockTimeout(f"lock on {path} not obtained within {timeout_s:g}s") from ex
                time.sleep(poll_s + random.random() * poll_s)
        try:
            yield fd
        finally:
            try:
                fcntl.lockf(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)
        mutex.release()


def _read_numbers(fd: int, n: int) -> Optional[List[float]]:
    try:
        raw = os.pread(fd, 256, 0).decode("ascii", "replace").split()
        vals = [float(x) for x in raw[:n]]
        return vals if len(vals) == n else None
    except (ValueError, OSError):
        return None


def _write_numbers(fd: int, vals: List[float]) -> None:
    data = (" ".join(f"{v:.6f}" for v in vals) + "\n").encode("ascii")
    os.ftruncate(fd, 0)
    os.pwrite(fd, data, 0)


class FileTokenBucket:
    """A token bucket whose level lives in a shared file. Same interface as :class:`io.net.TokenBucket`."""

    def __init__(self, path: Path, rate_per_sec: float, burst: float, lock_timeout_s: float = 30.0):
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self.path = Path(path)
        self.rate = rate_per_sec
        self.capacity = max(1.0, float(burst))
        self.lock_timeout_s = lock_timeout_s
        self._fallback = None            # the in-memory bucket used when the shared lock is unavailable
        self._warned = False

    def _in_memory(self):
        if self._fallback is None:
            from .net import TokenBucket   # noqa: WPS433 - local import avoids the circular import at module load
            self._fallback = TokenBucket(self.rate, self.capacity)
        return self._fallback

    def _take(self, cost: float) -> float:
        """Under the lock: refill, then take ``cost`` (return 0) or return the seconds to wait."""
        with locked_file(self.path, self.lock_timeout_s) as fd:
            now = time.time()
            st = _read_numbers(fd, 2)
            tokens, last = (self.capacity, now) if st is None else (st[0], st[1])
            elapsed = min(max(now - last, 0.0), self.capacity / self.rate)   # clock skew between nodes is clamped
            tokens = min(self.capacity, tokens + elapsed * self.rate)
            if tokens >= cost:
                _write_numbers(fd, [tokens - cost, now])
                return 0.0
            _write_numbers(fd, [tokens, now])
            return (cost - tokens) / self.rate

    def acquire(self, cost: float = 1.0, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                wait = self._take(cost)
            except LockTimeout as ex:
                if not self._warned:
                    logger.warning("shared limiter: {}; this process falls back to its own bucket", ex)
                    self._warned = True
                return self._in_memory().acquire(cost, timeout)
            if wait <= 0:
                return True
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                wait = min(wait, remaining)
            time.sleep(wait + random.random() * 0.02)       # jitter: processes that woke together do not re-collide


class FileSemaphore:
    """``max_n`` concurrency slots shared through lock files; acquire()/release() per thread like a BoundedSemaphore."""

    def __init__(self, prefix: Path, max_n: int, slot_timeout_s: float = 180.0, poll_s: float = 0.05):
        self.prefix = Path(prefix)
        self.max_n = max(1, int(max_n))
        self.slot_timeout_s = slot_timeout_s
        self.poll_s = poll_s
        self._held = threading.local()
        self._mine: set = set()                              # slots this process holds (any thread)
        self._mine_lock = threading.Lock()

    def _stack(self) -> List[Optional[int]]:
        if not hasattr(self._held, "fds"):
            self._held.fds = []
        return self._held.fds

    def acquire(self) -> None:
        deadline = time.monotonic() + self.slot_timeout_s
        order = list(range(self.max_n))
        random.shuffle(order)                                # spread arrivals over the slots
        while True:
            for i in order:
                with self._mine_lock:                        # never open a slot file a sibling thread holds: closing
                    if i in self._mine:                      # any fd of it would drop this process's lock
                        continue
                    self._mine.add(i)
                fd = os.open(f"{self.prefix}.slot{i}", os.O_RDWR | os.O_CREAT, 0o664)
                try:
                    fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as ex:
                    os.close(fd)
                    with self._mine_lock:
                        self._mine.discard(i)
                    if ex.errno in (errno.EAGAIN, errno.EACCES):
                        continue
                    raise
                self._stack().append((fd, i))
                return
            if time.monotonic() >= deadline:
                logger.warning("shared limiter: no free slot for {} within {:g}s (an orphaned lock?); proceeding without one",
                               self.prefix.name, self.slot_timeout_s)
                self._stack().append((None, None))
                return
            time.sleep(self.poll_s + random.random() * self.poll_s)

    def release(self) -> None:
        stack = self._stack()
        fd, i = stack.pop() if stack else (None, None)
        if fd is not None:
            try:
                fcntl.lockf(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
                with self._mine_lock:
                    self._mine.discard(i)


class FileCircuitBreaker:
    """Failure count and open-until time in a shared file; same interface as :class:`io.net.CircuitBreaker`."""

    def __init__(self, path: Path, threshold: int = 3, cool_s: float = 60.0, lock_timeout_s: float = 30.0):
        self.path = Path(path)
        self.threshold = threshold
        self.cool_s = cool_s
        self.lock_timeout_s = lock_timeout_s
        self._fallback = None
        self._warned = False

    def _in_memory(self):
        if self._fallback is None:
            from .net import CircuitBreaker   # noqa: WPS433
            self._fallback = CircuitBreaker(self.threshold, self.cool_s)
        return self._fallback

    def _warn(self, ex: Exception) -> None:
        if not self._warned:
            logger.warning("shared limiter: {}; this process falls back to its own breaker", ex)
            self._warned = True

    def is_open(self) -> bool:
        try:
            with locked_file(self.path, self.lock_timeout_s) as fd:
                st = _read_numbers(fd, 2)
                failures, open_until = (0.0, 0.0) if st is None else (st[0], st[1])
                if open_until and time.time() < open_until:
                    return True
                if open_until:                                 # cooled off -> half-open: reset
                    _write_numbers(fd, [0.0, 0.0])
                return False
        except LockTimeout as ex:
            self._warn(ex)
            return self._in_memory().is_open()

    def record_success(self) -> None:
        try:
            with locked_file(self.path, self.lock_timeout_s) as fd:
                _write_numbers(fd, [0.0, 0.0])
        except LockTimeout as ex:
            self._warn(ex)
            self._in_memory().record_success()

    def record_failure(self, cool_s: Optional[float] = None) -> None:
        try:
            with locked_file(self.path, self.lock_timeout_s) as fd:
                st = _read_numbers(fd, 2)
                failures, open_until = (0.0, 0.0) if st is None else (st[0], st[1])
                failures += 1
                if failures >= self.threshold:
                    open_until = time.time() + (cool_s if cool_s is not None else self.cool_s)
                _write_numbers(fd, [failures, open_until])
        except LockTimeout as ex:
            self._warn(ex)
            self._in_memory().record_failure(cool_s)
