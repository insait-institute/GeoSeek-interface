"""The CPU budget and the shared worker pools.

Leaf work that releases the GIL (decompressing cache cells, GDAL reads) runs on
small persistent pools: persistent so their threads keep their SQLite
connections, and sized to the CPUs this process may use (a job's CPU
allocation), at most 8. A pool is never shared by a task and the tasks it
submits, so one pool can't wait on itself: bands go to ``pool("bands")``, their
cells to ``pool("cells")``, and cell tasks submit nothing.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Tuple

_lock = threading.Lock()
_pools: Dict[str, Tuple[int, ThreadPoolExecutor]] = {}


def cpu_threads(cap: int = 8) -> int:
    """The CPUs this process may use (its affinity, so the job's CPU allocation), at most ``cap``."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:          # not on Linux
        n = os.cpu_count() or 1
    return max(1, min(cap, n))


def pool(name: str) -> ThreadPoolExecutor:
    """The process's pool ``name``, created on first use.

    Keyed on the pid as well: a forked child (a DataLoader worker) inherits the
    executor but none of its threads, and would queue work no thread ever runs.
    """
    pid = os.getpid()
    with _lock:
        hit = _pools.get(name)
        if hit is None or hit[0] != pid:
            hit = _pools[name] = (pid, ThreadPoolExecutor(cpu_threads(), thread_name_prefix=f"eodata-{name}"))
        return hit[1]
