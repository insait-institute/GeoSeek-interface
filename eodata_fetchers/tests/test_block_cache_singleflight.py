"""Concurrent block-cache reads of the same cell are fetched once."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from eodata_fetchers.cache.block_cache import BlockCache, BlockCachePolicy
from eodata_fetchers.cache.store import CacheStore

CELL = 100
ASSET = np.arange(400 * 400, dtype=np.uint16).reshape(400, 400)


@pytest.fixture
def bc(tmp_path):
    return BlockCache(CacheStore(tmp_path / "c"), BlockCachePolicy(cell_px=CELL))


class GatedFetch:
    """fetch_fn that records windows and can block until released."""

    def __init__(self, fail_first=False):
        self.windows = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.fail_first = fail_first
        self._lock = threading.Lock()

    def __call__(self, w):
        with self._lock:
            self.windows.append(w)
            first = len(self.windows) == 1
        if first:
            self.started.set()
            assert self.release.wait(5)
            if self.fail_first:
                raise RuntimeError("leader failed")
        c, r, ww, hh = w
        return ASSET[r:r + hh, c:c + ww].copy()


def _cells_fetched(windows):
    out = []
    for c, r, ww, hh in windows:
        out += [(cx, cy) for cy in range(r // CELL, (r + hh - 1) // CELL + 1)
                for cx in range(c // CELL, (c + ww - 1) // CELL + 1)]
    return out


def _read(bc, win, fetch, out, stats=None):
    try:
        out.append(bc.read_window("a", "b", 1, win, fetch, asset_size=(400, 400),
                                  stats=stats))
    except Exception as e:  # noqa: BLE001
        out.append(e)


def test_overlapping_concurrent_reads_fetch_each_cell_once(bc):
    fetch = GatedFetch()
    out_a, out_b, stats_b = [], [], {}
    win_a = (0, 0, 200, 100)          # cells (0,0), (1,0)
    win_b = (100, 0, 200, 100)        # cells (1,0), (2,0)
    ta = threading.Thread(target=_read, args=(bc, win_a, fetch, out_a))
    ta.start()
    assert fetch.started.wait(5)      # A holds (0,0), (1,0)
    tb = threading.Thread(target=_read, args=(bc, win_b, fetch, out_b, stats_b))
    tb.start()
    tb.join(0.3)                      # B fetches (2,0) only, then waits on (1,0)
    fetch.release.set()
    ta.join(5)
    tb.join(5)

    cells = _cells_fetched(fetch.windows)
    assert sorted(cells) == [(0, 0), (1, 0), (2, 0)]          # no duplicate
    np.testing.assert_array_equal(out_a[0], ASSET[0:100, 0:200])
    np.testing.assert_array_equal(out_b[0], ASSET[0:100, 100:300])
    assert stats_b["deduped"] == 1 and stats_b["misses"] == 1 and stats_b["hits"] == 1
    assert not bc._inflight


def test_waiter_fetches_itself_when_the_leader_fails(bc):
    fetch = GatedFetch(fail_first=True)
    out_a, out_b = [], []
    win = (0, 0, 100, 100)
    ta = threading.Thread(target=_read, args=(bc, win, fetch, out_a))
    ta.start()
    assert fetch.started.wait(5)
    tb = threading.Thread(target=_read, args=(bc, win, fetch, out_b))
    tb.start()
    tb.join(0.2)
    fetch.release.set()
    ta.join(5)
    tb.join(5)

    assert isinstance(out_a[0], RuntimeError)
    np.testing.assert_array_equal(out_b[0], ASSET[0:100, 0:100])
    assert len(fetch.windows) == 2
    assert not bc._inflight          # the failed claim was released


def test_sequential_reads_are_unchanged(bc):
    fetch = GatedFetch()
    fetch.release.set()
    stats = {}
    bc.read_window("a", "b", 1, (0, 0, 200, 200), fetch, asset_size=(400, 400), stats=stats)
    bc.read_window("a", "b", 1, (0, 0, 200, 200), fetch, asset_size=(400, 400), stats=stats)
    assert len(fetch.windows) == 1
    assert stats == {"hits": 4, "misses": 4, "bytes_fetched": 200 * 200 * 2}


def test_foreground_reads_past_a_stalled_background_claim(tmp_path):
    # A foreground read must not wait without limit on a cell a background
    # prefetch has claimed: that thread may sit behind the bg rate limit.
    import time

    from eodata_fetchers.io.net import background

    bc = BlockCache(CacheStore(tmp_path / "c"),
                    BlockCachePolicy(cell_px=CELL, background_wait_s=0.2))
    fetch = GatedFetch()
    out_bg, out_fg = [], []

    def bg_read():
        with background():
            _read(bc, (0, 0, 100, 100), fetch, out_bg)

    tb = threading.Thread(target=bg_read)
    tb.start()
    assert fetch.started.wait(5)                     # background holds (0,0), stalled
    t = time.monotonic()
    _read(bc, (0, 0, 100, 100), fetch, out_fg)
    assert time.monotonic() - t < 2
    np.testing.assert_array_equal(out_fg[0], ASSET[0:100, 0:100])
    fetch.release.set()
    tb.join(5)
    np.testing.assert_array_equal(out_bg[0], ASSET[0:100, 0:100])
    assert not bc._inflight


def test_waiters_of_a_failed_fetch_refetch_once(bc):
    # The waiters of a failed fetch must not each refetch the cell.
    fetch = GatedFetch(fail_first=True)
    outs = [[] for _ in range(4)]
    win = (0, 0, 100, 100)
    ta = threading.Thread(target=_read, args=(bc, win, fetch, outs[0]))
    ta.start()
    assert fetch.started.wait(5)
    waiters = [threading.Thread(target=_read, args=(bc, win, fetch, o)) for o in outs[1:]]
    for t in waiters:
        t.start()
    for t in waiters:
        t.join(0.2)
    fetch.release.set()
    for t in [ta, *waiters]:
        t.join(5)
    assert isinstance(outs[0][0], RuntimeError)
    for o in outs[1:]:
        np.testing.assert_array_equal(o[0], ASSET[0:100, 0:100])
    assert len(fetch.windows) == 2                   # the failed one, then one refetch
    assert not bc._inflight


def test_claim_rechecks_the_store(bc):
    # A cell stored between the caller's first look and its claim is not refetched.
    fetch = GatedFetch()
    fetch.release.set()
    bc.read_window("a", "b", 1, (0, 0, 100, 100), fetch, asset_size=(400, 400))
    stats = {}
    bc._obtain(bc._scope("a", "b", 1), [(0, 0)], fetch, (400, 400), {}, stats)
    assert len(fetch.windows) == 1
    assert stats == {"hits": 1, "misses": 0}
