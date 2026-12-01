"""Tests for the cache layer: store, block cache, and simple caches."""
from __future__ import annotations

import numpy as np
import pytest

from eodata_fetchers.cache.block_cache import BlockCache, BlockCachePolicy
from eodata_fetchers.cache.simple_caches import MetaCache, TileCache
from eodata_fetchers.cache.store import CacheStore


@pytest.fixture
def store(tmp_path):
    return CacheStore(tmp_path / "cache")


# --------------------------------------------------------------------------- #
# CacheStore
# --------------------------------------------------------------------------- #
def test_store_put_get_roundtrip(store):
    store.put("ns", "k1", b"hello", meta={"a": 1})
    assert store.get("ns", "k1") == b"hello"
    assert store.get_meta("ns", "k1") == {"a": 1}
    assert store.has("ns", "k1")


def test_store_miss(store):
    assert store.get("ns", "nope") is None
    assert not store.has("ns", "nope")


def test_store_overwrite(store):
    store.put("ns", "k", b"v1")
    store.put("ns", "k", b"v2")
    assert store.get("ns", "k") == b"v2"


def test_store_delete(store):
    store.put("ns", "k", b"v")
    store.delete("ns", "k")
    assert store.get("ns", "k") is None


def test_store_ttl_expiry(tmp_path, monkeypatch):
    from eodata_fetchers.cache import store as store_mod

    t = [1000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    st = CacheStore(tmp_path / "c")
    st.put("ns", "k", b"v", ttl=10)
    assert st.get("ns", "k") == b"v"
    t[0] += 11
    assert st.get("ns", "k") is None    # expired


def test_store_namespaces_isolated(store):
    store.put("a", "k", b"1")
    store.put("b", "k", b"2")
    assert store.get("a", "k") == b"1"
    assert store.get("b", "k") == b"2"


def test_store_gc_evicts_lru(tmp_path, monkeypatch):
    from eodata_fetchers.cache import store as store_mod

    t = [1000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    st = CacheStore(tmp_path / "c", max_bytes=250)
    # steps past _ACCESS_INTERVAL: a hit bumps last_access at most once a minute
    st.put("ns", "old", b"x" * 100); t[0] += 100
    st.put("ns", "mid", b"y" * 100); t[0] += 100
    # access "old" so "mid" becomes the LRU
    _ = st.get("ns", "old"); t[0] += 100
    st.put("ns", "new", b"z" * 100)   # total 300 > 250 -> evict LRU ("mid")
    assert st.get("ns", "mid") is None
    assert st.get("ns", "old") == b"x" * 100
    assert st.get("ns", "new") == b"z" * 100


# --------------------------------------------------------------------------- #
# BlockCache
# --------------------------------------------------------------------------- #
def make_asset(w=1000, h=800, bands=3):
    """A synthetic asset whose pixel value encodes its coordinates."""
    rng = np.arange(w * h).reshape(h, w).astype(np.int32)
    return np.stack([rng + b * 1_000_000 for b in range(bands)], axis=0)


def test_block_cache_returns_correct_pixels(store):
    asset = make_asset()
    bc = BlockCache(store, BlockCachePolicy(cell_px=256))

    def fetch(win):
        c, r, w, h = win
        return asset[:, r: r + h, c: c + w]

    win = (100, 50, 300, 200)
    out = bc.read_window("A", "rgb", 0, win, fetch, asset_size=(1000, 800))
    expected = asset[:, 50:250, 100:400]
    assert out.shape == expected.shape
    np.testing.assert_array_equal(out, expected)


def test_block_cache_second_read_is_cache_hit(store):
    asset = make_asset()
    bc = BlockCache(store, BlockCachePolicy(cell_px=256))
    calls = {"n": 0}

    def fetch(win):
        calls["n"] += 1
        c, r, w, h = win
        return asset[:, r: r + h, c: c + w]

    win = (100, 50, 300, 200)
    stats1: dict = {}
    bc.read_window("A", "rgb", 0, win, fetch, asset_size=(1000, 800), stats=stats1)
    n_after_first = calls["n"]
    assert n_after_first >= 1
    assert stats1["misses"] > 0 and stats1["hits"] == 0

    stats2: dict = {}
    out = bc.read_window("A", "rgb", 0, win, fetch, asset_size=(1000, 800), stats=stats2)
    assert calls["n"] == n_after_first          # no new fetches
    assert stats2["hits"] > 0 and stats2["misses"] == 0
    np.testing.assert_array_equal(out, asset[:, 50:250, 100:400])


def test_block_cache_batches_missing_cells_in_one_read(store):
    asset = make_asset()
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))
    windows_read = []

    def fetch(win):
        windows_read.append(win)
        c, r, w, h = win
        return asset[:, r: r + h, c: c + w]

    # a window spanning several cells -> should be a SINGLE batched fetch
    win = (50, 50, 300, 300)
    bc.read_window("A", "rgb", 0, win, fetch, asset_size=(1000, 800))
    assert len(windows_read) == 1               # one padded read, not per-cell


def test_block_cache_overlapping_window_reuses_cells(store):
    asset = make_asset()
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))

    def fetch(win):
        c, r, w, h = win
        return asset[:, r: r + h, c: c + w]

    # first window caches cells (0,0),(1,0),(0,1),(1,1)
    bc.read_window("A", "rgb", 0, (0, 0, 200, 200), fetch, asset_size=(1000, 800))
    # overlapping window covers cells (1,1),(2,1),(1,2),(2,2); (1,1) is a cache hit
    stats: dict = {}
    out = bc.read_window(
        "A", "rgb", 0, (100, 100, 200, 200), fetch, asset_size=(1000, 800), stats=stats
    )
    assert stats["hits"] >= 1            # cell (1,1) reused from cache
    assert stats["misses"] == 3          # only the three new cells were fetched
    np.testing.assert_array_equal(out, asset[:, 100:300, 100:300])


def test_block_cache_disjoint_second_read_saves_bytes(store):
    # When cached cells are NOT inside the missing bbox, reuse cuts bytes read.
    asset = make_asset()
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))
    fetched = {"n": 0}

    def fetch(win):
        c, r, w, h = win
        a = asset[:, r: r + h, c: c + w]
        fetched["n"] += a.nbytes
        return a

    bc.read_window("A", "rgb", 0, (0, 0, 100, 100), fetch, asset_size=(1000, 800))
    one_cell = fetched["n"]
    # window needs cells (0,0)cached + (1,0); missing bbox is just cell (1,0)
    bc.read_window("A", "rgb", 0, (50, 0, 150, 100), fetch, asset_size=(1000, 800))
    assert fetched["n"] == 2 * one_cell   # only the single missing cell was read


def test_block_cache_handles_edge_cells(store):
    asset = make_asset(w=250, h=250)
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))

    def fetch(win):
        c, r, w, h = win
        return asset[:, r: r + h, c: c + w]

    # window running to the asset edge (asset is 250x250, cells are 100px)
    win = (150, 150, 100, 100)
    out = bc.read_window("A", "rgb", 0, win, fetch, asset_size=(250, 250))
    assert out.shape == (3, 100, 100)
    # only the valid 100x100 region overlaps real data at (150:250,150:250)
    np.testing.assert_array_equal(out[:, :100, :100], asset[:, 150:250, 150:250])


@pytest.mark.parametrize("fill", [-32768.0, float("nan")])
def test_block_cache_fills_past_asset_edge_with_nodata(store, fill):
    """Pixels the asset does not cover must get ``fill``, never a silent zero.

    The right/bottom edge is the interesting case: there the batched read is
    clipped to ``asset_size``, so the reader's own boundless fill never reaches
    those pixels and ``_assemble`` has to synthesize them.
    """
    real = 1234.0
    asset = np.full((1, 250, 250), real, dtype=np.float32)
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))

    def fetch(win):
        c, r, w, h = win
        out = np.full((1, h, w), fill, dtype=np.float32)
        r0, c0 = max(0, -r), max(0, -c)
        rs, cs = max(0, r), max(0, c)
        re_, ce = min(250, r + h), min(250, c + w)
        if re_ > rs and ce > cs:
            out[:, r0: r0 + (re_ - rs), c0: c0 + (ce - cs)] = asset[:, rs:re_, cs:ce]
        return out

    # runs 50 px past the right and bottom edges of the 250x250 asset
    out = bc.read_window("A", "b", 0, (200, 200, 100, 100), fetch,
                         asset_size=(250, 250), fill=fill)
    covered, beyond = out[:, :50, :50], out[:, 50:, 50:]
    np.testing.assert_array_equal(covered, real)
    if np.isnan(fill):
        assert np.isnan(beyond).all()
    else:
        np.testing.assert_array_equal(beyond, fill)
    assert not (beyond == 0).any()


def test_block_cache_fill_ignored_when_dtype_cannot_hold_it(store):
    """A sentinel that would wrap into a plausible pixel falls back to zero."""
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))

    def fetch(win):
        c, r, w, h = win
        return np.full((h, w), 7, dtype=np.uint16)

    out = bc.read_window("A", "b", 0, (200, 200, 100, 100), fetch,
                         asset_size=(250, 250), fill=-32768.0)
    assert out.dtype == np.uint16
    assert out[50:, 50:].max() == 0        # not 32768 (the wrapped value)


# --------------------------------------------------------------------------- #
# Simple caches
# --------------------------------------------------------------------------- #
def test_tile_cache(store):
    tc = TileCache(store)
    assert tc.get("modis", 5, 1, 2, "2024-01-01") is None
    tc.put("modis", 5, 1, 2, b"png", time="2024-01-01")
    assert tc.get("modis", 5, 1, 2, "2024-01-01") == b"png"


def test_meta_cache(store):
    mc = MetaCache(store)
    recs = [{"id": "s1"}, {"id": "s2"}]
    mc.put("query-key", recs)
    assert mc.get("query-key") == recs
    assert mc.get("absent") is None


# --------------------------------------------------------------------------- #
# Store hardening
# --------------------------------------------------------------------------- #
def test_concurrent_writers_of_one_key_do_not_corrupt_it(tmp_path):
    """A shared temp filename would let two writers interleave bytes before rename."""
    import threading

    st = CacheStore(tmp_path / "c")
    payloads = [bytes([i]) * 40_000 for i in range(1, 9)]
    errors = []

    def w(data):
        try:
            for _ in range(5):
                st.put("ns", "same-key", data)
        except Exception as e:      # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=w, args=(d,)) for d in payloads]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)

    assert not errors
    got = st.get("ns", "same-key")
    assert got in payloads, "value is a torn mix of two writers' bytes"
    assert len(list((tmp_path / "c" / "blobs").rglob("*.tmp"))) == 0


def test_gc_keeps_the_store_bounded_without_scanning_on_every_put(tmp_path):
    st = CacheStore(tmp_path / "c", max_bytes=200_000)
    scans = []
    real_total = st.total_bytes
    st.total_bytes = lambda: (scans.append(1), real_total())[1]

    blob = b"x" * 10_000
    for i in range(60):                      # 600 KB into a 200 KB budget
        st.put("ns", f"k{i}", blob)

    assert st.total_bytes() <= 200_000 * 1.2   # bounded, allowing the GC hysteresis
    assert len(scans) < 60, "should not re-total the table on every put"


def test_gc_evicts_in_least_recently_used_order(tmp_path, monkeypatch):
    from eodata_fetchers.cache import store as store_mod

    t = [1000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    st = CacheStore(tmp_path / "c", max_bytes=30_000)
    for i in range(3):
        t[0] += 100                           # past _ACCESS_INTERVAL
        st.put("ns", f"k{i}", b"y" * 10_000)
    t[0] += 100
    st.get("ns", "k0")                        # k0 is now the most recent access
    t[0] += 100
    st.put("ns", "k3", b"y" * 10_000)
    st.gc()

    assert st.get("ns", "k0") is not None     # touched, so survives
    assert st.get("ns", "k1") is None         # oldest access, evicted


def test_degenerate_window_raises_a_typed_error(store):
    from eodata_fetchers.core.errors import Misconfigured

    bc = BlockCache(store, BlockCachePolicy(cell_px=64))
    with pytest.raises(Misconfigured):
        bc.read_window("A", "b", 0, (0, 0, 0, 0), lambda w: None)


# --------------------------------------------------------------------------- #
# MetaCache.get_or_fetch
# --------------------------------------------------------------------------- #
def test_get_or_fetch_caches_and_reports_where_the_value_came_from(tmp_path):
    from eodata_fetchers.cache.simple_caches import MetaCache

    mc = MetaCache(CacheStore(tmp_path / "c"))
    calls = []
    fetch = lambda: calls.append(1) or [{"a": 1}]     # noqa: E731
    assert mc.get_or_fetch("k", fetch, ttl=60) == ([{"a": 1}], False)
    assert mc.get_or_fetch("k", fetch, ttl=60) == ([{"a": 1}], True)
    assert calls == [1]
    # a ttl computed from the value; <= 0 means "don't store"
    assert mc.get_or_fetch("z", fetch, ttl=lambda v: 0.0) == ([{"a": 1}], False)
    assert mc.get("z") is None
    # encode for the cache, decode on a hit
    v, hit = mc.get_or_fetch("e", lambda: {3, 1, 2}, encode=sorted, decode=set)
    assert (v, hit) == ({1, 2, 3}, False) and mc.get("e") == [1, 2, 3]
    assert mc.get_or_fetch("e", lambda: None, encode=sorted, decode=set) == ({1, 2, 3}, True)


def test_get_or_fetch_runs_one_fetch_for_concurrent_callers(tmp_path):
    import threading

    from eodata_fetchers.cache.simple_caches import MetaCache
    from eodata_fetchers.io.net import NetClient

    mc = MetaCache(CacheStore(tmp_path / "c"))
    gate, calls = threading.Event(), []

    def walk():                       # a multi-request fetch
        calls.append(1)
        gate.wait(5)
        return [1, 2, 3]

    out, net = [], NetClient()
    threads = [threading.Thread(target=lambda: out.append(mc.get_or_fetch("w", walk, net=net)[0]))
               for _ in range(4)]
    for t in threads:
        t.start()
    while not calls:
        pass
    gate.set()
    for t in threads:
        t.join(5)
    assert calls == [1] and out == [[1, 2, 3]] * 4


# --------------------------------------------------------------------------- #
# Compressed cells
# --------------------------------------------------------------------------- #
def _raw_npy(arr):
    import io
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int32", "float32", "float64"])
def test_cells_are_stored_compressed_and_round_trip(dtype):
    from eodata_fetchers.cache.block_cache import _deserialize, _serialize, is_compressed

    arr = np.zeros((2, 300, 257), dtype=dtype)
    arr[:, 100:200, 50:150] = np.arange(100 * 100).reshape(100, 100).astype(dtype)
    data = _serialize(arr)
    assert is_compressed(data)
    assert len(data) < len(_raw_npy(arr)) / 3
    out = _deserialize(data)
    assert out.dtype == arr.dtype and out.shape == arr.shape
    np.testing.assert_array_equal(out, arr)


def test_raw_npy_cells_from_older_versions_are_still_read(store):
    """Uncompressed blobs are plain .npy and must stay readable."""
    asset = make_asset(w=200, h=200, bands=1)
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))
    key = bc._scope("A", "b", 0).key(0, 0)
    store.put("block", key, _raw_npy(np.ascontiguousarray(asset[:, :100, :100])))

    def fetch(win):     # pragma: no cover - cell (0,0) must come from the cache
        raise AssertionError(f"unexpected fetch {win}")

    out = bc.read_window("A", "b", 0, (0, 0, 100, 100), fetch, asset_size=(200, 200))
    np.testing.assert_array_equal(out, asset[:, :100, :100])


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_a_cell_decodes_into_a_view_of_one_buffer(order, version):
    """Decoded straight into one buffer the array views (no bytes + np.load copies),
    for either memory order and .npy header version."""
    import io

    from eodata_fetchers.cache.block_cache import _deserialize, compress_npy

    arr = np.asarray(np.arange(3 * 70 * 90, dtype=np.uint16).reshape(3, 70, 90), order=order)
    buf = io.BytesIO()
    np.lib.format.write_array(buf, arr, version=version, allow_pickle=False)
    out = _deserialize(compress_npy(buf.getvalue()))
    np.testing.assert_array_equal(out, arr)
    assert out.base is not None and out.flags.writeable


def test_cells_of_a_window_load_in_parallel_and_match(store):
    """A multi-cell window from the cache is the same array whether its cells load on the pool or not."""
    asset = make_asset(w=400, h=300, bands=2)
    bc = BlockCache(store, BlockCachePolicy(cell_px=100))

    def fetch(win):
        c, r, w, h = win
        return asset[:, r:r + h, c:c + w]
    win = (30, 20, 310, 250)
    first = bc.read_window("A", "b", 0, win, fetch, asset_size=(400, 300))
    st: dict = {}
    again = bc.read_window("A", "b", 0, win, lambda w: pytest.fail("cached"), asset_size=(400, 300), stats=st)
    np.testing.assert_array_equal(first, asset[:, 20:270, 30:340])
    np.testing.assert_array_equal(again, first)
    assert st["hits"] == 12 and not st.get("misses")


def test_a_reader_never_deletes_a_shared_blob_it_did_not_write(tmp_path, monkeypatch):
    """Two indexes over one shared blob root. The reader picks the writer's blobs up without ever having written
    them; a day later (past a lapsed row lifetime) they must still be there and
    still be served -- for a header-bearing blob (the writer said "never") and for a legacy header-less one
    (no lifetime of its own). Only a blob whose own header says it expired is removed."""
    from eodata_fetchers.cache import store as store_mod

    shared = tmp_path / "shared"
    writer = CacheStore(tmp_path / "node_a", blob_root=shared)
    reader = CacheStore(tmp_path / "node_b", blob_root=shared)
    writer.put("tile", "k", b"payload", ttl=None)                                   # header: never expires
    legacy = reader._blob_path(store_mod._hash_key("tile", "old"))                  # a header-less blob
    legacy.parent.mkdir(parents=True, exist_ok=True); legacy.write_bytes(b"legacy-tile")
    assert reader.get("tile", "k") == b"payload" and reader.get("tile", "old") == b"legacy-tile"
    # the reader's index rows carry a 24 h lifetime
    conn = reader._conn()
    with reader._write_lock:
        conn.execute("UPDATE entries SET expires=? WHERE namespace='tile'", (store_mod._now() + 24 * 3600,)); conn.commit()
    t0 = store_mod._now()
    monkeypatch.setattr(store_mod, "_now", lambda: t0 + 25 * 3600)                  # a day later on node_b
    assert reader.get("tile", "k") == b"payload" and reader.get("tile", "old") == b"legacy-tile"
    assert reader.get_meta("tile", "old") == {}
    assert reader.purge_expired() == 0
    with reader._write_lock:
        conn.execute("UPDATE entries SET expires=? WHERE namespace='tile'", (t0 + 24 * 3600,)); conn.commit()
    reader.purge_expired()                                                          # rows lapsed: dropped, blobs kept
    blob = writer._blob_path(store_mod._hash_key("tile", "k"))
    assert blob.exists() and legacy.exists()
    assert writer.get("tile", "k") == b"payload" and reader.get("tile", "old") == b"legacy-tile"
    # a header-bearing blob whose writer gave it a real TTL does expire, for everyone
    writer.put("meta", "d", b"x", ttl=1.0)
    monkeypatch.setattr(store_mod, "_now", lambda: t0 + 26 * 3600)
    assert reader.get("meta", "d") is None
    assert not writer._blob_path(store_mod._hash_key("meta", "d")).exists()


def test_a_read_never_fails_or_stalls_on_a_locked_index(tmp_path, monkeypatch):
    """A cache hit's index bookkeeping (the LRU bump) is best-effort: with another process holding the index write
    lock, the read still returns its data at once instead of 'database is locked' after busy_timeout."""
    import sqlite3
    import time as _time
    from eodata_fetchers.cache import store as store_mod

    t = [1_000_000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    st = CacheStore(tmp_path / "c")
    st.put("ns", "k", b"payload")
    t[0] += 3600                                      # the next read wants to bump last_access
    other = sqlite3.connect(str(st.db_path), timeout=0.1)
    other.execute("BEGIN IMMEDIATE")                  # another process holds the write lock
    try:
        t0 = _time.monotonic()
        assert st.get("ns", "k") == b"payload"
        assert _time.monotonic() - t0 < 5
    finally:
        other.rollback()
        other.close()


def test_fallback_blob_dir_is_read_only_and_promoted(tmp_path, monkeypatch):
    """$EODATA_BLOB_FALLBACK: a blob only in the fallback dir is served and copied into our blob dir;
    nothing is written, touched or deleted in the fallback dir."""
    from eodata_fetchers.cache.store import CacheStore
    old = CacheStore(tmp_path / "old_idx", blob_root=tmp_path / "old_blobs")
    old.put("tile", "k1", b"payload-1")
    fb = tmp_path / "old_blobs" / "blobs"
    before = {p: (p.stat().st_mtime, p.read_bytes()) for p in fb.rglob("*") if p.is_file()}
    monkeypatch.setenv("EODATA_BLOB_FALLBACK", str(fb))
    new = CacheStore(tmp_path / "new_idx", blob_root=tmp_path / "new_blobs")
    assert new.contains("tile", "k1")
    assert new.get("tile", "k1") == b"payload-1"
    assert any((tmp_path / "new_blobs" / "blobs").rglob("*")), "the blob is copied into our blob dir"
    new.put("tile", "k2", b"payload-2")
    new.delete("tile", "k1")
    after = {p: (p.stat().st_mtime, p.read_bytes()) for p in fb.rglob("*") if p.is_file()}
    assert after == before, "the fallback dir is never changed"
    assert new.get("tile", "missing") is None


def test_fallback_set_limits_fallback_lookups(tmp_path, monkeypatch):
    """$EODATA_BLOB_FALLBACK_SET: the fallback dir is consulted only for blob names in the set."""
    import sqlite3
    from eodata_fetchers.cache.store import CacheStore
    old = CacheStore(tmp_path / "old_idx", blob_root=tmp_path / "old_blobs")
    old.put("tile", "in_set", b"A")
    old.put("tile", "not_listed", b"B")
    fb = tmp_path / "old_blobs" / "blobs"
    listed = [p.name for p in fb.rglob("*") if p.is_file()]
    db = tmp_path / "set.sqlite"
    c = sqlite3.connect(db); c.execute("CREATE TABLE names(name TEXT PRIMARY KEY) WITHOUT ROWID")
    new0 = CacheStore(tmp_path / "probe_idx", blob_root=tmp_path / "probe")
    from eodata_fetchers.cache.store import _hash_key
    keep = _hash_key("tile", "in_set")
    c.executemany("INSERT INTO names VALUES (?)", [(n,) for n in listed if n == keep]); c.commit(); c.close()
    monkeypatch.setenv("EODATA_BLOB_FALLBACK", str(fb))
    monkeypatch.setenv("EODATA_BLOB_FALLBACK_SET", str(db))
    new = CacheStore(tmp_path / "new_idx", blob_root=tmp_path / "new_blobs")
    assert new.get("tile", "in_set") == b"A"
    assert new.get("tile", "not_listed") is None      # in the dir but not in the set: never looked up
    assert not new.contains("tile", "not_listed")
