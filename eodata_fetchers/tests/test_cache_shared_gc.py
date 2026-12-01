"""Size limits with a shared blob root: index-only LRU GC and the owner's mtime sweep."""
from __future__ import annotations

import os

import pytest

from eodata_fetchers.cache import store as store_mod
from eodata_fetchers.cache.store import CacheStore, _hash_key, gc_shared

DAY = 24 * 3600.0
HOUR = 3600.0


@pytest.fixture
def clock(monkeypatch):
    t = [1_000_000_000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    return t


def _blob(store: CacheStore, ns: str, key: str):
    h = _hash_key(ns, key)
    return store.blob_dir / h[:2] / h


def _age(path, clock, seconds):
    t = clock[0] - seconds
    os.utime(path, (t, t))


def _blob_files(blob_dir):
    return sorted(p.name for p in blob_dir.rglob("*") if p.is_file())


# --------------------------------------------------------------------------- #
# Per-process GC
# --------------------------------------------------------------------------- #
def test_shared_gc_drops_rows_but_keeps_blobs(tmp_path, clock):
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", max_bytes=10, blob_root=shared)
    b = CacheStore(tmp_path / "b", blob_root=shared)
    assert a.shared and b.shared
    a.put("block", "k1", b"x" * 8)
    a.put("block", "k2", b"y" * 8)           # over budget -> a.gc() runs
    assert a.total_bytes() <= 10
    assert _blob(a, "block", "k1").exists() and _blob(a, "block", "k2").exists()
    assert b.get("block", "k1") == b"x" * 8   # the other process still hits


def test_private_gc_still_unlinks(tmp_path, clock):
    s = CacheStore(tmp_path / "p", max_bytes=10)
    assert not s.shared
    s.put("block", "k1", b"x" * 8)
    clock[0] += 1
    s.put("block", "k2", b"y" * 8)
    assert not _blob(s, "block", "k1").exists()
    assert _blob(s, "block", "k2").exists()


def test_blob_root_equal_to_root_is_private(tmp_path):
    s = CacheStore(tmp_path / "r", blob_root=tmp_path / "r")
    assert not s.shared


# --------------------------------------------------------------------------- #
# Touch on hit
# --------------------------------------------------------------------------- #
def test_hit_bumps_an_old_mtime_once_a_day(tmp_path, clock):
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", blob_root=shared)
    a.put("block", "k", b"px")
    p = _blob(a, "block", "k")
    _age(p, clock, 2 * DAY)
    assert a.get("block", "k") == b"px"
    assert p.stat().st_mtime == pytest.approx(clock[0])

    _age(p, clock, HOUR)                       # fresh enough: left alone
    assert a.get("block", "k") == b"px"
    assert p.stat().st_mtime == pytest.approx(clock[0] - HOUR)


def test_legacy_non_block_blob_is_not_touched(tmp_path, clock):
    """Its lifetime *is* its mtime; touching would keep it alive forever."""
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", blob_root=shared)
    p = _blob(a, "meta", "q")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"legacy")
    _age(p, clock, 2 * HOUR)
    assert a.get("meta", "q") == b"legacy"
    assert p.stat().st_mtime == pytest.approx(clock[0] - 2 * HOUR)


def test_private_store_does_not_touch(tmp_path, clock):
    s = CacheStore(tmp_path / "p")
    s.put("block", "k", b"px")
    p = _blob(s, "block", "k")
    _age(p, clock, 2 * DAY)
    s.get("block", "k")
    assert p.stat().st_mtime == pytest.approx(clock[0] - 2 * DAY)


# --------------------------------------------------------------------------- #
# gc_shared
# --------------------------------------------------------------------------- #
@pytest.fixture
def writer(tmp_path, clock):
    return CacheStore(tmp_path / "w", blob_root=tmp_path / "shared")


def test_sweep_evicts_oldest_mtime_first(writer, clock, tmp_path):
    for i, age in enumerate([5 * DAY, 3 * DAY, 2 * DAY]):
        writer.put("block", f"k{i}", b"z" * 1000)
        _age(_blob(writer, "block", f"k{i}"), clock, age)
    stats = gc_shared(tmp_path / "shared", max_bytes=2500)
    assert stats["evicted"] == 1
    assert not _blob(writer, "block", "k0").exists()
    assert _blob(writer, "block", "k1").exists() and _blob(writer, "block", "k2").exists()
    assert stats["bytes_after"] <= 2500


def test_sweep_spares_recently_modified_blobs(writer, clock, tmp_path):
    writer.put("block", "old", b"z" * 1000)
    _age(_blob(writer, "block", "old"), clock, 2 * DAY)
    writer.put("block", "new", b"z" * 1000)
    _age(_blob(writer, "block", "new"), clock, 60)
    stats = gc_shared(tmp_path / "shared", max_bytes=10)
    assert not _blob(writer, "block", "old").exists()
    assert _blob(writer, "block", "new").exists()   # within the grace window
    assert stats["bytes_after"] > 10                # best effort, says so


def test_sweep_removes_stale_tmp_and_keeps_fresh(writer, clock, tmp_path):
    d = writer.blob_dir / "ab"
    d.mkdir(parents=True, exist_ok=True)
    stale, fresh = d / "x.1.2.tmp", d / "y.1.2.tmp"
    stale.write_bytes(b"t")
    fresh.write_bytes(b"t")
    _age(stale, clock, 2 * HOUR)
    _age(fresh, clock, 60)
    stats = gc_shared(tmp_path / "shared", max_bytes=10**9)
    assert stats["tmp_removed"] == 1
    assert not stale.exists() and fresh.exists()


def test_sweep_removes_expired_blobs_regardless_of_budget(writer, clock, tmp_path):
    writer.put("tile", "a", b"t", ttl=HOUR)
    writer.put("block", "cell", b"c")
    clock[0] += 2 * HOUR
    for key in (("tile", "a"), ("block", "cell")):   # written 2 h ago
        _age(_blob(writer, *key), clock, 2 * HOUR)
    stats = gc_shared(tmp_path / "shared", max_bytes=10**9)
    assert stats["expired"] == 1
    assert not _blob(writer, "tile", "a").exists()
    assert _blob(writer, "block", "cell").exists()


def test_sweep_keeps_legacy_blobs_unless_over_budget(writer, clock, tmp_path):
    p = _blob(writer, "meta", "legacy")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"L" * 100)
    _age(p, clock, 30 * DAY)
    gc_shared(tmp_path / "shared", max_bytes=10**9)
    assert p.exists()
    gc_shared(tmp_path / "shared", max_bytes=10)
    assert not p.exists()


def test_sweep_of_missing_dir_is_a_noop(tmp_path):
    assert gc_shared(tmp_path / "nowhere", max_bytes=1)["scanned"] == 0


# --------------------------------------------------------------------------- #
# Owner flag
# --------------------------------------------------------------------------- #
def test_owner_sweeps_after_enough_writes_and_non_owner_never_unlinks(tmp_path, clock):
    shared = tmp_path / "shared"
    other = CacheStore(tmp_path / "b", max_bytes=1, blob_root=shared)  # tiny local budget
    for i in range(4):
        other.put("block", f"o{i}", b"o" * 1000)
        _age(_blob(other, "block", f"o{i}"), clock, (10 - i) * DAY)
    assert len(_blob_files(other.blob_dir)) == 4     # non-owner unlinked nothing

    owner = CacheStore(tmp_path / "a", blob_root=shared, shared_max_bytes=2500)
    assert owner.wait_shared_gc(10)
    # The sweep on open already brought the dir under budget, oldest first.
    assert not _blob(owner, "block", "o0").exists()
    assert not _blob(owner, "block", "o1").exists()
    assert _blob(owner, "block", "o3").exists()

    calls = []
    real = store_mod.gc_shared
    store_mod.gc_shared = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        owner.put("block", "n0", b"n" * 100)          # < budget/10: no sweep yet
        assert not calls
        owner.put("block", "n1", b"n" * 200)          # crosses 250 B -> sweep
        assert owner.wait_shared_gc(10)
        assert calls == [1]
    finally:
        store_mod.gc_shared = real


def test_shared_max_bytes_ignored_without_shared_root(tmp_path):
    s = CacheStore(tmp_path / "p", shared_max_bytes=10)
    assert s.shared_max_bytes is None
    assert s.gc_shared() is None


def test_context_reads_the_env_budget_only_with_a_shared_root(tmp_path, monkeypatch):
    from eodata_fetchers.core.context import FetcherContext

    monkeypatch.setenv("EODATA_SHARED_MAX_BYTES", "1e9")
    monkeypatch.delenv("EODATA_SHARED_BLOB_ROOT", raising=False)
    with FetcherContext(cache_root=tmp_path / "p") as ctx:
        assert ctx.store.shared_max_bytes is None
    with FetcherContext(cache_root=tmp_path / "a", blob_root=tmp_path / "shared") as ctx:
        assert ctx.store.shared_max_bytes == 10**9
    with FetcherContext(cache_root=tmp_path / "b", blob_root=tmp_path / "shared",
                        shared_cache_max_bytes=5) as ctx:
        assert ctx.store.shared_max_bytes == 5


def test_put_returns_while_the_owner_sweep_runs(tmp_path, clock):
    """The sweep runs off the write path: a put that triggers it does not wait for it."""
    import threading

    owner = CacheStore(tmp_path / "a", blob_root=tmp_path / "shared", shared_max_bytes=1000)
    assert owner.wait_shared_gc(10)
    started, release = threading.Event(), threading.Event()
    real = store_mod.gc_shared

    def slow(*a, **k):
        started.set()
        release.wait(10)
        return real(*a, **k)

    store_mod.gc_shared = slow
    try:
        owner.put("block", "big", b"b" * 200)        # crosses budget/10 -> sweep starts
        assert started.wait(10)
        owner.put("block", "more", b"m" * 200)       # not blocked, no second sweep
        assert not owner.wait_shared_gc(0.05)
    finally:
        release.set()
        store_mod.gc_shared = real
    assert owner.wait_shared_gc(10)


def test_sweep_skips_headers_of_recent_blobs(writer, clock, tmp_path, monkeypatch):
    writer.put("block", "fresh", b"f" * 10)
    writer.put("block", "old", b"o" * 10)
    _age(_blob(writer, "block", "fresh"), clock, 60)
    _age(_blob(writer, "block", "old"), clock, 2 * DAY)
    read = []
    real = store_mod._read_header
    monkeypatch.setattr(store_mod, "_read_header", lambda p: read.append(p.name) or real(p))
    gc_shared(tmp_path / "shared", max_bytes=10**9)
    assert read == [_blob(writer, "block", "old").name]


# --------------------------------------------------------------------------- #
# Cheap hits
# --------------------------------------------------------------------------- #
def test_a_hit_writes_the_index_at_most_once_a_minute(tmp_path, clock):
    s = CacheStore(tmp_path / "p")
    s.put("meta", "k", b"v", meta={"a": 1}, ttl=DAY)
    conn = s._conn()
    before = conn.total_changes
    for _ in range(5):
        assert s.get("meta", "k") == b"v"
    assert conn.total_changes == before          # row matches the header: no write
    clock[0] += 61
    assert s.get("meta", "k") == b"v"
    assert conn.total_changes == before + 1      # one last_access bump
    row = conn.execute("SELECT last_access FROM entries").fetchone()
    assert row[0] == clock[0]


def test_a_hit_resyncs_the_row_after_another_process_rewrites_the_blob(tmp_path, clock):
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", blob_root=shared)
    b = CacheStore(tmp_path / "b", blob_root=shared)
    a.put("a", "k", b"one", meta={"v": 1}, ttl=DAY)
    assert a.get_meta("a", "k") == {"v": 1}
    b.put("a", "k", b"two!", meta={"v": 2}, ttl=2 * DAY)
    assert a.get("a", "k") == b"two!"
    assert a.get_meta("a", "k") == {"v": 2}
    row = a._conn().execute("SELECT size, expires FROM entries").fetchone()
    assert row == (4, clock[0] + 2 * DAY)


def test_a_damaged_blob_header_is_a_miss_not_an_error(tmp_path, clock):
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", blob_root=shared)
    a.put("meta", "k", b"payload", ttl=10)
    path = _blob(a, "meta", "k")
    path.write_bytes(store_mod._MAGIC + b"\x00\x00")    # truncated mid-header
    assert a.get("meta", "k") is None
    assert not a.contains("meta", "k")
    a.put("meta", "k", b"fresh", ttl=10)                 # the re-fetch replaces it
    assert a.get("meta", "k") == b"fresh"

    path.write_bytes(store_mod._MAGIC + b"\x00\x00")
    clock[0] += 60                                        # the row expired: opening the store purges it
    CacheStore(tmp_path / "a", blob_root=shared)
    assert not path.exists()
