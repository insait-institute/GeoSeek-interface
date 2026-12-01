"""Cache lifetimes: the store's shared-blob expiry and the per-source TTL policy."""
from __future__ import annotations

import datetime as _dt
import os

import pytest

from eodata_fetchers.cache import store as store_mod
from eodata_fetchers.cache.simple_caches import MetaCache
from eodata_fetchers.cache.store import CacheStore, _hash_key
from eodata_fetchers.cache.ttl import DAY, FOREVER, settled_ttl
from eodata_fetchers.discovery.base import DiscoveryQuery
from eodata_fetchers.discovery.stac import StacDiscovery

HOUR = 3600.0


@pytest.fixture
def clock(monkeypatch):
    t = [1_000_000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    return t


@pytest.fixture
def pair(tmp_path, clock):
    """Two processes' stores: private indexes, one shared blob root."""
    shared = tmp_path / "shared"
    return (CacheStore(tmp_path / "a", blob_root=shared),
            CacheStore(tmp_path / "b", blob_root=shared))


# --------------------------------------------------------------------------- #
# Shared blob root
# --------------------------------------------------------------------------- #
def test_never_expiring_entry_survives_reuse_by_another_process(pair, clock):
    a, b = pair
    a.put("block", "cell", b"pixels")
    assert b.get("block", "cell") == b"pixels"
    clock[0] += 30 * DAY
    assert b.get("block", "cell") == b"pixels"
    assert a.get("block", "cell") == b"pixels"


def test_reader_applies_the_writers_ttl_not_its_own(pair, clock):
    a, b = pair
    a.put("meta", "q", b"old", ttl=6 * HOUR)
    clock[0] += 5 * HOUR
    assert b.get("meta", "q") == b"old"
    clock[0] += 2 * HOUR                      # past the writer's expiry
    assert b.get("meta", "q") is None


def test_stale_entry_is_not_revived_by_a_late_reader(pair, clock):
    a, b = pair
    a.put("meta", "q", b"old", ttl=6 * HOUR)
    clock[0] += 30 * DAY                      # A never read it again
    assert b.get("meta", "q") is None


def test_expired_index_row_keeps_a_blob_another_process_refreshed(pair, clock):
    a, b = pair
    a.put("tile", "t", b"v1", ttl=DAY)
    clock[0] += 2 * DAY
    b.put("tile", "t", b"v2", ttl=DAY)        # fresh copy, same shared path
    assert a.get("tile", "t") == b"v2"        # A's row expired, the blob did not
    assert b.get("tile", "t") == b"v2"


def test_meta_travels_with_the_blob(pair):
    a, b = pair
    a.put("a", "m", b"jpg", meta={"lat": 1.0})
    assert b.get_meta("a", "m") == {"lat": 1.0}


def _legacy_blob(st: CacheStore, namespace: str, key: str, data: bytes, age_s: float, clock):
    """A header-less (legacy) blob."""
    path = st._blob_path(_hash_key(namespace, key))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (clock[0] - age_s, clock[0] - age_s))


def test_legacy_block_blob_never_expires(pair, clock):
    _, b = pair
    _legacy_blob(b, "block", "cell", b"\x93NUMPY...", age_s=365 * DAY, clock=clock)
    assert b.get("block", "cell") == b"\x93NUMPY..."


def test_legacy_block_blob_outlives_an_old_self_heal_expiry(tmp_path, clock):
    # An index row may carry a 24 h expiry over a legacy blob;
    # neither a read nor a purge may act on that for a block cell.
    for name in ("read", "purge"):
        st = CacheStore(tmp_path / name)
        _legacy_blob(st, "block", "cell", b"\x93NUMPY...", age_s=0, clock=clock)
        st._conn().execute(
            "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?)",
            (_hash_key("block", "cell"), "block", "cell",
             str(st._blob_path(_hash_key("block", "cell")).relative_to(st.blob_dir)),
             11, clock[0], clock[0], clock[0] + DAY, None))
        st._conn().commit()
        clock[0] += 2 * DAY
        if name == "purge":
            st = CacheStore(tmp_path / name)
        assert st.get("block", "cell") == b"\x93NUMPY...", name


def test_legacy_blob_of_other_namespaces_has_no_lifetime_of_its_own(pair, clock):
    """A header-less blob carries no TTL and the store invents none (its writers used "never"): it is served
    whatever its age and is never unlinked for being old -- only gc_shared's size sweep may take it."""
    _, b = pair
    _legacy_blob(b, "meta", "fresh", b"[]", age_s=HOUR, clock=clock)
    _legacy_blob(b, "meta", "stale", b"[]", age_s=2 * DAY, clock=clock)
    assert b.get("meta", "fresh") == b"[]"
    assert b.get("meta", "stale") == b"[]"
    clock[0] += 30 * DAY
    assert b.get("meta", "stale") == b"[]"
    assert b._blob_path(_hash_key("meta", "stale")).exists()


def test_expired_blobs_are_purged_without_being_read(tmp_path, clock):
    st = CacheStore(tmp_path / "c")
    st.put("tile", "short", b"x", ttl=DAY)
    st.put("tile", "kept", b"y")
    clock[0] += 2 * DAY
    reopened = CacheStore(tmp_path / "c")     # purges on open
    blobs = [p for p in (tmp_path / "c" / "blobs").rglob("*") if p.is_file()]
    assert len(blobs) == 1
    assert reopened.get("tile", "kept") == b"y"


def test_purge_keeps_a_shared_blob_refreshed_elsewhere(pair, clock):
    a, b = pair
    a.put("tile", "t", b"v1", ttl=DAY)
    clock[0] += 2 * DAY
    b.put("tile", "t", b"v2", ttl=DAY)
    assert a.purge_expired() == 1             # A's row goes...
    assert b.get("tile", "t") == b"v2"        # ...B's live blob stays


def test_meta_cache_none_ttl_means_forever(tmp_path, clock):
    mc = MetaCache(CacheStore(tmp_path / "c"))
    mc.put("default", [{"a": 1}])
    mc.put("forever", [{"a": 2}], ttl=None)
    clock[0] += 365 * DAY
    assert mc.get("default") is None          # 6 h default still applies
    assert mc.get("forever") == [{"a": 2}]


# --------------------------------------------------------------------------- #
# TTL policy
# --------------------------------------------------------------------------- #
NOW = _dt.datetime(2026, 10, 5, tzinfo=_dt.timezone.utc)


@pytest.mark.parametrize("end, expected", [
    (None, 6 * HOUR),                                   # open / latest
    (_dt.datetime(2026, 10, 1), 6 * HOUR),              # recent
    (_dt.datetime(2026, 1, 1), FOREVER),                # settled
    (_dt.date(2026, 1, 1), FOREVER),
    ("2026-01-01", FOREVER),
    ("2026-01-01T00:00:00Z", FOREVER),                  # STAC-style UTC suffix (Python 3.10's fromisoformat rejects it)
    ("2026-10-04", 6 * HOUR),
    ("not-a-date", 6 * HOUR),
    (_dt.datetime(2026, 1, 1, tzinfo=_dt.timezone(_dt.timedelta(hours=3))), FOREVER),
])
def test_settled_ttl(end, expected):
    assert settled_ttl(end, fresh=6 * HOUR, settle_days=30, now=NOW) == expected


def test_stac_ttl_follows_the_window_end():
    d = StacDiscovery("https://fake/stac", ["c"], "pc.c")
    bbox = (8.0, 46.0, 8.1, 46.1)
    now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
    assert d.ttl_for(DiscoveryQuery(bbox=bbox, time=None)) == 6 * HOUR
    recent = (now - _dt.timedelta(days=10), now)
    assert d.ttl_for(DiscoveryQuery(bbox=bbox, time=recent)) == 6 * HOUR
    old = (_dt.datetime(2020, 1, 1), _dt.datetime(2020, 12, 31))
    assert d.ttl_for(DiscoveryQuery(bbox=bbox, time=old)) == 90 * DAY


def test_gibs_tiles_are_kept_once_the_date_settles():
    from eodata_fetchers.sources.gibs import _tile_ttl

    assert _tile_ttl("2020-06-01") is FOREVER
    assert _tile_ttl(_dt.date.today().isoformat()) == DAY


