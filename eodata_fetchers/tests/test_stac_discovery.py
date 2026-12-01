"""Offline tests for STAC discovery: instant-time window, meta-cache, re-signing.

No network: the STAC client is faked, so we exercise parsing, the instant->window
rule, caching of *unsigned* records, and fresh signing on every discover().
"""
from __future__ import annotations

import datetime as _dt

import pytest
from shapely.geometry import box, mapping

from eodata_fetchers.cache.simple_caches import MetaCache
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.discovery.base import DiscoveryQuery
from eodata_fetchers.discovery.stac import StacDiscovery, _time_to_stac


# --------------------------------------------------------------------------- #
# instant / range -> STAC datetime
# --------------------------------------------------------------------------- #
def test_time_none():
    assert _time_to_stac(None) is None


def test_time_range_is_closed_interval():
    s = _time_to_stac((_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31)))
    assert s == "2024-07-01T00:00:00/2024-07-31T00:00:00"


def test_time_instant_becomes_pm1day_window():
    s = _time_to_stac(_dt.datetime(2024, 7, 15, 12, 0, 0))
    lo, hi = s.split("/")
    assert lo == "2024-07-14T12:00:00"
    assert hi == "2024-07-16T12:00:00"


# --------------------------------------------------------------------------- #
# Fake STAC client
# --------------------------------------------------------------------------- #
class FakeItem:
    def __init__(self, id, href, dt, epsg=32632, cloud=5.0):
        self.id = id
        self.geometry = mapping(box(7.9, 47.3, 8.1, 47.5))
        self.datetime = dt
        self.properties = {"proj:epsg": epsg, "gsd": 10.0, "eo:cloud_cover": cloud}

        class _A:
            def __init__(self, href):
                self.href = href
        self.assets = {"B04": _A(href)}


class FakeSearch:
    def __init__(self, items):
        self._items = items

    def items(self):
        return iter(self._items)


class FakeClient:
    def __init__(self, items):
        self._items = items
        self.searches = 0

    def search(self, **kwargs):
        self.searches += 1
        self.last_kwargs = kwargs
        return FakeSearch(self._items)


class CountingSigner:
    def __init__(self):
        self.calls = 0

    def sign(self, href):
        self.calls += 1
        return href + "?sig=FRESH"


def _disc(client, signer=None, meta_cache=None):
    d = StacDiscovery(
        "https://fake/stac", ["sentinel-2-l2a"], "pc.test",
        signer=signer, asset_map={"R": "B04"}, meta_cache=meta_cache,
    )
    d._client = client  # inject fake
    return d


# --------------------------------------------------------------------------- #
def test_discover_parses_and_leaves_signing_to_the_download():
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    signer = CountingSigner()
    d = _disc(client, signer=signer)
    refs = d.discover(DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45)))
    assert len(refs) == 1
    assert refs[0].assets["R"] == "https://blob/x.tif" and signer.calls == 0
    assert refs[0].crs == "EPSG:32632"
    assert refs[0].href("R") == "https://blob/x.tif?sig=FRESH" and signer.calls == 1


def test_meta_cache_avoids_second_search(tmp_path):
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    signer = CountingSigner()
    cache = MetaCache(CacheStore(tmp_path / "c"))
    d = _disc(client, signer=signer, meta_cache=cache)
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45))

    r1 = d.discover(q)
    r2 = d.discover(q)
    assert client.searches == 1                 # second call served from cache
    assert signer.calls == 0                     # nothing downloaded, nothing signed
    assert r1[0].href("R") == r2[0].href("R") == "https://blob/x.tif?sig=FRESH"


def test_meta_cache_does_not_store_signed_urls(tmp_path):
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    cache = MetaCache(CacheStore(tmp_path / "c"))
    d = _disc(client, signer=CountingSigner(), meta_cache=cache)
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45))
    d.discover(q)
    # inspect the cached record: hrefs must be UNSIGNED
    records = cache.get(d._cache_key(q))
    assert records is not None
    assert records[0]["assets"]["R"] == "https://blob/x.tif"   # no ?sig=


def test_meta_cache_key_varies_with_bbox_and_time(tmp_path):
    d = _disc(FakeClient([]), meta_cache=MetaCache(CacheStore(tmp_path / "c")))
    k1 = d._cache_key(DiscoveryQuery(bbox=(0, 0, 1, 1)))
    k2 = d._cache_key(DiscoveryQuery(bbox=(0, 0, 2, 2)))
    k3 = d._cache_key(DiscoveryQuery(bbox=(0, 0, 1, 1), time=_dt.datetime(2024, 1, 1)))
    assert k1 != k2 and k1 != k3


# --------------------------------------------------------------------------- #
# An endpoint outage is exactly what fail-over is for, so it must arrive as a
# FailOverError -- pystac_client.APIError would escape the pipeline.
# --------------------------------------------------------------------------- #
def test_client_open_failure_is_failover(monkeypatch):
    from eodata_fetchers.core.errors import FailOverError

    class Boom(Exception):
        """Stands in for pystac_client.exceptions.APIError."""

    disc = StacDiscovery("https://down.example/stac", ["c"], "test.src")
    monkeypatch.setattr(
        disc, "_open", lambda: (_ for _ in ()).throw(Boom("endpoint unreachable"))
    )
    with pytest.raises(FailOverError):
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))


def test_missing_pystac_client_stays_misconfigured(monkeypatch):
    """A typed error from _open must not be relabelled as a network blip."""
    from eodata_fetchers.core.errors import Misconfigured

    disc = StacDiscovery("https://x/stac", ["c"], "test.src")
    monkeypatch.setattr(
        disc, "_open",
        lambda: (_ for _ in ()).throw(Misconfigured("pystac-client not installed")),
    )
    with pytest.raises(Misconfigured):
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))


# --------------------------------------------------------------------------- #
# sortby: `limit` bounds how many items come back, so *which* ones matters.
# Without a sort, "latest available" cannot be honoured no matter how the
# results are ranked afterwards.
# --------------------------------------------------------------------------- #
class RecordingClient:
    def __init__(self, items, reject_sortby=False):
        self.items = items
        self.reject_sortby = reject_sortby
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_sortby and "sortby" in kwargs:
            raise ValueError("Sort extension not supported")
        return FakeSearch(self.items)


def _disc_with(client):
    disc = StacDiscovery("https://x/stac", ["c"], "test.src")
    disc._client = client
    return disc


def test_search_requests_newest_first():
    client = RecordingClient([])
    _disc_with(client).discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert client.calls[0]["sortby"] == [
        {"field": "properties.datetime", "direction": "desc"}
    ]


def test_search_falls_back_when_sortby_is_unsupported():
    client = RecordingClient([], reject_sortby=True)
    disc = _disc_with(client)
    disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert "sortby" in client.calls[0]
    assert "sortby" not in client.calls[1]      # retried unsorted


def test_unsupported_sortby_is_remembered():
    """One probe per discovery object, not one per request."""
    client = RecordingClient([], reject_sortby=True)
    disc = _disc_with(client)
    for _ in range(3):
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert sum("sortby" in c for c in client.calls) == 1


# --------------------------------------------------------------------------- #
# Politeness: pystac-client owns its own HTTP (it POSTs /search), so the bytes
# can't go through NetClient.get_bytes -- but the call must still be charged to
# the host's bucket and see its circuit breaker.
# --------------------------------------------------------------------------- #
def test_search_is_charged_to_the_host_bucket():
    from eodata_fetchers.io.net import HostPolicy, NetClient

    net = NetClient(policies={"pc": HostPolicy(rpm=6000, burst=5)})
    disc = StacDiscovery("https://x/stac", ["c"], "pc.sentinel-2-l2a", net=net)
    disc._client = RecordingClient([])

    st = net._state("pc")
    before = st.buckets[0]._tokens
    disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert st.buckets[0]._tokens < before


def test_host_key_defaults_to_the_provider_prefix():
    disc = StacDiscovery("https://x/stac", ["c"], "pc.sentinel-2-l2a")
    assert disc.host_key == "pc"
    disc = StacDiscovery("https://x/stac", ["c"], "a.landsat-c2-l2")
    assert disc.host_key == "a"


def test_search_fails_fast_when_the_breaker_is_open():
    from eodata_fetchers.core.errors import FailOverError
    from eodata_fetchers.io.net import HostPolicy, NetClient

    net = NetClient(policies={"pc": HostPolicy(rpm=6000, breaker_threshold=1)})
    net._state("pc").breaker.record_failure()
    client = RecordingClient([])
    disc = StacDiscovery("https://x/stac", ["c"], "pc.x", net=net)
    disc._client = client

    with pytest.raises(FailOverError):
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert client.calls == []          # no request was issued


def test_stac_sources_are_wired_to_the_politeness_layer(tmp_path):
    from eodata_fetchers.core.context import FetcherContext
    from eodata_fetchers.sources import pc

    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    for factory in (pc.sentinel2_l2a, pc.landsat_c2l2, pc.sentinel1_rtc_vv_mono):
        disc = factory(ctx).discovery
        assert disc.net is ctx.net, factory.__name__


# --------------------------------------------------------------------------- #
# Error typing + robustness
# --------------------------------------------------------------------------- #
class _FlakyClient:
    """Fails every search until ``fail_next`` is cleared."""
    def __init__(self, items):
        self.items = items
        self.fail_next = True
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_next:
            raise RuntimeError("HTTP 500 transient")
        return FakeSearch(self.items)


def test_transient_error_does_not_permanently_disable_sortby():
    from eodata_fetchers.core.errors import TransientNetwork
    client = _FlakyClient([FakeItem("s", "h", _dt.datetime(2024, 7, 5))])
    disc = _disc_with(client)
    with pytest.raises(TransientNetwork):        # sortby AND unsorted both 500
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert disc._sortby_ok is True               # a blip must NOT disable sorting
    client.fail_next = False
    disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))
    assert "sortby" in client.calls[-1]          # still asks newest-first


class _BadQueryClient:
    def search(self, **kwargs):
        raise ValueError("400 Bad Request: invalid query filter")


def test_rejected_query_is_misconfigured_not_transient():
    from eodata_fetchers.core.errors import Misconfigured
    disc = _disc_with(_BadQueryClient())
    with pytest.raises(Misconfigured):
        disc.discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4)))


def test_explicit_null_gsd_falls_back_to_default():
    it = FakeItem("s", "h", _dt.datetime(2024, 7, 5))
    it.properties["gsd"] = None                  # explicit JSON null
    disc = _disc(FakeClient([it]))
    refs = disc.discover(DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45)))
    assert refs[0].native_gsd == 10.0            # discovery default, no crash


# --------------------------------------------------------------------------- #
# Concurrent identical searches share one request (NetClient.single_flight)
# --------------------------------------------------------------------------- #
class SlowClient(FakeClient):
    def __init__(self, items, started, release):
        super().__init__(items)
        self.started, self.release = started, release

    def search(self, **kwargs):
        self.started.set()
        assert self.release.wait(5)
        return super().search(**kwargs)


@pytest.mark.parametrize("cached", [False, True])
def test_concurrent_identical_searches_run_once(tmp_path, cached):
    import threading

    from eodata_fetchers.io.net import NetClient

    started, release = threading.Event(), threading.Event()
    client = SlowClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))],
                        started, release)
    cache = MetaCache(CacheStore(tmp_path / "c")) if cached else None
    d = _disc(client, meta_cache=cache)
    d.net = NetClient()
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45))
    out = []
    threads = [threading.Thread(target=lambda: out.append(d.discover(q))) for _ in range(4)]
    threads[0].start()
    assert started.wait(5)
    for t in threads[1:]:
        t.start()
    import time
    time.sleep(0.2)                       # let the others join the flight
    release.set()
    for t in threads:
        t.join(5)
    assert client.searches == 1
    assert len(out) == 4 and all(r[0].id == "s1" for r in out)


# --------------------------------------------------------------------------- #
# ``limit`` is a page size in pystac-client: ``time=None`` must cap the search
# itself, and a window search lists the whole window once for every ceiling.
# --------------------------------------------------------------------------- #
def test_latest_search_is_capped_at_limit():
    client = RecordingClient([])
    _disc_with(client).discover(DiscoveryQuery(bbox=(8.5, 47.3, 8.6, 47.4), limit=7))
    assert client.calls[0]["max_items"] == 7


def test_window_search_lists_everything_and_filters_per_query(tmp_path):
    win = (_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31))
    items = [FakeItem(f"s{d}", "h", _dt.datetime(2024, 7, d), cloud=c) for d, c in [(3, 50.0), (9, 5.0), (6, 5.0)]]
    client = RecordingClient(items)
    d = _disc_with(client)
    d.meta_cache = MetaCache(CacheStore(tmp_path / "c"))
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=win, max_cloud=20)
    # newest first without server sort; the ceiling is left to ranking, so a cloudy window is TooCloudy, not empty
    assert [a.id for a in d.discover(q)] == ["s9", "s6", "s3"]
    assert "max_items" not in client.calls[0] and "query" not in client.calls[0] and "sortby" not in client.calls[0]
    assert [a.id for a in d.discover(DiscoveryQuery(bbox=q.bbox, time=win))] == ["s9", "s6", "s3"]
    assert len(client.calls) == 1                                 # one window entry for both ceilings


def test_plan_cloud_filter_goes_to_the_server_and_discovery_applies_no_ceiling():
    win = (_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31))
    client = RecordingClient([FakeItem("s", "h", _dt.datetime(2024, 7, 5), cloud=30.0)])
    d = StacDiscovery("https://x/stac", ["c"], "test.src", query_filter={"eo:cloud_cover": {"lt": 40}})
    d._client = client
    refs = d.discover(DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=win, max_cloud=10))
    assert [a.id for a in refs] == ["s"]
    assert client.calls[0]["query"] == {"eo:cloud_cover": {"lt": 40}}


def test_records_keep_only_the_props_the_pipeline_reads():
    item = FakeItem("s", "h", _dt.datetime(2024, 7, 5))
    item.properties.update({"s2:mgrs_tile": "32TMT", "sat:orbit_state": "descending", "custom:x": 1,
                            "storage:platform": "AZURE", "grid:code": "MGRS-32TMT", "tier": "t1"})
    d = StacDiscovery("https://x/stac", ["c"], "test.src", query_filter={"tier": "t1"})
    props = d._item_to_record(item)["props"]
    assert {"eo:cloud_cover", "gsd", "proj:epsg", "s2:mgrs_tile", "sat:orbit_state", "tier"} <= set(props)
    assert not {"custom:x", "storage:platform", "grid:code"} & set(props)


# --------------------------------------------------------------------------- #
# parsed windows stay in memory
# --------------------------------------------------------------------------- #
WINDOW = (_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31))


class CountingMeta(MetaCache):
    def __init__(self, store):
        super().__init__(store)
        self.reads = 0

    def get_with_expiry(self, key):
        self.reads += 1
        return super().get_with_expiry(key)


def test_a_cached_window_is_parsed_once(tmp_path, monkeypatch):
    from eodata_fetchers.discovery import stac as stac_mod

    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    signer = CountingSigner()
    cache = CountingMeta(CacheStore(tmp_path / "c"))
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=WINDOW)
    # another process (or an earlier run) wrote the entry: the first read loads it, later reads don't
    _disc(client, meta_cache=cache).discover(q)
    d = _disc(client, signer=signer, meta_cache=cache)
    reads = cache.reads
    parsed = []
    real = stac_mod._wkt.loads
    monkeypatch.setattr(stac_mod._wkt, "loads", lambda s: parsed.append(1) or real(s))
    for _ in range(3):
        refs = d.discover(q)
        assert refs[0].href("R") == "https://blob/x.tif?sig=FRESH"
    # one entry per QUANT_DEG cell and month: this box spans two cells, the scene lies in both
    n = len(stac_mod._grid_cells(stac_mod._snap_bbox(q.bbox))) * len(stac_mod._month_windows(*stac_mod.normalize_timespec_naive_utc(q.time)))
    assert cache.reads == reads + n and len(parsed) == n
    assert signer.calls == 3 and client.searches == 1
    refs[0].props["mutated"] = True               # refs don't share the cached record's props
    assert "mutated" not in d.discover(q)[0].props


def test_the_in_memory_window_expires_with_its_cache_entry(tmp_path, monkeypatch):
    from eodata_fetchers.cache import store as store_mod
    from eodata_fetchers.discovery import stac as stac_mod

    t = [2_000_000_000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    monkeypatch.setattr(stac_mod, "_now", lambda: t[0])
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    d = _disc(client, meta_cache=MetaCache(CacheStore(tmp_path / "c")))
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=WINDOW)
    d.discover(q)
    t[0] += d.ttl_for(q) - 1
    d.discover(q)
    assert client.searches == 1
    t[0] += 2
    d.discover(q)
    assert client.searches == 2


def test_seeding_a_window_refreshes_the_in_memory_copy(tmp_path):
    old = FakeItem("old", "https://blob/o.tif", _dt.datetime(2024, 7, 5))
    new = FakeItem("new", "https://blob/n.tif", _dt.datetime(2024, 7, 9))
    for it in (old, new):
        it.collection_id = "sentinel-2-l2a"
    d = _disc(FakeClient([old]), meta_cache=MetaCache(CacheStore(tmp_path / "c")))
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=WINDOW)
    assert [a.id for a in d.discover(q)] == ["old"]
    d.seed_window(q, [old, new])
    assert [a.id for a in d.discover(q)] == ["new", "old"]


def test_window_search_asks_for_the_fields_a_record_keeps_where_the_endpoint_supports_it():
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    q = DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45), time=WINDOW)
    d = _disc(client)
    d.discover(q)
    assert "fields" not in client.last_kwargs                    # off by default
    d = _disc(client)
    d.fields_ext = True
    d.discover(q)
    inc = client.last_kwargs["fields"]["include"]
    assert {"id", "collection", "geometry", "properties"} <= set(inc)
    assert "assets.B04" in inc and "assets" not in inc            # only the mapped assets


def test_planetary_computer_uses_fields(tmp_path):
    from eodata_fetchers.core.context import FetcherContext
    from eodata_fetchers.sources import pc

    with FetcherContext(cache_root=tmp_path / "c") as ctx:
        assert pc.sentinel2_l2a(ctx).discovery.search_fields() is not None
        assert pc._s1_grd_discovery(ctx, None).search_fields()["include"][-1] == "assets"  # no map: all assets


def test_a_merged_search_asks_for_the_union_of_the_plans_fields():
    from eodata_fetchers.discovery.stac import union_fields

    a = StacDiscovery("https://e", ["c1"], "pc.a", asset_map={"R": "B04"}, fields_ext=True)
    b = StacDiscovery("https://e", ["c2"], "pc.b", asset_map={"R": "red", "qa": "qa_pixel"}, fields_ext=True)
    inc = union_fields([a, b])["include"]
    assert {"assets.B04", "assets.red", "assets.qa_pixel"} <= set(inc) and len(inc) == len(set(inc))
    assert union_fields([a, StacDiscovery("https://e", ["c3"], "x.c")]) is None   # one plan wants whole items


def test_a_declared_provider_keys_the_search_budget_and_rides_on_the_refs():
    client = FakeClient([FakeItem("s1", "https://blob/x.tif", _dt.datetime(2024, 7, 5))])
    d = StacDiscovery("https://mirror/stac", ["sentinel-2-l2a"], "mirror.s2", asset_map={"R": "B04"},
                      provider="pc")
    d._client = client
    assert d.host_key == "pc" and d.provider == "pc"
    (ref,) = d.discover(DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45)))
    assert ref.provider == "pc"
    assert _disc(client).discover(DiscoveryQuery(bbox=(7.95, 47.35, 8.05, 47.45)))[0].provider == "pc"  # "pc.test"


# --------------------------------------------------------------------------- #
class _CountingNet:
    """A NetClient double: counts gate entries per host key, runs flights inline."""

    def __init__(self):
        self.gates = 0

    def gate(self, host_key, cost=1.0):
        from contextlib import contextmanager

        @contextmanager
        def _g():
            self.gates += 1
            yield
        return _g()

    def single_flight(self, key, fn):
        return fn()


class _PagedSearch:
    def __init__(self, pages):
        self._pages = pages

    def pages(self):
        for p in self._pages:
            yield list(p)

    def items(self):  # pragma: no cover - the paged path must be taken instead
        raise AssertionError("items() must not be used when pages() exists")


class _PagedClient:
    def __init__(self, pages):
        self._pages = pages

    def search(self, **kwargs):
        return _PagedSearch(self._pages)


def test_window_search_charges_the_gate_once_per_page():
    items = [FakeItem(f"s{i}", f"https://blob/{i}.tif", _dt.datetime(2024, 7, 1 + i)) for i in range(5)]
    net = _CountingNet()
    d = StacDiscovery("https://fake/stac", ["sentinel-2-l2a"], "pc.test", asset_map={"R": "B04"}, net=net)
    d._client = _PagedClient([items[:2], items[2:4], items[4:]])
    got = d.window_items(["sentinel-2-l2a"], (7.95, 47.35, 8.05, 47.45), (_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 9)))
    assert [i.id for i in got] == [i.id for i in items]
    assert net.gates == 4            # three pages + the closing step; the opened client costs nothing more
