"""Offline tests for inventory(): one STAC search per endpoint, split per plan, cache seeded, daily layers by day."""
from __future__ import annotations

import datetime as _dt
import warnings

import pytest
from shapely.geometry import box, mapping

from eodata_fetchers.cache.simple_caches import MetaCache
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.core.errors import InvalidRequest
from eodata_fetchers.core.inventory import inventory
from eodata_fetchers.discovery.stac import matches_filter as _matches_filter
from eodata_fetchers.core.geometry import resolve_target_grid
from eodata_fetchers.core.pipeline import fetch, grid_bbox_4326
from eodata_fetchers.core.spec import ModalitySpec, SourcePlan
from eodata_fetchers.core.types import ImageRequest
from eodata_fetchers.discovery.base import LATEST, DiscoveryQuery, rank_best_scene
from eodata_fetchers.discovery.stac import StacDiscovery
from eodata_fetchers.discovery.wmts import WmtsDiscovery
from tests.test_pipeline import FakeColorize, FakeReader


class _A:
    def __init__(self, href):
        self.href = href


class FakeItem:
    def __init__(self, id, collection, dt, platform="landsat-8"):
        self.id = id; self.collection_id = collection; self.datetime = dt
        self.geometry = mapping(box(7.9, 45.9, 8.1, 46.1))
        self.properties = {"proj:epsg": 32632, "gsd": 10.0, "eo:cloud_cover": 5.0, "platform": platform}
        self.assets = {"B04": _A("https://blob/b04.tif"), "SCL": _A("https://blob/scl.tif"),
                       "red": _A("https://blob/red.tif"), "qa_pixel": _A("https://blob/qa.tif")}


class FakeSearch:
    def __init__(self, items):
        self._items = items

    def items(self):
        return iter(self._items)


class FakeClient:
    def __init__(self, items):
        self._items = items; self.searches = 0; self.last_kwargs = None

    def search(self, **kwargs):
        self.searches += 1; self.last_kwargs = kwargs
        self.calls = getattr(self, "calls", []) + [list(kwargs["collections"])]
        return FakeSearch([i for i in self._items if i.collection_id in kwargs["collections"]])


class Ctx:
    """Just enough of FetcherContext for inventory(): get_modality()."""

    def __init__(self, specs):
        self._specs = specs

    def get_modality(self, name):
        return self._specs[name]


def _spec(name, plan):
    return ModalitySpec(name=name, sources=[plan], default_gsd=10.0)


def test_one_search_per_endpoint_split_per_plan_and_cached(tmp_path):
    client = FakeClient([
        FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
        FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3), platform="landsat-8"),
        FakeItem("l7-a", "landsat-c2-l2", _dt.datetime(2024, 6, 4), platform="landsat-7"),
    ])
    cache = MetaCache(CacheStore(tmp_path / "c"))
    s2 = StacDiscovery("https://fake/stac", ["sentinel-2-l2a"], "pc.sentinel-2-l2a", asset_map={"R": "B04", "SCL": "SCL"}, meta_cache=cache)
    l8 = StacDiscovery("https://fake/stac", ["landsat-c2-l2"], "pc.landsat-c2-l2", asset_map={"R": "red", "qa_pixel": "qa_pixel"},
                       query_filter={"platform": {"in": ["landsat-8", "landsat-9"]}}, meta_cache=cache)
    s2._client = client; l8._client = client
    p_s2 = SourcePlan(id="pc.sentinel-2-l2a", quality="t", discovery=s2, reader=FakeReader(), transforms=[FakeColorize()], bands=["R"])
    p_l8 = SourcePlan(id="pc.landsat-c2-l2", quality="t", discovery=l8, reader=FakeReader(), transforms=[FakeColorize()], bands=["R"])
    ctx = Ctx({"sentinel2_rgb": _spec("sentinel2_rgb", p_s2), "landsat_rgb": _spec("landsat_rgb", p_l8)})
    win = (_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30))

    refs = inventory(46.0, 8.0, 5_000, time=win, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert client.searches == 1                                          # both plans, one request
    assert sorted(client.last_kwargs["collections"]) == ["landsat-c2-l2", "sentinel-2-l2a"]
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"]
    assert [a.id for a in refs["landsat_rgb"]] == ["l8-a"]                # landsat-7 dropped by the plan's own filter
    assert refs["sentinel2_rgb"][0].assets["SCL"] == "https://blob/scl.tif"   # aux QA asset carried

    # the plans' own discovery caches are seeded: the query fetch sends (default limit) makes no request
    q = DiscoveryQuery(bbox=tuple(client.last_kwargs["bbox"]), time=win)
    assert [a.id for a in s2.discover(q)] == ["s2-a"]
    assert [a.id for a in l8.discover(q)] == ["l8-a"]
    assert client.searches == 1
    # and a second inventory over the same AOI/window is served from cache
    inventory(46.0, 8.0, 5_000, time=win, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert client.searches == 1


def test_daily_layers_yield_one_ref_per_day():
    wm = WmtsDiscovery("gibs.modis-terra", "https://gibs/{time}/{z}/{x}/{y}.jpg")
    plan = SourcePlan(id="gibs.modis-terra", quality="t", discovery=wm, reader=FakeReader(), transforms=[FakeColorize()], bands=["rgb"])
    ctx = Ctx({"modis": ModalitySpec(name="modis", sources=[plan], default_size=256)})
    refs = inventory(46.0, 8.0, 5_000, time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 3)), modalities=["modis"], ctx=ctx)
    assert [a.datetime.date().isoformat() for a in refs["modis"]] == ["2024-06-01", "2024-06-02", "2024-06-03"]


def test_filter_evaluator():
    assert _matches_filter({"platform": "landsat-8"}, {"platform": {"in": ["landsat-8", "landsat-9"]}})
    assert not _matches_filter({"platform": "landsat-7"}, {"platform": {"in": ["landsat-8", "landsat-9"]}})
    assert _matches_filter({"eo:cloud_cover": 5}, {"eo:cloud_cover": {"lt": 10}})
    assert not _matches_filter({}, {"eo:cloud_cover": {"lt": 10}})
    assert _matches_filter({"x": 1}, {})


# --------------------------------------------------------------------------- fall-over collections (Sentinel-1)
class S1Item:
    def __init__(self, id, collection, dt, pols, geom=None):
        self.id = id; self.collection_id = collection; self.datetime = dt
        self.geometry = mapping(geom or box(7.0, 45.0, 9.0, 47.0))            # covers the whole AOI by default
        self.properties = {"proj:epsg": 3031, "gsd": 10.0}
        self.assets = {p: _A(f"https://blob/{id}/{p}.tif") for p in pols}


class OneCollectionClient(FakeClient):
    """Planetary Computer: a search may name exactly one collection."""

    def search(self, **kwargs):
        if len(kwargs["collections"]) > 1:
            raise RuntimeError("Search must include exactly one collection")
        return super().search(**kwargs)


def _s1_ctx(client, tmp_path):
    cache = MetaCache(CacheStore(tmp_path / "c"))

    def plan(pid, coll, sid, pol):
        d = StacDiscovery("https://fake/pc", [coll], sid, asset_map={pol: pol}, meta_cache=cache)
        d._client = client
        return SourcePlan(id=pid, quality="t", discovery=d, reader=FakeReader(), transforms=[FakeColorize()], bands=[pol])
    plans = [plan("pc.sentinel-1-rtc.vv_mono", "sentinel-1-rtc", "pc.sentinel-1-rtc", "vv"),
             plan("pc.sentinel-1-rtc.hh_mono", "sentinel-1-rtc", "pc.sentinel-1-rtc", "hh"),
             plan("pc.sentinel-1-grd.vv_mono", "sentinel-1-grd", "pc.sentinel-1-grd", "vv"),
             plan("pc.sentinel-1-grd.hh_mono", "sentinel-1-grd", "pc.sentinel-1-grd", "hh")]
    return Ctx({"sentinel1_rtc": ModalitySpec(name="sentinel1_rtc", sources=plans, default_gsd=10.0)})


WIN = (_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 10))


def test_default_collection_covering_the_aoi_adds_no_search(tmp_path):
    # land: RTC in VV covers the AOI on its acquisition day -> its same-day GRD scene is not listed
    client = FakeClient([S1Item("rtc-vv", "sentinel-1-rtc", _dt.datetime(2024, 6, 3), ["vv", "vh"]),
                         S1Item("grd-vv", "sentinel-1-grd", _dt.datetime(2024, 6, 3), ["vv", "vh"])])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=_s1_ctx(client, tmp_path))
    assert client.searches == 2        # GRD is always searched (RTC can be sparse), its same-day scene not listed
    assert [(a.id, sorted(a.assets)) for a in refs["sentinel1_rtc"]] == [("rtc-vv", ["vv"])]


def test_hh_only_rtc_is_one_ref_with_its_hh_asset_from_one_search(tmp_path):
    client = OneCollectionClient([S1Item("rtc-hh", "sentinel-1-rtc", _dt.datetime(2024, 6, 3), ["hh"])])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=_s1_ctx(client, tmp_path))
    assert client.searches == 2        # VV and HH plans split from one RTC search; GRD searched too
    assert [(a.id, a.source_id, sorted(a.assets)) for a in refs["sentinel1_rtc"]] == [("rtc-hh", "pc.sentinel-1-rtc", ["hh"])]


def test_no_rtc_over_the_aoi_lists_the_grd_fallback(tmp_path):
    # open ocean: no RTC at all -> the GRD collection is searched, its HH scene listed under the GRD source
    client = OneCollectionClient([S1Item("grd-hh", "sentinel-1-grd", _dt.datetime(2024, 6, 4), ["hh", "hv"])])
    ctx = _s1_ctx(client, tmp_path)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=ctx)
    assert client.searches == 2                                          # RTC (empty), then GRD
    assert [(a.id, a.source_id, sorted(a.assets)) for a in refs["sentinel1_rtc"]] == [("grd-hh", "pc.sentinel-1-grd", ["hh"])]
    inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=ctx)
    assert client.searches == 2                                          # the whole answer, fallback included, is cached


def test_partial_rtc_day_also_lists_grd(tmp_path):
    # coast: RTC covers only part of the AOI on its day -> GRD is searched too, both listed
    client = OneCollectionClient([S1Item("rtc-part", "sentinel-1-rtc", _dt.datetime(2024, 6, 3), ["vv"], geom=box(7.0, 45.0, 8.0, 47.0)),
                                  S1Item("grd-full", "sentinel-1-grd", _dt.datetime(2024, 6, 3), ["vv"])])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=_s1_ctx(client, tmp_path))
    assert sorted(a.id for a in refs["sentinel1_rtc"]) == ["grd-full", "rtc-part"]


def test_sparse_rtc_still_lists_grd_on_the_days_it_lacks(tmp_path):
    # Antarctic ice: one RTC scene covers the AOI on its day; GRD has other days. Those days are listed
    # (from GRD); the RTC day keeps only its RTC scene
    client = OneCollectionClient([S1Item("rtc-one", "sentinel-1-rtc", _dt.datetime(2024, 6, 3), ["vv"]),
                                  S1Item("grd-same", "sentinel-1-grd", _dt.datetime(2024, 6, 3), ["vv"]),
                                  S1Item("grd-other", "sentinel-1-grd", _dt.datetime(2024, 6, 9), ["vv"])])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=_s1_ctx(client, tmp_path))
    assert sorted(a.id for a in refs["sentinel1_rtc"]) == ["grd-other", "rtc-one"]


def test_invalid_rtc_footprint_does_not_sink_the_inventory(tmp_path):
    # a self-intersecting footprint makes the cover union raise TopologyException: it is
    # repaired with buffer(0) and the coverage rule still applies (the bowtie leaves part of the AOI uncovered -> GRD)
    from shapely.geometry import Polygon
    bowtie = Polygon([(7.0, 45.0), (9.0, 47.0), (9.0, 45.0), (7.0, 47.0)])
    client = OneCollectionClient([S1Item("rtc-bad", "sentinel-1-rtc", _dt.datetime(2024, 6, 3), ["vv"], geom=bowtie),
                                  S1Item("grd-full", "sentinel-1-grd", _dt.datetime(2024, 6, 3), ["vv"])])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=_s1_ctx(client, tmp_path))
    assert sorted(a.id for a in refs["sentinel1_rtc"]) == ["grd-full", "rtc-bad"]


# --------------------------------------------------------------------------- fetch and inventory share one window entry
class PagedClient(FakeClient):
    """Pages like pystac-client: ``limit`` is a page size, so ``.items()`` returns every match unless ``max_items``
    is set; the ``query`` filter is applied server-side; items come back in server order (unsorted here)."""

    def search(self, **kwargs):
        s = super().search(**kwargs)
        items = [i for i in s.items() if _matches_filter(i.properties, kwargs.get("query"))]
        return FakeSearch(items[:kwargs.get("max_items") or len(items)])


def _s2_l8(client, tmp_path, require_coverage=0.0):
    cache = MetaCache(CacheStore(tmp_path / "c"))
    s2 = StacDiscovery("https://fake/stac", ["sentinel-2-l2a"], "pc.sentinel-2-l2a", asset_map={"R": "B04"}, meta_cache=cache)
    l8 = StacDiscovery("https://fake/stac", ["landsat-c2-l2"], "pc.landsat-c2-l2", asset_map={"R": "red"}, meta_cache=cache)
    s2._client = client; l8._client = client
    plan = lambda d: SourcePlan(id=d.source_id, quality="t", discovery=d, reader=FakeReader(), transforms=[FakeColorize()],
                                bands=["R"], require_coverage=require_coverage)
    ctx = Ctx({"sentinel2_rgb": _spec("sentinel2_rgb", plan(s2)), "landsat_rgb": _spec("landsat_rgb", plan(l8))})
    return s2, l8, ctx


def _aoi(ctx, modality, time):
    """The AOI box inventory() and fetch() both search."""
    spec = ctx.get_modality(modality)
    grid = resolve_target_grid(ImageRequest(lat=46.0, lon=8.0, radius_m=5_000, time=time), spec.default_gsd,
                               spec.default_size, max_pixels=None)
    return grid_bbox_4326(grid)


def _year_of_s2():
    """80 scenes, every third one cloudy, in a shuffled (server) order."""
    items = []
    for i in range(80):
        it = FakeItem(f"s2-{i:02d}", "sentinel-2-l2a", _dt.datetime(2024, 6, 1) - _dt.timedelta(days=4 * i))
        it.properties["eo:cloud_cover"] = 80.0 if i % 3 == 0 else 5.0
        items.append(it)
    return items[1::2] + items[::2]


NEWEST = [f"s2-{i:02d}" for i in range(80)]
CLEAR = [i for k, i in enumerate(NEWEST) if k % 3]
YEAR = (_dt.datetime(2023, 6, 1), _dt.datetime(2024, 6, 2))


def test_fetch_after_inventory_gets_every_scene_from_cache(tmp_path):
    client = PagedClient(_year_of_s2())
    s2, _, ctx = _s2_l8(client, tmp_path)
    refs = inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == NEWEST and client.searches == 1    # all pages, newest first
    bbox = tuple(client.last_kwargs["bbox"])
    # fetch's query (default limit, the plan's ceiling): every scene, not a 50-item page of them; the ceiling is
    # applied when ranking, which keeps every clear one
    refs = s2.discover(DiscoveryQuery(bbox=bbox, time=YEAR, max_cloud=20))
    assert [a.id for a in refs] == NEWEST
    assert [a.id for a in rank_best_scene(refs, max_cloud=20, strategy=LATEST)] == CLEAR
    # the relaxed retry (no ceiling) too
    assert [a.id for a in s2.discover(DiscoveryQuery(bbox=bbox, time=YEAR))] == NEWEST
    assert client.searches == 1


def test_inventory_after_fetch_reuses_its_window_and_keeps_it(tmp_path):
    client = PagedClient(_year_of_s2())
    s2, _, ctx = _s2_l8(client, tmp_path)
    fetch_q = DiscoveryQuery(bbox=_aoi(ctx, "sentinel2_rgb", YEAR), time=YEAR, max_cloud=20)
    assert [a.id for a in s2.discover(fetch_q)] == NEWEST
    assert "query" not in client.last_kwargs                             # the window is searched without a ceiling
    refs = inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == NEWEST and client.searches == 1   # served from fetch's entry
    assert [a.id for a in s2.discover(fetch_q)] == NEWEST and client.searches == 1   # and the entry is intact


def test_inventory_coverage_rule_is_applied_on_read(tmp_path):
    part = FakeItem("s2-part", "sentinel-2-l2a", _dt.datetime(2024, 6, 3))
    part.geometry = mapping(box(7.0, 45.0, 8.0, 47.0))
    client = PagedClient([FakeItem("s2-full", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)), part])
    s2, _, ctx = _s2_l8(client, tmp_path, require_coverage=0.9)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-full"]
    bbox = _aoi(ctx, "sentinel2_rgb", WIN)
    assert [a.id for a in s2.discover(DiscoveryQuery(bbox=bbox, time=WIN))] == ["s2-part", "s2-full"]
    assert [a.id for a in s2.discover(DiscoveryQuery(bbox=bbox, time=WIN, require_coverage=0.9))] == ["s2-full"]
    assert client.searches == 1


# --------------------------------------------------------------------------- cloud ceiling and limit
def test_all_cloudy_stac_window_relaxes_from_the_same_entry(tmp_path):
    """Every scene above the plan's ceiling is TooCloudy, not 'no scenes', so the relaxed retry runs -- on the
    cached window, without a second search."""
    items = _year_of_s2()
    for it in items:
        it.properties["eo:cloud_cover"] = 80.0
    client = PagedClient(items)
    s2, _, ctx = _s2_l8(client, tmp_path)
    spec = ctx.get_modality("sentinel2_rgb")
    spec.sources[0].max_cloud = 20.0
    res = fetch(spec, ImageRequest(lat=46.0, lon=8.0, radius_m=5_000, time=YEAR))
    assert any("relaxed" in w for w in res.provenance.warnings)
    assert client.searches == 1


def test_inventory_needs_a_time_window(tmp_path):
    _, _, ctx = _s2_l8(PagedClient([]), tmp_path)
    with pytest.raises(InvalidRequest):
        inventory(46.0, 8.0, 5_000, time=None, modalities=["sentinel2_rgb"], ctx=ctx)


def test_inventory_limit_is_deprecated_not_an_error(tmp_path):
    _, _, ctx = _s2_l8(PagedClient(_year_of_s2()), tmp_path)
    with pytest.warns(DeprecationWarning):
        refs = inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx, limit=10)
    assert len(refs["sentinel2_rgb"]) == 80                     # ignored: the window lists every scene


def test_inventory_with_the_fetch_gsd_is_a_cache_hit_for_that_fetch(tmp_path):
    client = PagedClient(_year_of_s2())
    _, _, ctx = _s2_l8(client, tmp_path)
    inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx, gsd=30)
    fetch(ctx.get_modality("sentinel2_rgb"), ImageRequest(lat=46.0, lon=8.0, radius_m=5_000, time=YEAR, gsd=30))
    assert client.searches == 1


class OneCollectionClient(PagedClient):
    """An endpoint that, like Planetary Computer, takes one collection per search."""

    def search(self, **kwargs):
        if len(kwargs["collections"]) > 1:
            self.searches += 1
            raise RuntimeError("400 Bad Request: exactly one collection must be specified")
        return super().search(**kwargs)


def test_plan_with_two_collections_on_a_one_collection_endpoint(tmp_path):
    items = [FakeItem("a1", "c1", _dt.datetime(2024, 6, 2)), FakeItem("b1", "c2", _dt.datetime(2024, 6, 1))]
    client = OneCollectionClient(items)
    disc = StacDiscovery("https://one-collection/stac", ["c1", "c2"], "x.c12", asset_map={"R": "B04"},
                         meta_cache=MetaCache(CacheStore(tmp_path / "c")), multi_collection=False)
    disc._client = client
    plan = SourcePlan(id=disc.source_id, quality="t", discovery=disc, reader=FakeReader(),
                      transforms=[FakeColorize()], bands=["R"])
    ctx = Ctx({"m": _spec("m", plan)})
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["m"], ctx=ctx)
    assert [a.id for a in refs["m"]] == ["a1", "b1"]
    assert client.searches == 2                                  # one per collection: never a refused merged one


# --------------------------------------------------------------------------- #
# non-batched (non-STAC) plans: every one is listed, fail-overs included
# --------------------------------------------------------------------------- #
class ListDiscovery:
    """A non-STAC discovery: no batch key, lists its own scenes."""

    def __init__(self, source_id, ids, error=None):
        self.source_id = source_id; self.ids = ids; self.error = error; self.queries = []

    def batch_key(self, query):
        return None

    def inventory(self, query):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        from eodata_fetchers.core.types import AssetRef, StorageKind
        return [AssetRef(i, self.source_id, _dt.datetime(2024, 6, 2), box(*query.bbox), "EPSG:3857", 0.3,
                         {"tile": f"https://t/{i}/{{z}}/{{x}}/{{y}}"}, StorageKind.TILE) for i in self.ids]


def _plan_of(disc):
    return SourcePlan(id=disc.source_id, quality="t", discovery=disc, reader=FakeReader(),
                      transforms=[FakeColorize()], bands=["R"])


def test_non_stac_fail_overs_are_listed_too():
    # three non-STAC plans; the second lists nothing for a window
    a, b, c = (ListDiscovery("a", ["a@2023"]), ListDiscovery("b", []),
               ListDiscovery("c", ["c-1", "c-2"]))
    spec = ModalitySpec(name="d", sources=[_plan_of(d) for d in (a, b, c)], default_gsd=0.5)
    refs = inventory(46.0, 8.0, 500, time=WIN, modalities=["d"], ctx=Ctx({"d": spec}))
    assert sorted(r.id for r in refs["d"]) == ["a@2023", "c-1", "c-2"]
    assert len(a.queries) == len(b.queries) == len(c.queries) == 1


def test_a_failing_non_stac_plan_is_left_out_not_fatal():
    from eodata_fetchers.core.errors import TransientNetwork
    bad, good = ListDiscovery("a", [], error=TransientNetwork("down")), ListDiscovery("c", ["c-1"])
    spec = ModalitySpec(name="d", sources=[_plan_of(bad), _plan_of(good)], default_gsd=0.5)
    refs = inventory(46.0, 8.0, 500, time=WIN, modalities=["d"], ctx=Ctx({"d": spec}))
    assert [r.id for r in refs["d"]] == ["c-1"]


def test_non_stac_refs_do_not_stand_in_for_a_stac_fallback(tmp_path):
    # RTC absent (open ocean): the GRD tier is searched even though a later non-STAC plan lists a scene
    client = FakeClient([S1Item("grd-vv", "sentinel-1-grd", _dt.datetime(2024, 6, 3), ["vv"])])
    ctx = _s1_ctx(client, tmp_path)
    spec = ctx._specs["sentinel1_rtc"]
    extra = ListDiscovery("a.sentinel-1-grd", ["a-1"])
    ctx._specs["sentinel1_rtc"] = ModalitySpec(name=spec.name, sources=list(spec.sources) + [_plan_of(extra)],
                                               default_gsd=10.0)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel1_rtc"], ctx=ctx)
    assert sorted(a.id for a in refs["sentinel1_rtc"]) == ["a-1", "grd-vv"]


# --------------------------------------------------------------------------- #
# declared multi-collection support, concurrent searches
# --------------------------------------------------------------------------- #
def test_planetary_computer_declares_one_collection_per_search(tmp_path):
    from eodata_fetchers.core.context import FetcherContext
    from eodata_fetchers.sources import pc

    with FetcherContext(cache_root=tmp_path / "c") as ctx:
        assert not pc.sentinel2_l2a(ctx).discovery.multi_collection
        assert not pc.landsat_c2l2(ctx).discovery.multi_collection


def test_a_one_collection_endpoint_gets_one_search_per_collection_from_the_start(tmp_path):
    client = OneCollectionClient([FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
                                  FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))])
    s2, l8, ctx = _s2_l8(client, tmp_path)
    s2.multi_collection = l8.multi_collection = False
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert client.searches == 2                                  # no refused merged search first
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"] and [a.id for a in refs["landsat_rgb"]] == ["l8-a"]


class BarrierClient(FakeClient):
    """Every search waits for ``n`` searches to be in flight at once: a sequential caller times out."""

    def __init__(self, items, n):
        import threading
        super().__init__(items)
        self.barrier = threading.Barrier(n, timeout=5)

    def search(self, **kwargs):
        self.barrier.wait()
        return super().search(**kwargs)


def _two_endpoints(tmp_path, client_a, client_b):
    cache = MetaCache(CacheStore(tmp_path / "c"))
    a = StacDiscovery("https://a/stac", ["sentinel-2-l2a"], "a.s2", asset_map={"R": "B04"}, meta_cache=cache)
    b = StacDiscovery("https://b/stac", ["landsat-c2-l2"], "b.l8", asset_map={"R": "red"}, meta_cache=cache)
    a._client, b._client = client_a, client_b
    return Ctx({"sentinel2_rgb": _spec("sentinel2_rgb", _plan_of(a)), "landsat_rgb": _spec("landsat_rgb", _plan_of(b))})


def test_endpoint_groups_are_searched_concurrently(tmp_path):
    items = [FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
             FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))]
    client = BarrierClient(items, 2)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"],
                     ctx=_two_endpoints(tmp_path, client, client))
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"] and [a.id for a in refs["landsat_rgb"]] == ["l8-a"]


def test_one_collection_searches_run_concurrently(tmp_path):
    items = [FakeItem("a1", "c1", _dt.datetime(2024, 6, 2)), FakeItem("b1", "c2", _dt.datetime(2024, 6, 1))]
    client = BarrierClient(items, 2)
    cache = MetaCache(CacheStore(tmp_path / "c"))
    one = StacDiscovery("https://pc/stac", ["c1"], "pc.c1", asset_map={"R": "B04"}, meta_cache=cache, multi_collection=False)
    two = StacDiscovery("https://pc/stac", ["c2"], "pc.c2", asset_map={"R": "B04"}, meta_cache=cache, multi_collection=False)
    one._client = two._client = client
    ctx = Ctx({"m1": _spec("m1", _plan_of(one)), "m2": _spec("m2", _plan_of(two))})
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["m1", "m2"], ctx=ctx)
    assert [a.id for a in refs["m1"]] == ["a1"] and [a.id for a in refs["m2"]] == ["b1"]


def test_a_failing_search_leaves_the_rest_of_the_inventory(tmp_path):
    class Down(FakeClient):
        def search(self, **kwargs):
            raise RuntimeError("503 Service Unavailable")

    good = FakeClient([FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))])
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"],
                     ctx=_two_endpoints(tmp_path, Down([]), good))
    assert refs["sentinel2_rgb"] == []
    assert [a.id for a in refs["landsat_rgb"]] == ["l8-a"]


def test_refs_are_listed_unsigned_and_sign_only_for_a_download(tmp_path):
    """Listing needs no signer: a missing planetary-computer package (or a token
    outage) only fails a download, where the fetch fails over."""
    from eodata_fetchers.core.errors import AuthError

    class NoSigner:
        def sign(self, href):
            raise AuthError("planetary-computer package not installed")

    client = FakeClient([FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
                         FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))])
    s2, _, ctx = _s2_l8(client, tmp_path)
    s2.signer = NoSigner()
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"] and [a.id for a in refs["landsat_rgb"]] == ["l8-a"]
    with pytest.raises(AuthError):
        refs["sentinel2_rgb"][0].href(next(iter(refs["sentinel2_rgb"][0].assets)))


# --------------------------------------------------------------------------- #
# date windows, per-plan errors, refused merges, shared fall-back searches
# --------------------------------------------------------------------------- #
def test_daily_layers_take_a_window_of_dates_or_strings():
    wm = WmtsDiscovery("gibs.modis-terra", "https://gibs/{time}/{z}/{x}/{y}.jpg")
    plan = SourcePlan(id="gibs.modis-terra", quality="t", discovery=wm, reader=FakeReader(), transforms=[FakeColorize()], bands=["rgb"])
    ctx = Ctx({"modis": ModalitySpec(name="modis", sources=[plan], default_size=256)})
    for win in [(_dt.date(2024, 6, 1), _dt.date(2024, 6, 3)), ("2024-06-01", "2024-06-03")]:
        refs = inventory(46.0, 8.0, 5_000, time=win, modalities=["modis"], ctx=ctx)
        assert [a.datetime.date().isoformat() for a in refs["modis"]] == ["2024-06-01", "2024-06-02", "2024-06-03"]


def test_an_unexpected_error_in_one_listed_plan_leaves_the_others():
    broken = ListDiscovery("broken.src", ["x"], error=AttributeError("bug"))
    ok = ListDiscovery("ok.src", ["y"])
    ctx = Ctx({"a": ModalitySpec(name="a", sources=[_plan_of(broken)], default_gsd=10.0),
               "b": ModalitySpec(name="b", sources=[_plan_of(ok)], default_gsd=10.0)})
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["a", "b"], ctx=ctx)
    assert refs["a"] == [] and [r.id for r in refs["b"]] == ["y"]


def test_a_refused_merged_search_is_retried_per_collection_and_remembered(tmp_path):
    client = OneCollectionClient([FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
                                  FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))])
    s2, l8, ctx = _s2_l8(client, tmp_path)                      # not declared one-collection
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"] and [a.id for a in refs["landsat_rgb"]] == ["l8-a"]
    assert client.searches == 3                                  # refused merged search, then one per collection
    assert not s2.multi_collection and not l8.multi_collection


def test_two_modalities_falling_back_to_one_collection_share_the_search(tmp_path):
    import threading

    from eodata_fetchers.io.net import NetClient

    class SlowClient(FakeClient):
        def search(self, **kwargs):
            if kwargs["collections"] == ["sentinel-1-grd"]:
                threading.Event().wait(0.3)                      # both fall-backs are in flight together
            return super().search(**kwargs)

    client = SlowClient([S1Item("grd-hh", "sentinel-1-grd", _dt.datetime(2024, 6, 4), ["hh", "vv"])])
    net = NetClient()
    specs = {}
    for name in ("s1_a", "s1_b"):
        plans = _s1_ctx(client, tmp_path / name).get_modality("sentinel1_rtc").sources
        for p in plans:
            p.discovery.net = net
        specs[name] = ModalitySpec(name=name, sources=plans, default_gsd=10.0)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["s1_a", "s1_b"], ctx=Ctx(specs))
    assert [a.id for a in refs["s1_a"]] == [a.id for a in refs["s1_b"]] == ["grd-hh"]
    grd = [k for k in client.calls if k == ["sentinel-1-grd"]]
    assert len(grd) == 1


def test_a_transient_failure_of_a_merged_search_is_not_remembered_as_a_refusal(tmp_path):
    class BlipClient(PagedClient):
        def search(self, **kwargs):
            if len(kwargs["collections"]) > 1:
                self.searches += 1
                raise RuntimeError("Read timed out")
            return super().search(**kwargs)

    client = BlipClient([FakeItem("s2-a", "sentinel-2-l2a", _dt.datetime(2024, 6, 2)),
                         FakeItem("l8-a", "landsat-c2-l2", _dt.datetime(2024, 6, 3))])
    s2, l8, ctx = _s2_l8(client, tmp_path)
    refs = inventory(46.0, 8.0, 5_000, time=WIN, modalities=["sentinel2_rgb", "landsat_rgb"], ctx=ctx)
    assert [a.id for a in refs["sentinel2_rgb"]] == ["s2-a"] and [a.id for a in refs["landsat_rgb"]] == ["l8-a"]
    assert s2.multi_collection and l8.multi_collection


# --------------------------------------------------------------------------- #
def test_retry_transient_waits_out_rate_limits_then_raises(monkeypatch):
    from eodata_fetchers.core import inventory as inv
    from eodata_fetchers.core.errors import RateLimited, Misconfigured
    waits = []
    monkeypatch.setattr(inv, "RETRY_WAITS_S", (1, 2))
    monkeypatch.setattr(inv.time, "sleep", lambda s: waits.append(s))
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RateLimited("429")
        return "ok"
    assert inv._retry_transient(flaky, "x") == "ok" and waits == [1, 2]

    def hopeless():
        raise RateLimited("429")
    with pytest.raises(RateLimited):
        inv._retry_transient(hopeless, "x")

    def broken():
        raise Misconfigured("bad request")
    waits.clear()
    with pytest.raises(Misconfigured):
        inv._retry_transient(broken, "x")
    assert waits == []                  # a permanent failure is not retried


def test_seed_times_make_the_later_dated_fetches_cache_hits(tmp_path):
    items = _year_of_s2()
    when = {i.id: i.datetime for i in items}
    client = PagedClient(items)
    s2, _, ctx = _s2_l8(client, tmp_path)
    inside = [_dt.datetime(2024, 5, 28, 12), _dt.datetime(2024, 1, 9, 12)]       # scene days (every 4th from 06-01)
    edge = _dt.datetime(2024, 6, 2, 12)                                  # its +/-1 day reaches past YEAR's end
    inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx, seed_times=inside + [edge])
    assert client.searches == 1
    bbox = _aoi(ctx, "sentinel2_rgb", YEAR)
    for t in inside:
        lo, hi = t - _dt.timedelta(days=1), t + _dt.timedelta(days=1)
        got = [a.id for a in s2.discover(DiscoveryQuery(bbox=bbox, time=t, max_cloud=20))]
        assert got == [i for i in NEWEST if lo <= when[i] <= hi] and got     # what its own search would list
    assert client.searches == 1                                          # no request for the seeded dates
    got = [a.id for a in s2.discover(DiscoveryQuery(bbox=bbox, time=edge))]
    lo, hi = edge - _dt.timedelta(days=1), edge + _dt.timedelta(days=1)
    assert got == [i for i in NEWEST if lo <= when[i] <= hi]
    # quantized (stac.QUANT_DEG): the inventory searched whole months over the snapped box, so the day past YEAR's
    # end is inside June 2024, which is cached: no request
    assert client.searches == 1


def test_seed_times_reach_the_cache_through_a_fetch(tmp_path):
    client = PagedClient(_year_of_s2())
    s2, _, ctx = _s2_l8(client, tmp_path)
    t = _dt.datetime(2024, 5, 28, 12)
    inventory(46.0, 8.0, 5_000, time=YEAR, modalities=["sentinel2_rgb"], ctx=ctx, seed_times=[t])
    res = fetch(ctx.get_modality("sentinel2_rgb"), ImageRequest(lat=46.0, lon=8.0, radius_m=5_000, time=t))
    assert res.provenance.asset_ids == ["s2-01"] and client.searches == 1


def test_quantized_windows_share_one_search_across_boxes_and_days(tmp_path):
    """Different boxes inside one QUANT_DEG cell and different days of one month are answered from one month
    entry: one search, and each answer is exactly what its own search would list."""
    items = _year_of_s2()
    when = {i.id: i.datetime for i in items}
    client = PagedClient(items)
    s2, _, ctx = _s2_l8(client, tmp_path)
    bbox = _aoi(ctx, "sentinel2_rgb", YEAR)
    w, s, e, n = bbox
    other = (w + 0.001, s + 0.001, e - 0.001, n - 0.001)          # a slightly different box in the same cell
    for b, t in [(bbox, _dt.datetime(2024, 5, 28, 12)), (other, _dt.datetime(2024, 5, 4, 12)),
                 (other, (_dt.datetime(2024, 5, 1), _dt.datetime(2024, 5, 31, 23, 59)))]:
        got = [a.id for a in s2.discover(DiscoveryQuery(bbox=b, time=t))]
        lo, hi = (t - _dt.timedelta(days=1), t + _dt.timedelta(days=1)) if isinstance(t, _dt.datetime) else t
        assert got == [i for i in NEWEST if lo <= when[i] <= hi] and got
    assert client.searches == 1


def test_quantized_cells_are_shared_by_boxes_of_any_size(tmp_path):
    """Entries are per QUANT_DEG cell and month: a small box inside an area a big box already searched reuses its
    cells (no request), and each answer is what its own search would list."""
    items = _year_of_s2()
    when = {i.id: i.datetime for i in items}
    client = PagedClient(items)
    s2, _, ctx = _s2_l8(client, tmp_path)
    w, s, e, n = _aoi(ctx, "sentinel2_rgb", YEAR)
    big = (w - 0.6, s - 0.6, e + 0.6, n + 0.6)
    month = (_dt.datetime(2024, 5, 1), _dt.datetime(2024, 5, 31, 23, 59))
    got = [a.id for a in s2.discover(DiscoveryQuery(bbox=big, time=month))]
    assert got == [i for i in NEWEST if month[0] <= when[i] <= month[1]] and got
    assert client.searches == 1
    t = _dt.datetime(2024, 5, 4, 12)
    got = [a.id for a in s2.discover(DiscoveryQuery(bbox=(w, s, e, n), time=t))]
    assert got == [i for i in NEWEST if t - _dt.timedelta(days=1) <= when[i] <= t + _dt.timedelta(days=1)] and got
    assert client.searches == 1                    # the small box's cells were stored by the big box's search


def test_an_invalid_footprint_is_kept_not_an_error():
    """A self-intersecting footprint (GEOS TopologyException on intersects) is repaired or kept."""
    from shapely.geometry import Polygon, box as _box
    from eodata_fetchers.discovery.stac import _overlaps
    bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2), (0, 0)])       # invalid: crosses itself
    assert _overlaps(bowtie, _box(0.5, 0.5, 1.5, 1.5)) is True
    assert _overlaps(None, _box(0, 0, 1, 1)) is True
    assert _overlaps(_box(5, 5, 6, 6), _box(0, 0, 1, 1)) is False


def test_polar_boxes_keep_the_exact_search():
    """Beyond QUANT_MAX_ABS_LAT a window query is not quantized."""
    from eodata_fetchers.discovery.stac import StacDiscovery
    from eodata_fetchers.discovery.base import DiscoveryQuery as Q
    d = StacDiscovery("https://x/stac", ["c"], "test.src")
    win = (_dt.datetime(2024, 5, 1), _dt.datetime(2024, 5, 31))
    assert d._quant_parts(Q(bbox=(86.0, -66.6, 87.6, -65.9), time=win)) is None
    assert d._quant_parts(Q(bbox=(8.0, 46.0, 8.2, 46.2), time=win)) is not None
