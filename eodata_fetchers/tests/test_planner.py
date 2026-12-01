"""Cross-request batch planner: dry run, grouping, merged execution. No network."""
from __future__ import annotations


import pytest
from pyproj import Transformer

from eodata_fetchers.cache.block_cache import BlockCache, BlockCachePolicy
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.planner import cluster_cells
from eodata_fetchers.core.spec import ModalitySpec, SourcePlan
from eodata_fetchers.core.types import ImageRequest, Provenance
from eodata_fetchers.io.cog import CogWindowReader
from eodata_fetchers.io.tiles import TileReader

from .test_cog_reader import CRS, GSD, H, ORIGIN_X, ORIGIN_Y, W, _asset, cog  # noqa: F401

CELL = 256
INV = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


class OneScene:
    def __init__(self, asset):
        self.asset = asset
        self.source_id = asset.source_id
        self.calls = 0

    def discover(self, query):
        self.calls += 1
        return [self.asset]


class CountingReader(CogWindowReader):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fetches = []

    def _fetch_fn(self, asset, band, header, ov_idx):
        raw = super()._fetch_fn(asset, band, header, ov_idx)

        def fetch(w):
            self.fetches.append(w)
            return raw(w)

        return fetch


def _req(dx_m, dy_m, radius=500.0, gsd=10.0, **kw):
    lon, lat = INV.transform(ORIGIN_X + dx_m, ORIGIN_Y - dy_m)
    return ImageRequest(lat=lat, lon=lon, radius_m=radius, gsd=gsd, **kw)


@pytest.fixture
def setup(cog, tmp_path):
    path, _ = cog
    ctx = FetcherContext(cache_root=tmp_path / "c")
    reader = CountingReader(BlockCache(ctx.store, BlockCachePolicy(cell_px=CELL)))
    asset = _asset(path)
    disc = OneScene(asset)
    sp = SourcePlan(id="test", quality="t", discovery=disc, reader=reader,
                    transforms=[], bands=["gray"])
    ctx._specs["m"] = ModalitySpec(name="m", sources=[sp], default_gsd=10.0)
    yield ctx, reader, disc, asset
    ctx.close()


def test_overlapping_requests_share_one_group_and_cells(setup):
    ctx, reader, _, _ = setup
    # Two 100x100 px AOIs 30 px apart in the middle of cell (4,4)..(5,5).
    reqs = [_req(10_000, 10_000), _req(10_300, 10_000)]
    plan = ctx.plan("m", reqs)
    assert len(plan.groups) == 1
    g = next(iter(plan.groups.values()))
    assert g.requests == {0, 1}
    assert g.missing == g.cells and len(g.cells) >= 1
    assert plan.est_bytes == len(g.cells) * CELL * CELL * 2      # uint16, interior cells
    assert not reader.fetches                                     # dry run: no pixels
    assert "to fetch" in plan.summary()


def test_execute_merges_reads_and_later_fetches_hit(setup):
    ctx, reader, _, asset = setup
    reqs = [_req(10_000, 10_000), _req(10_300, 10_000), _req(10_000, 10_300)]
    plan = ctx.plan("m", reqs)
    assert plan.reads == 1
    stats = plan.execute()
    assert stats["reads"] == 1 and not stats["errors"]
    assert len(reader.fetches) == 1

    again = ctx.plan("m", reqs)
    assert again.cells_missing == 0 and again.est_bytes == 0 and again.reads == 0
    from eodata_fetchers.core.geometry import resolve_target_grid
    prov = Provenance("t", "t")
    reader.read(asset, ["gray"], resolve_target_grid(reqs[1], 10.0), prov)
    assert prov.cache["misses"] == 0
    assert len(reader.fetches) == 1


def test_scattered_requests_are_split_into_separate_reads(setup):
    ctx, reader, _, _ = setup
    reqs = [_req(1_000, 1_000), _req(19_000, 19_000)]        # opposite corners
    plan = ctx.plan("m", reqs)
    assert plan.reads == 2
    plan.execute()
    assert len(reader.fetches) == 2
    for c, r, w, h in reader.fetches:
        assert w <= 2 * CELL and h <= 2 * CELL                 # no corner-to-corner read


def test_an_unexpected_error_in_one_read_is_recorded_not_raised(setup, monkeypatch):
    ctx, reader, _, _ = setup
    plan = ctx.plan("m", [_req(1_000, 1_000), _req(19_000, 19_000)])
    assert plan.reads == 2

    def warm(read, cells, stats=None):
        raise RuntimeError("corrupt tile")              # not a FailOverError

    monkeypatch.setattr(reader, "warm", warm)
    stats = plan.execute()
    assert len(stats["errors"]) == 2


def test_pinned_scenes_skip_discovery(setup):
    ctx, _, disc, asset = setup
    plan = ctx.plan("m", [_req(10_000, 10_000, scenes=[asset])])
    assert disc.calls == 0 and len(plan.groups) == 1


def test_request_outside_the_asset_is_unplanned(setup):
    ctx, _, _, _ = setup
    plan = ctx.plan("m", [_req(-50_000, -50_000)])
    assert not plan.groups and plan.unplanned and plan.unplanned[0][0] == 0


def test_non_cog_sources_are_reported_not_planned(setup, tmp_path):
    ctx, _, disc, _ = setup
    tiles = SourcePlan(id="tiles", quality="t", discovery=disc,
                       reader=TileReader.__new__(TileReader), transforms=[])
    ctx._specs["t"] = ModalitySpec(name="t", sources=[tiles], default_gsd=10.0)
    plan = ctx.plan("t", [_req(10_000, 10_000)])
    assert plan.unplanned == [(0, "tiles: TileReader is not planned")]


def test_background_execute_returns_a_handle(setup):
    ctx, reader, _, _ = setup
    h = ctx.plan("m", [_req(10_000, 10_000)]).execute(background=True)
    h.wait(timeout=10)
    assert h.done() and len(reader.fetches) == 1


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #
def test_cluster_contiguous_block_is_one_read():
    cells = [(x, y) for x in range(3) for y in range(2)]
    assert cluster_cells(cells) == [sorted(cells)]


def test_cluster_far_apart_cells_split():
    assert cluster_cells([(0, 0), (10, 10)]) == [[(0, 0)], [(10, 10)]]


def test_cluster_keeps_every_cell_and_each_cluster_half_full():
    cells = {(0, 0), (1, 0), (0, 1), (9, 0), (9, 1), (5, 8), (0, 9)}
    out = cluster_cells(cells)
    assert sorted(c for cl in out for c in cl) == sorted(cells)
    for cl in out:
        xs, ys = [c[0] for c in cl], [c[1] for c in cl]
        area = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
        assert len(cl) / area >= 0.5


def test_cluster_empty():
    assert cluster_cells([]) == []


# --------------------------------------------------------------------------- #
# store.contains / warm_cells
# --------------------------------------------------------------------------- #
def test_store_contains(tmp_path, monkeypatch):
    from eodata_fetchers.cache import store as store_mod
    t = [1_000_000.0]
    monkeypatch.setattr(store_mod, "_now", lambda: t[0])
    shared = tmp_path / "shared"
    a = CacheStore(tmp_path / "a", blob_root=shared)
    b = CacheStore(tmp_path / "b", blob_root=shared)
    a.put("meta", "q", b"x", ttl=60)
    a.put("block", "cell", b"y")
    assert a.contains("meta", "q") and b.contains("meta", "q")
    assert b.contains("block", "cell")
    assert not a.contains("meta", "nope")
    t[0] += 120
    assert not a.contains("meta", "q") and not b.contains("meta", "q")
    assert a.contains("block", "cell")


def test_warm_cells_fetches_only_missing(tmp_path):
    import numpy as np

    bc = BlockCache(CacheStore(tmp_path / "c"), BlockCachePolicy(cell_px=10))
    calls = []

    def fetch(w):
        calls.append(w)
        return np.ones((w[3], w[2]), np.uint8)

    bc.warm_cells("a", "b", 1, [(0, 0), (1, 0)], fetch, asset_size=(100, 100))
    assert calls == [(0, 0, 20, 10)]
    stats = {}
    bc.warm_cells("a", "b", 1, [(0, 0), (1, 0), (2, 0)], fetch, asset_size=(100, 100),
                  stats=stats)
    assert calls[1] == (20, 0, 10, 10)
    assert stats["hits"] == 2 and stats["misses"] == 1


def test_estimate_counts_the_whole_merged_read(setup):
    # est_bytes must count more than the missing cells: a merged read pulls
    # its whole bounding box.
    ctx, _, _, _ = setup
    plan = ctx.plan("m", [_req(10_000, 10_000)])
    g = next(iter(plan.groups.values()))
    g.missing = {(0, 0), (1, 1)}                       # 50 % fill: one 2x2 read
    assert g.clusters() == [[(0, 0), (1, 1)]]
    assert g.est_bytes == 4 * CELL * CELL * 2
    g.missing = {(0, 0)}
    assert g.est_bytes == CELL * CELL * 2


def test_plan_picks_the_scene_fetch_reads(setup):
    # The planner and the pipeline must rank a scene with no footprint alike,
    # or the plan could warm a scene fetch() never reads.
    import dataclasses

    from eodata_fetchers.core.pipeline import _candidates
    from eodata_fetchers.discovery.base import strategy_for

    from shapely.geometry import box

    ctx, reader, _, asset = setup
    asset = dataclasses.replace(asset, footprint=box(7.7, 47.6, 8.0, 47.9))   # covers the AOI
    nofp = dataclasses.replace(asset, id="nofp", footprint=None)

    class Scenes(OneScene):
        def discover(self, query):
            return [nofp, asset]

    sp = SourcePlan(id="test", quality="t", discovery=Scenes(asset), reader=reader,
                    transforms=[], bands=["gray"], rank_by_coverage=True)
    ctx._specs["cov"] = ModalitySpec(name="cov", sources=[sp], default_gsd=10.0)
    plan = ctx.plan("cov", [_req(10_000, 10_000)])
    assert plan.assets == {"synthetic"}
    assert _candidates(sp, [nofp, asset], None, strategy_for(None),
                       (7.79, 47.75, 7.81, 47.76))[0] is asset


def test_clusters_are_computed_once_per_missing_set(setup):
    ctx, _, _, _ = setup
    g = next(iter(ctx.plan("m", [_req(10_000, 10_000)]).groups.values()))
    assert g.clusters() is g.clusters()
    before = g.clusters()
    g.missing = set(g.missing) | {(0, 0)}
    assert g.clusters() is not before and [(0, 0)] in g.clusters()


# --------------------------------------------------------------------------- #
# parallel execute
# --------------------------------------------------------------------------- #
class BarrierReader(CountingReader):
    """Each batched read waits until ``n`` are in flight (a serial execute times out),
    and records whether it ran at background priority."""

    def __init__(self, *a, n=2, **k):
        import threading
        super().__init__(*a, **k)
        self.barrier = threading.Barrier(n, timeout=5)
        self.background = []

    def _fetch_fn(self, asset, band, header, ov_idx):
        from eodata_fetchers.io.net import is_background
        raw = super()._fetch_fn(asset, band, header, ov_idx)

        def fetch(w):
            self.background.append(is_background())
            self.barrier.wait()
            return raw(w)

        return fetch


@pytest.mark.parametrize("background", [False, True])
def test_execute_runs_reads_in_parallel_with_exact_stats(setup, background):
    ctx, _, _, asset = setup
    reader = BarrierReader(BlockCache(ctx.store, BlockCachePolicy(cell_px=CELL)))
    ctx.get_modality("m").sources[0].reader = reader
    reqs = [_req(1_000, 1_000), _req(19_000, 19_000)]           # two separate reads
    plan = ctx.plan("m", reqs)
    assert plan.reads == 2
    if background:
        h = plan.execute(background=True)
        h.wait(timeout=20)
        assert h.done()
    else:
        stats = plan.execute()
        assert stats["reads"] == 2 and stats["misses"] == plan.cells_missing and not stats["errors"]
    assert len(reader.fetches) == 2
    assert reader.background == [background] * 2               # workers keep the caller's priority
    assert ctx.plan("m", reqs).cells_missing == 0
