"""End-to-end pipeline shape test using fake blocks. No network."""
from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest

from eodata_fetchers.core.errors import NoDataAvailable, NoScenesInWindow, RateLimited, RequestTooLarge
from eodata_fetchers.core.pipeline import fetch, grid_bbox_4326
from eodata_fetchers.core.spec import ModalitySpec, SourcePlan
from eodata_fetchers.core.types import AssetRef, ImageRequest, StorageKind
from eodata_fetchers.discovery.base import Discovery, DiscoveryQuery
from eodata_fetchers.io.base import Reader
from eodata_fetchers.transforms.base import (
    Phase,
    RasterStack,
    Transform,
    TransformContext,
)
from shapely.geometry import box


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeDiscovery(Discovery):
    def __init__(self, source_id, scenes=None, error=None):
        self.source_id = source_id
        self._scenes = scenes
        self._error = error

    def discover(self, query: DiscoveryQuery):
        if self._error is not None:
            raise self._error
        if self._scenes is not None:
            return self._scenes
        return [
            AssetRef(
                id=f"{self.source_id}-scene",
                source_id=self.source_id,
                datetime=_dt.datetime(2024, 6, 1),
                footprint=box(*query.bbox),
                crs="EPSG:32632",
                native_gsd=10.0,
                assets={"gray": "memory://x"},
                storage=StorageKind.HTTP,
                props={"eo:cloud_cover": 5.0},
            )
        ]


class FakeReader(Reader):
    def __init__(self, value=128):
        self.value = value

    def read(self, asset, bands, target_grid, provenance, *, exact_grid=False):
        h, w = target_grid.height, target_grid.width
        arr = np.full((h, w), self.value, dtype=np.float32)
        provenance.note_resample("fake read (native == target)")
        return RasterStack(
            bands={b: arr.copy() for b in bands},
            crs=target_grid.crs,
            transform=target_grid.transform,
        )


class FakeColorize(Transform):
    phase = Phase.POST_WARP

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        name = stack.band_names()[0]
        g = np.clip(stack.bands[name], 0, 255).astype(np.uint8)
        return RasterStack(
            bands={"R": g, "G": g, "B": g}, crs=stack.crs, transform=stack.transform
        )


def make_spec(*plans, name="fake"):
    return ModalitySpec(name=name, sources=list(plans), default_gsd=10.0)


REQ = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, size=64)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_pipeline_happy_path():
    plan = SourcePlan(
        id="s1", quality="test",
        discovery=FakeDiscovery("s1"), reader=FakeReader(200),
        transforms=[FakeColorize()], bands=["gray"], attribution="© test",
    )
    res = fetch(make_spec(plan), REQ)
    assert res.image.size == (64, 64)
    assert res.image.mode == "RGB"
    assert res.provenance.source_id == "s1"
    assert res.provenance.attribution == "© test"
    assert res.provenance.asset_ids == ["s1-scene"]
    assert res.provenance.n_resamplings == 1
    assert res.image.getpixel((0, 0)) == (200, 200, 200)


def test_pipeline_fails_over_to_next_source():
    bad = SourcePlan(
        id="bad", quality="test",
        discovery=FakeDiscovery("bad", error=RateLimited("429")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    good = SourcePlan(
        id="good", quality="test",
        discovery=FakeDiscovery("good"), reader=FakeReader(50),
        transforms=[FakeColorize()], bands=["gray"],
    )
    res = fetch(make_spec(bad, good), REQ)
    assert res.provenance.source_id == "good"
    assert res.image.getpixel((0, 0)) == (50, 50, 50)


def test_pipeline_fails_over_on_no_scenes():
    empty = SourcePlan(
        id="empty", quality="test",
        discovery=FakeDiscovery("empty", scenes=[]),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    good = SourcePlan(
        id="good", quality="test",
        discovery=FakeDiscovery("good"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"],
    )
    res = fetch(make_spec(empty, good), REQ)
    assert res.provenance.source_id == "good"


def test_pipeline_all_fail_raises_with_reasons():
    p1 = SourcePlan(
        id="p1", quality="t",
        discovery=FakeDiscovery("p1", error=RateLimited("429")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    p2 = SourcePlan(
        id="p2", quality="t",
        discovery=FakeDiscovery("p2", scenes=[]),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    with pytest.raises(NoDataAvailable) as ei:
        fetch(make_spec(p1, p2), REQ)
    reasons = ei.value.reasons
    assert set(reasons) == {"p1", "p2"}
    assert isinstance(reasons["p1"], RateLimited)
    assert isinstance(reasons["p2"], NoScenesInWindow)


def test_pipeline_variant_filtering():
    only_a = SourcePlan(
        id="a", quality="t", discovery=FakeDiscovery("a"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"], variants={"A"},
    )
    only_b = SourcePlan(
        id="b", quality="t", discovery=FakeDiscovery("b"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"], variants={"B"},
    )
    spec = ModalitySpec(
        name="m", sources=[only_a, only_b], variants={"A", "B"}, default_gsd=10.0
    )
    res = fetch(spec, REQ, variant="B")
    assert res.provenance.source_id == "b"


def test_pipeline_degraded_warning_recorded():
    plan = SourcePlan(
        id="grd", quality="grd_degraded",
        discovery=FakeDiscovery("grd"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"],
        degraded_warning="served from GRD; terrain correction degraded",
    )
    res = fetch(make_spec(plan), REQ)
    assert any("GRD" in w for w in res.provenance.warnings)


def test_grid_bbox_4326_contains_request_point():
    from eodata_fetchers.core.geometry import resolve_target_grid

    grid = resolve_target_grid(REQ)
    w, s, e, n = grid_bbox_4326(grid)
    assert w < 8.0 < e
    assert s < 46.0 < n


# --------------------------------------------------------------------------- #
# Fail-over must be total: an unforeseen exception from one source is still
# just one source, while a terminal error must not be retried elsewhere.
# --------------------------------------------------------------------------- #
def test_pipeline_fails_over_on_unexpected_exception():
    boom = SourcePlan(
        id="boom", quality="t",
        discovery=FakeDiscovery("boom", error=ValueError("something odd")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    good = SourcePlan(
        id="good", quality="t",
        discovery=FakeDiscovery("good"), reader=FakeReader(77),
        transforms=[FakeColorize()], bands=["gray"],
    )
    res = fetch(make_spec(boom, good), REQ)
    assert res.provenance.source_id == "good"


def test_pipeline_records_unexpected_exception_in_reasons():
    boom = SourcePlan(
        id="boom", quality="t",
        discovery=FakeDiscovery("boom", error=ValueError("something odd")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    with pytest.raises(NoDataAvailable) as ei:
        fetch(make_spec(boom), REQ)
    assert isinstance(ei.value.reasons["boom"], ValueError)


def test_pipeline_terminal_error_is_not_failed_over():
    from eodata_fetchers.core.errors import InvalidRequest

    bad = SourcePlan(
        id="bad", quality="t",
        discovery=FakeDiscovery("bad", error=InvalidRequest("bad AOI")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    good = SourcePlan(
        id="good", quality="t",
        discovery=FakeDiscovery("good"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"],
    )
    with pytest.raises(InvalidRequest):
        fetch(make_spec(bad, good), REQ)


def test_pipeline_surfaces_build_errors_in_reasons():
    """A source that never made it out of its factory still owes a reason."""
    spec = make_spec()
    spec.build_errors = {"pc.sentinel2_l2a": RuntimeError("no credentials")}
    with pytest.raises(NoDataAvailable) as ei:
        fetch(spec, REQ)
    assert isinstance(ei.value.reasons["pc.sentinel2_l2a"], RuntimeError)


# --------------------------------------------------------------------------- #
# Scene selection, provenance honesty, and the cloud escape hatch
# --------------------------------------------------------------------------- #
def _dated(source_id, name, day, cloud):
    return AssetRef(
        id=name, source_id=source_id, datetime=_dt.datetime(2024, 6, day),
        footprint=box(7, 45, 9, 47), crs="EPSG:32632", native_gsd=10.0,
        assets={"gray": "memory://x"}, storage=StorageKind.HTTP,
        props={"eo:cloud_cover": float(cloud)},
    )


def _plan_with(scenes, max_cloud=None, source_id="s"):
    return SourcePlan(
        id=source_id, quality="t",
        discovery=FakeDiscovery(source_id, scenes=scenes),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
        max_cloud=max_cloud,
    )


OLD_CLEAR = _dated("s", "old-clear", 1, 0.0)
NEW_CLOUDY = _dated("s", "new-cloudy", 20, 40.0)


def test_time_none_serves_the_most_recent_scene():
    plan = _plan_with([OLD_CLEAR, NEW_CLOUDY])
    res = fetch(make_spec(plan), ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64))
    assert res.provenance.asset_ids == ["new-cloudy"]
    assert res.provenance.scene_selection == "latest"


def test_explicit_window_serves_the_clearest_scene():
    plan = _plan_with([OLD_CLEAR, NEW_CLOUDY])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64,
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    res = fetch(make_spec(plan), req)
    assert res.provenance.asset_ids == ["old-clear"]
    assert res.provenance.scene_selection == "least_cloud"


def test_all_scenes_too_cloudy_relaxes_rather_than_failing():
    plan = _plan_with([NEW_CLOUDY], max_cloud=10.0)
    res = fetch(make_spec(plan), REQ)
    assert res.provenance.asset_ids == ["new-cloudy"]
    assert any("relaxed" in w for w in res.provenance.warnings)


def test_relaxation_respects_an_explicit_max_cloud():
    """A threshold the caller set is an instruction, not a default to route around."""
    plan = _plan_with([NEW_CLOUDY], max_cloud=10.0)
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, max_cloud=5.0)
    with pytest.raises(NoDataAvailable):
        fetch(make_spec(plan), req)


def test_relaxation_can_be_switched_off():
    spec = make_spec(_plan_with([NEW_CLOUDY], max_cloud=10.0))
    spec.relax_cloud_if_all_fail = False
    with pytest.raises(NoDataAvailable):
        fetch(spec, REQ)


def test_relaxation_does_not_fire_for_non_cloud_failures():
    """Only TooCloudy earns a second pass; other failures aren't retried."""
    plan = SourcePlan(
        id="s", quality="t",
        discovery=FakeDiscovery("s", error=RateLimited("429")),
        reader=FakeReader(), transforms=[FakeColorize()], bands=["gray"],
        max_cloud=10.0,
    )
    with pytest.raises(NoDataAvailable) as ei:
        fetch(make_spec(plan), REQ)
    assert isinstance(ei.value.reasons["s"], RateLimited)


def test_request_max_cloud_overrides_the_source_default():
    plan = _plan_with([_dated("s", "hazy", 5, 25.0)], max_cloud=90.0)
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, max_cloud=10.0)
    with pytest.raises(NoDataAvailable) as ei:
        fetch(make_spec(plan), req)
    from eodata_fetchers.core.errors import TooCloudy
    assert isinstance(ei.value.reasons["s"], TooCloudy)


def test_upsampling_is_recorded_not_hidden():
    class CoarseReader(FakeReader):
        def read(self, asset, bands, target_grid, provenance, *, exact_grid=False):
            provenance.source_gsd = 250.0        # e.g. GIBS capped at z9
            return super().read(asset, bands, target_grid, provenance,
                                exact_grid=exact_grid)

    plan = SourcePlan(
        id="coarse", quality="t", discovery=FakeDiscovery("coarse"),
        reader=CoarseReader(), transforms=[FakeColorize()], bands=["gray"],
    )
    res = fetch(make_spec(plan), ImageRequest(lat=46.0, lon=8.0, radius_m=5000, gsd=10.0))
    assert res.provenance.source_gsd == 250.0
    assert res.provenance.actual_gsd == pytest.approx(10.0)
    assert any("upsampled" in w for w in res.provenance.warnings)


def test_matching_resolution_produces_no_upsample_warning():
    class MatchedReader(FakeReader):
        def read(self, asset, bands, target_grid, provenance, *, exact_grid=False):
            provenance.source_gsd = 10.0
            return super().read(asset, bands, target_grid, provenance,
                                exact_grid=exact_grid)

    plan = SourcePlan(
        id="ok", quality="t", discovery=FakeDiscovery("ok"), reader=MatchedReader(),
        transforms=[FakeColorize()], bands=["gray"],
    )
    res = fetch(make_spec(plan), ImageRequest(lat=46.0, lon=8.0, radius_m=5000, gsd=10.0))
    assert res.provenance.warnings == []


def test_provenance_reports_ground_gsd_for_a_webmercator_target():
    """EPSG:3857 stores metres inflated by 1/cos(lat); provenance must not.

    Without the conversion a 30 m request at lat 47 reports ~44 m — a 47%
    overstatement of the resolution, in the field meant to be audit-grade.
    """
    plan = SourcePlan(
        id="s", quality="t", discovery=FakeDiscovery("s"), reader=FakeReader(),
        transforms=[FakeColorize()], bands=["gray"],
    )
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=5000.0, gsd=30.0,
                       crs="webmercator")
    res = fetch(make_spec(plan), req)
    assert res.grid.gsd_x > 40.0                      # the raw transform value
    assert res.provenance.actual_gsd == pytest.approx(30.0, rel=1e-2)


# --------------------------------------------------------------------------- #
# Compositing: a frame wider than one scene is filled from the next ones
# --------------------------------------------------------------------------- #
class HalfReader(Reader):
    """Each scene covers half of the grid: id ending in 'L' the left half, 'R' the right half."""

    def __init__(self, value):
        self.value = value

    def read(self, asset, bands, target_grid, provenance, *, exact_grid=False):
        h, w = target_grid.height, target_grid.width
        arr = np.full((h, w), self.value, dtype=np.float32)
        mask = np.zeros((h, w), dtype=bool)
        if asset.id.endswith("L"):
            mask[:, : w // 2] = True
        else:
            mask[:, w // 2:] = True
        arr[~mask] = 0
        return RasterStack(bands={b: arr.copy() for b in bands}, crs=target_grid.crs,
                           transform=target_grid.transform, masks={b: mask.copy() for b in bands})


def test_wide_frame_is_composited_from_several_scenes():
    left, right = _dated("s", "tile-L", 1, 0.0), _dated("s", "tile-R", 1, 10.0)
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", scenes=[left, right]),
                      reader=HalfReader(90), transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64,
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    res = fetch(make_spec(plan), req)
    assert res.provenance.asset_ids == ["tile-L", "tile-R"]          # clearest first, then the gap-filler
    assert res.image.getpixel((0, 0)) == (90, 90, 90)
    assert res.image.getpixel((63, 63)) == (90, 90, 90)
    assert res.provenance.cache["composite_scenes"] == 2


def test_composite_cloud_fraction_is_pixel_weighted():
    left, right = _dated("s", "tile-L", 1, 0.0), _dated("s", "tile-R", 1, 10.0)
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", scenes=[left, right]),
                      reader=HalfReader(90), transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64,
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    p = fetch(make_spec(plan), req).provenance
    assert p.scene_cloud == [0.0, 10.0]                 # aligned with asset_ids
    assert p.scene_shares == [0.5, 0.5]
    assert p.cloud_fraction == 5.0                      # not just the first scene's 0.0


def test_composite_false_serves_one_scene_only():
    left, right = _dated("s", "tile-L", 1, 0.0), _dated("s", "tile-R", 1, 10.0)
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", scenes=[left, right]),
                      reader=HalfReader(90), transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, composite=False,
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    res = fetch(make_spec(plan), req)
    assert res.provenance.asset_ids == ["tile-L"]
    assert res.image.getpixel((63, 63)) == (0, 0, 0)


class HoleyReader(Reader):
    """Scenes with a footprint. ``cover[id]`` is the share of columns, from
    the left, inside the scene; column 5 is a hole inside every scene (NaN on a slope). ``fail`` maps a
    scene id to the error reading it raises."""

    def __init__(self, cover, fail=None):
        self.cover, self.fail, self.reads = cover, fail or {}, []

    def read(self, asset, bands, target_grid, provenance, *, exact_grid=False):
        self.reads.append(asset.id)
        if asset.id in self.fail:
            raise self.fail[asset.id]
        h, w = target_grid.height, target_grid.width
        inside = np.zeros((h, w), dtype=bool)
        inside[:, : round(w * self.cover[asset.id])] = True
        valid = inside.copy()
        valid[:, 5] = False
        arr = np.where(valid, 90, 0).astype(np.float32)
        return RasterStack(bands={b: arr.copy() for b in bands}, crs=target_grid.crs,
                           transform=target_grid.transform, masks={b: valid.copy() for b in bands},
                           footprint=inside)


def _holey_fetch(reader, *names):
    scenes = [_dated("s", n, 1, float(i)) for i, n in enumerate(names)]
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", scenes=scenes),
                      reader=reader, transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64,
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    return fetch(make_spec(plan), req).provenance


def test_holes_inside_the_scene_are_not_composited():
    # The best scene covers the frame; its hole is not chased through the next scenes.
    reader = HoleyReader({"a": 1.0, "b": 1.0})
    p = _holey_fetch(reader, "a", "b")
    assert reader.reads == ["a"] and p.asset_ids == ["a"]
    assert p.cache["nodata_share"] == pytest.approx(1 / 64, abs=1e-4)
    assert p.warnings == []


def test_a_sliver_outside_the_scene_is_composited():
    # One column (1.6%) outside the best scene is a swath edge: filled, however small.
    reader = HoleyReader({"a": 63 / 64, "b": 1.0, "c": 1.0})
    p = _holey_fetch(reader, "a", "b", "c")
    assert reader.reads == ["a", "b"] and p.asset_ids == ["a", "b"]     # b reaches every pixel: stop
    assert p.cache["nodata_share"] == pytest.approx(1 / 64, abs=1e-4)   # the shared hole stays


def test_composite_stops_at_a_spending_cap():
    reader = HoleyReader({"a": 0.5, "b": 1.0, "c": 1.0}, fail={"b": RequestTooLarge("4 paid renders")})
    p = _holey_fetch(reader, "a", "b", "c")
    assert reader.reads == ["a", "b"] and p.asset_ids == ["a"]           # c is never tried
    assert any("composite: stopped before scene b" in w for w in p.warnings)
    assert any("50.0% of the frame is outside every scene" in w for w in p.warnings)


def test_pinned_scenes_skip_discovery():
    left, right = _dated("s", "tile-L", 1, 0.0), _dated("s", "tile-R", 1, 10.0)
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", error=ValueError("discovery must not run")),
                      reader=HalfReader(70), transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, scenes=[left, right],
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30)))
    res = fetch(make_spec(plan), req)
    assert res.provenance.asset_ids == ["tile-L", "tile-R"]
    assert "pinned" in res.provenance.scene_selection
    assert res.image.getpixel((63, 63)) == (70, 70, 70)


def test_pinned_scenes_of_another_source_fail_over():
    foreign = _dated("other", "x", 1, 0.0)
    plan = SourcePlan(id="s", quality="t", discovery=FakeDiscovery("s", error=ValueError("no")),
                      reader=HalfReader(70), transforms=[FakeColorize()], bands=["gray"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, scenes=[foreign])
    with pytest.raises(NoDataAvailable):
        fetch(make_spec(plan), req)


def test_pinned_scene_without_the_plans_band_fails_over_to_the_plan_that_has_it():
    # a Sentinel-1 HH-only scene, listed by inventory() once with the union of the plans' assets: the VV plan
    # must not take it (and fail on the missing band), the HH plan of the same discovery must serve it
    from eodata_fetchers.discovery.stac import StacDiscovery
    hh_only = AssetRef(id="S1_1SSH", source_id="pc.sentinel-1-rtc", datetime=_dt.datetime(2024, 6, 1),
                       footprint=box(7, 45, 9, 47), crs="EPSG:32632", native_gsd=10.0,
                       assets={"hh": "memory://hh"}, storage=StorageKind.HTTP, props={})
    vv = SourcePlan(id="pc.sentinel-1-rtc.vv_mono", quality="t", reader=FakeReader(50), transforms=[FakeColorize()],
                    discovery=StacDiscovery("https://fake/stac", ["sentinel-1-rtc"], "pc.sentinel-1-rtc", asset_map={"vv": "vv"}),
                    bands=["vv"])
    hh = SourcePlan(id="pc.sentinel-1-rtc.hh_mono", quality="t", reader=FakeReader(90), transforms=[FakeColorize()],
                    discovery=StacDiscovery("https://fake/stac", ["sentinel-1-rtc"], "pc.sentinel-1-rtc", asset_map={"hh": "hh"}),
                    bands=["hh"])
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500, size=64, scenes=[hh_only],
                       time=(_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 2)))
    res = fetch(make_spec(vv, hh), req)
    assert res.provenance.source_id == "pc.sentinel-1-rtc.hh_mono"
    assert res.image.getpixel((0, 0)) == (90, 90, 90)


def _prov(clouds, shares):
    from eodata_fetchers.core.types import Provenance
    p = Provenance(source_id="s", quality_tier="t", crs="EPSG:32632", actual_gsd=10.0)
    p.scene_cloud, p.scene_shares = list(clouds), list(shares)
    return p


def test_weighted_cloud_is_unknown_when_unknown_scenes_supply_most_pixels():
    from eodata_fetchers.core.pipeline import _weighted_cloud
    assert _weighted_cloud(_prov([None, 80.0], [0.99, 0.01])) is None     # not the gap-filler's 80
    assert _weighted_cloud(_prov([10.0, None, 30.0], [0.6, 0.1, 0.3])) == 16.67  # known majority: their mean
