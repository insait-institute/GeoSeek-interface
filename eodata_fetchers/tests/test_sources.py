"""Tests for the modality registry and source factories."""
from __future__ import annotations


import pytest

from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.errors import NoDataAvailable, RateLimited
from eodata_fetchers.core.registry import MODALITIES_REGISTRY, list_modalities
from eodata_fetchers.core.spec import ModalitySpec, SourcePlan
from eodata_fetchers.sources import gibs, pc


@pytest.fixture
def ctx(tmp_path):
    return FetcherContext(cache_root=tmp_path / "cache", prefetch=False)


# --------------------------------------------------------------------------- #
# single modality registry
# --------------------------------------------------------------------------- #
def test_expected_modalities_registered():
    assert set(list_modalities("raster")) == {
        "sentinel2_rgb", "landsat_rgb", "sentinel1_rtc", "modis", "viirs",
    }


def test_registry_entries_have_kind_and_callable():
    for name, entry in MODALITIES_REGISTRY.items():
        assert entry.kind == "raster"
        assert callable(entry.call)
        assert callable(entry.builder)


# --------------------------------------------------------------------------- #
# source factories (imported directly, no registry)
# --------------------------------------------------------------------------- #
def test_source_factory_builds_sourceplan(ctx):
    plan = pc.sentinel2_l2a(ctx)
    assert isinstance(plan, SourcePlan)
    assert plan.id == "pc.sentinel-2-l2a"
    assert plan.transforms and plan.bands


def test_gibs_factory_builds(ctx):
    assert gibs.modis_terra(ctx).id == "gibs.modis-terra"


# --------------------------------------------------------------------------- #
# modality composition
# --------------------------------------------------------------------------- #
def test_all_raster_modalities_build(ctx):
    for name in list_modalities("raster"):
        spec = ctx.get_modality(name)
        assert isinstance(spec, ModalitySpec)
        assert spec.sources


def test_modis_viirs_are_gibs(ctx):
    assert [s.id for s in ctx.get_modality("modis").sources] == ["gibs.modis-terra"]
    assert [s.id for s in ctx.get_modality("viirs").sources] == ["gibs.viirs-noaa20"]


def test_s2_sources(ctx):
    assert [s.id for s in ctx.get_modality("sentinel2_rgb").sources_for("l2a")] == ["pc.sentinel-2-l2a"]


def test_s1_variant_routing(ctx):
    spec = ctx.get_modality("sentinel1_rtc")
    assert spec.default_variant == "vv_mono"
    mono = [s.id for s in spec.sources_for("vv_mono")]
    vh = [s.id for s in spec.sources_for("vv_vh")]
    assert mono[0] == "pc.sentinel-1-rtc.vv_mono"
    assert vh[0] == "pc.sentinel-1-rtc.vv_vh"


def test_s1_hh_is_a_fallback_only(ctx):
    """HH sits behind VV and never changes what a VV scene is served with.

    Polar/sea-ice scenes carry only an ``hh`` asset, so the VV plans fail the
    reader's band check and the chain advances. That must stay a *fall-back*:
    first place in the mono chain, the asset map and the bands read for a VV
    scene all have to be exactly what they are without the HH plan (the asset map
    is part of the discovery cache key, so widening it would silently invalidate
    every cached VV search).
    """
    spec = ctx.get_modality("sentinel1_rtc")
    mono = [s.id for s in spec.sources_for("vv_mono")]
    assert mono.index("pc.sentinel-1-rtc.hh_mono") > mono.index("pc.sentinel-1-rtc.vv_mono")
    # The dual-pol variant can't be served by a single-pol scene at all.
    assert "pc.sentinel-1-rtc.hh_mono" not in [s.id for s in spec.sources_for("vv_vh")]

    vv = [s for s in spec.sources if s.id == "pc.sentinel-1-rtc.vv_mono"][0]
    assert vv.bands == ["vv"]
    assert vv.discovery.asset_map == {"vv": "vv", "vh": "vh"}
    assert vv.require_coverage == 0.0

    hh = [s for s in spec.sources if s.id == "pc.sentinel-1-rtc.hh_mono"][0]
    assert hh.bands == ["hh"]
    assert hh.discovery.asset_map == {"hh": "hh"}
    assert hh.require_coverage == 0.5


def test_s1_grd_is_the_last_resort(ctx):
    """GRD sits behind every RTC plan and changes nothing where RTC exists.

    PC produces RTC essentially over land, so open ocean has acquisitions but no RTC. GRD fills
    exactly that gap -- which means it must never be reached first, or a land request would
    silently switch from terrain-corrected gamma-naught to uncalibrated amplitude.
    """
    spec = ctx.get_modality("sentinel1_rtc")
    mono = [s.id for s in spec.sources_for("vv_mono")]
    last_rtc = max(i for i, sid in enumerate(mono) if sid.startswith("pc.sentinel-1-rtc"))
    first_grd = min(i for i, sid in enumerate(mono) if sid.startswith("pc.sentinel-1-grd"))
    assert first_grd > last_rtc

    grd = [s for s in spec.sources if s.id.startswith("pc.sentinel-1-grd")]
    assert {s.id for s in grd} == {"pc.sentinel-1-grd.hh_mono", "pc.sentinel-1-grd.vv_mono"}
    for plan in grd:
        pol = plan.bands[0]
        assert plan.quality == "grd_degraded" and plan.degraded_warning
        assert plan.discovery.asset_map == {pol: pol}      # own key: cannot disturb RTC's cache
        assert plan.require_coverage == 0.5
        # Uncalibrated amplitude: 20*log10 and a per-scene percentile stretch, never the fixed
        # dB window the RTC chains use.
        kinds = [type(t).__name__ for t in plan.transforms]
        assert "AmplitudeToDb" in kinds and "LinearToDb" not in kinds
        stretch = next(t for t in plan.transforms if type(t).__name__ == "Stretch")
        assert stretch.mode == "percentile"


def test_unknown_modality_raises(ctx):
    with pytest.raises(KeyError):
        ctx.get_modality("nope")




class FakeReader:
    def fetch_all(self, items, host_key, size=None):
        return list(items)


# --------------------------------------------------------------------------- #
# A source factory that raises (missing optional dep, absent credential) must
# degrade the priority chain, not take the whole modality down before the
# pipeline's fail-over ever runs.
# --------------------------------------------------------------------------- #
def _exploding_factory(ctx):
    raise RuntimeError("optional dependency missing")


def test_modality_builds_despite_a_failing_source_factory(ctx):
    from eodata_fetchers.core.registry import raster_modality

    raster_modality("_broken_first", default_gsd=10.0,
                    sources=[_exploding_factory, pc.sentinel2_l2a])
    try:
        spec = ctx.get_modality("_broken_first")
        assert [p.id for p in spec.sources] == ["pc.sentinel-2-l2a"]
        assert "test_sources._exploding_factory" in spec.build_errors
        assert isinstance(
            spec.build_errors["test_sources._exploding_factory"], RuntimeError
        )
    finally:
        MODALITIES_REGISTRY.pop("_broken_first", None)


def test_build_error_is_reported_when_nothing_else_serves(ctx):
    from eodata_fetchers.core.registry import raster_modality
    from eodata_fetchers.core.types import ImageRequest

    raster_modality("_all_broken", default_gsd=10.0, sources=[_exploding_factory])
    try:
        with pytest.raises(NoDataAvailable) as ei:
            ctx.fetch("_all_broken", ImageRequest(lat=47.4, lon=8.5,
                                                  radius_m=500.0, size=32))
        assert isinstance(
            ei.value.reasons["test_sources._exploding_factory"], RuntimeError
        )
    finally:
        MODALITIES_REGISTRY.pop("_all_broken", None)


def test_pc_signer_construction_is_inert(monkeypatch):
    """PCSigner must not import planetary-computer until it actually signs."""
    import builtins

    from eodata_fetchers.core.errors import AuthError
    from eodata_fetchers.io.auth import PCSigner

    signer = PCSigner()            # must not raise even with the dep missing

    real_import = builtins.__import__

    def no_pc(name, *a, **k):
        if name == "planetary_computer":
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pc)
    monkeypatch.setattr(signer, "_pc", None)
    with pytest.raises(AuthError):
        signer.sign("https://example/blob.tif")


def test_gridded_modalities_keep_their_native_gsd(ctx):
    for name, gsd in [("sentinel2_rgb", 10.0), ("landsat_rgb", 30.0),
                      ("sentinel1_rtc", 10.0), ("modis", 250.0), ("viirs", 250.0)]:
        spec = ctx.get_modality(name)
        assert spec.default_gsd == gsd, name
        assert spec.default_size is None, name




def test_sources_share_one_cog_reader(ctx):
    """Separate readers would each pay their own header round-trip for the same
    COGs: the two S1 variants read exactly the same assets."""
    vv = pc.sentinel1_rtc_vv_mono(ctx).reader
    assert vv is pc.sentinel1_rtc_vv_vh(ctx).reader is pc.sentinel2_l2a(ctx).reader




def test_every_image_request_knob_is_reachable_from_the_public_callable():
    """Guard by introspection, not by a pinned list.

    The wrapper's parameters are maintained by hand, so a knob added to
    ``ImageRequest`` can be forgotten there. A pinned list of names would go stale
    the same way; comparing against the dataclass cannot.
    """
    import dataclasses
    import inspect

    from eodata_fetchers.core.types import ImageRequest

    positional = {"lat", "lon", "radius_m"}
    knobs = {f.name for f in dataclasses.fields(ImageRequest)} - positional
    for entry in MODALITIES_REGISTRY.values():
        if entry.kind != "raster":
            continue
        params = set(inspect.signature(entry.call).parameters)
        missing = knobs - params
        assert not missing, f"{entry.name} cannot reach ImageRequest field(s) {missing}"


def test_cloud_over_bbox_and_the_grd_reader_sign_their_reads(monkeypatch):
    """Both read over the network, so both sign the href (refs come unsigned)."""
    import dataclasses
    import datetime as _dt

    from eodata_fetchers.core import cloud
    from eodata_fetchers.core.types import AssetRef, StorageKind
    from eodata_fetchers.io import gcp_warp

    class Signer:
        def sign(self, href):
            return href + "?sig"

    opened = []

    class Stop(Exception):
        pass

    def fake_open(href, *a, **k):
        opened.append(href)
        raise Stop
    monkeypatch.setattr("rasterio.open", fake_open)
    a = AssetRef(id="s", source_id="pc.sentinel-2-l2a", datetime=_dt.datetime(2024, 7, 1), footprint=None,
                 crs="EPSG:32632", native_gsd=10.0, assets={"SCL": "https://b/scl.tif", "vv": "https://b/vv.tif"},
                 storage=StorageKind.AZURE, signer=Signer())
    with pytest.raises(Stop):
        cloud.cloud_over_bbox(a, (8.0, 46.0, 8.1, 46.1))
    reader = gcp_warp.GcpWarpReader()
    monkeypatch.setattr(reader, "_read_one", lambda href, *a, **k: fake_open(href))
    with pytest.raises(Stop):
        reader.read(dataclasses.replace(a, source_id="pc.sentinel-1-grd"), ["vv"],
                    _grid_for_test(), None)
    assert opened == ["https://b/scl.tif?sig", "https://b/vv.tif?sig"]


def _grid_for_test():
    from eodata_fetchers.core.geometry import resolve_target_grid
    from eodata_fetchers.core.types import ImageRequest
    return resolve_target_grid(ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0))
