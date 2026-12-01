"""Unit tests for the pure geometry/planning layer. No network, no GDAL I/O."""
from __future__ import annotations

import math

import pytest
from pyproj import CRS

from eodata_fetchers.core.errors import InvalidRequest
from eodata_fetchers.core.geometry import (
    laea_proj4,
    resolve_crs,
    resolve_target_grid,
    select_webmercator_zoom,
    snap_grid_to_asset,
    utm_epsg,
    webmercator_resolution,
)
from eodata_fetchers.core.types import ImageRequest


# --------------------------------------------------------------------------- #
# CRS selection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lat,lon,expected",
    [
        (46.0, 8.0, 32632),      # Switzerland, zone 32 N
        (-33.9, 18.4, 32734),    # Cape Town, zone 34 S
        (0.0, -180.0, 32601),    # western edge, zone 1 N
        (0.0, 179.9, 32660),     # eastern edge, zone 60 N
        (51.5, 0.0, 32631),      # London, zone 31 N
    ],
)
def test_utm_epsg(lat, lon, expected):
    assert utm_epsg(lat, lon) == expected


def test_resolve_crs_auto_utm():
    assert resolve_crs("auto", 46.0, 8.0) == "EPSG:32632"


def test_resolve_crs_auto_polar():
    assert resolve_crs("auto", 85.0, 8.0) == "EPSG:5041"     # UPS North
    assert resolve_crs("auto", -85.0, 8.0) == "EPSG:5042"    # UPS South


def test_resolve_crs_webmercator():
    assert resolve_crs("webmercator", 46.0, 8.0) == "EPSG:3857"


def test_resolve_crs_equal_area_is_valid_laea():
    s = resolve_crs("equal_area", 46.0, 8.0)
    crs = CRS.from_user_input(s)
    assert crs.is_projected
    # centered LAEA -> equal-area projection family
    assert "laea" in laea_proj4(46.0, 8.0)


def test_resolve_crs_passthrough():
    assert resolve_crs("EPSG:4326", 0, 0) == "EPSG:4326"


# --------------------------------------------------------------------------- #
# WebMercator zoom
# --------------------------------------------------------------------------- #
def test_webmercator_resolution_equator_z0():
    # ~156.5 km/px at z0, equator
    assert webmercator_resolution(0.0, 0) == pytest.approx(156543.03392, rel=1e-6)


def test_webmercator_resolution_halves_per_zoom():
    r0 = webmercator_resolution(45.0, 5)
    r1 = webmercator_resolution(45.0, 6)
    assert r0 / r1 == pytest.approx(2.0, rel=1e-9)


def test_select_webmercator_zoom_monotonic():
    # finer GSD demand -> higher zoom
    z_coarse = select_webmercator_zoom(45.0, 100.0)
    z_fine = select_webmercator_zoom(45.0, 10.0)
    assert z_fine > z_coarse
    # chosen zoom actually satisfies the request
    assert webmercator_resolution(45.0, z_fine) <= 10.0
    assert webmercator_resolution(45.0, z_fine - 1) > 10.0


def test_select_webmercator_zoom_rejects_bad_gsd():
    with pytest.raises(InvalidRequest):
        select_webmercator_zoom(45.0, 0.0)


# --------------------------------------------------------------------------- #
# Size / GSD resolution
# --------------------------------------------------------------------------- #
def test_grid_from_gsd():
    # 1 km AOI (radius 500 m) at 10 m/px -> 100x100 px
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    grid = resolve_target_grid(req)
    assert grid.width == 100 and grid.height == 100
    assert grid.gsd_x == pytest.approx(10.0)
    assert grid.gsd_y == pytest.approx(10.0)
    assert grid.crs == "EPSG:32632"


def test_grid_from_size():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=512.0, size=256)
    grid = resolve_target_grid(req)
    assert (grid.width, grid.height) == (256, 256)
    assert grid.gsd_x == pytest.approx(1024.0 / 256.0)  # side / size = 4 m/px


def test_grid_default_gsd_used():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0)
    grid = resolve_target_grid(req, default_gsd=10.0)
    assert grid.width == 100


def test_grid_requires_size_or_gsd():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0)
    with pytest.raises(InvalidRequest):
        resolve_target_grid(req)


def test_grid_size_gsd_agreement_ok():
    # side=1000, gsd=10 -> 100 px; size=100 agrees
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, size=100, gsd=10.0)
    grid = resolve_target_grid(req)
    assert grid.width == 100


def test_grid_size_gsd_disagreement_raises():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, size=64, gsd=10.0)
    with pytest.raises(InvalidRequest):
        resolve_target_grid(req)


def test_grid_rejects_bad_radius():
    with pytest.raises(InvalidRequest):
        resolve_target_grid(ImageRequest(lat=0, lon=0, radius_m=0, gsd=10.0))


# --------------------------------------------------------------------------- #
# Grid geometry sanity
# --------------------------------------------------------------------------- #
def test_grid_is_centered_on_request():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    grid = resolve_target_grid(req)
    minx, miny, maxx, maxy = grid.bounds()
    # center of the grid should reproject back to ~(lon, lat)
    from pyproj import Transformer

    inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    lon, lat = inv.transform(cx, cy)
    assert lon == pytest.approx(8.0, abs=1e-4)
    assert lat == pytest.approx(46.0, abs=1e-4)


def test_grid_side_matches_radius():
    req = ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    grid = resolve_target_grid(req)
    minx, miny, maxx, maxy = grid.bounds()
    assert (maxx - minx) == pytest.approx(1000.0, rel=1e-6)
    assert (maxy - miny) == pytest.approx(1000.0, rel=1e-6)


def test_webmercator_gsd_is_lat_corrected():
    # In EPSG:3857, the projected pixel size should be ground_gsd / cos(lat).
    lat = 60.0
    req = ImageRequest(lat=lat, lon=8.0, radius_m=500.0, gsd=10.0, crs="webmercator")
    grid = resolve_target_grid(req)
    assert grid.crs == "EPSG:3857"
    expected = 10.0 / math.cos(math.radians(lat))
    assert grid.gsd_x == pytest.approx(expected, rel=1e-6)


# --------------------------------------------------------------------------- #
# Grid snapping
# --------------------------------------------------------------------------- #
def test_snap_returns_none_on_crs_mismatch():
    grid = resolve_target_grid(
        ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    )
    out = snap_grid_to_asset(grid, "EPSG:4326", (0.0, 0.0), 10.0)
    assert out is None


def test_snap_returns_none_on_gsd_mismatch():
    grid = resolve_target_grid(
        ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    )
    out = snap_grid_to_asset(grid, grid.crs, (0.0, 0.0), 20.0)
    assert out is None


def test_snap_aligns_to_asset_pixels():
    grid = resolve_target_grid(
        ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    )
    asset_origin = (300000.0, 5200000.0)  # arbitrary MGRS-like tile origin
    snapped = snap_grid_to_asset(grid, grid.crs, asset_origin, 10.0)
    assert snapped is not None
    # snapped origin must sit on the asset grid (integer pixel offsets)
    _, _, ox, _, _, oy = snapped.transform
    assert ((ox - asset_origin[0]) / 10.0) == pytest.approx(
        round((ox - asset_origin[0]) / 10.0)
    )
    assert ((asset_origin[1] - oy) / 10.0) == pytest.approx(
        round((asset_origin[1] - oy) / 10.0)
    )
    # dimensions preserved; shift is at most half a pixel
    assert (snapped.width, snapped.height) == (grid.width, grid.height)
    _, _, gox, _, _, goy = grid.transform
    assert abs(ox - gox) <= 5.0 + 1e-9
    assert abs(oy - goy) <= 5.0 + 1e-9


# --------------------------------------------------------------------------- #
# ground_gsd
# --------------------------------------------------------------------------- #
def test_ground_gsd_metric_crs_is_identity():
    from eodata_fetchers.core.geometry import ground_gsd
    grid = resolve_target_grid(ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0))
    assert grid.crs == "EPSG:32632"
    assert ground_gsd(grid) == pytest.approx(10.0, rel=1e-6)


def test_ground_gsd_webmercator_divides_out_inflation():
    from eodata_fetchers.core.geometry import ground_gsd
    lat = 60.0
    grid = resolve_target_grid(
        ImageRequest(lat=lat, lon=8.0, radius_m=500.0, gsd=10.0, crs="webmercator")
    )
    # grid.gsd_x is inflated by 1/cos(lat); ground_gsd should recover ~10 m
    assert grid.gsd_x > 10.0
    assert ground_gsd(grid) == pytest.approx(10.0, rel=1e-3)


# --------------------------------------------------------------------------- #
# default_size: the fallback for modalities with no native resolution
# --------------------------------------------------------------------------- #
def test_grid_default_size_used_when_no_size_or_gsd():
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=1500.0)
    grid = resolve_target_grid(req, default_gsd=None, default_size=512)
    assert (grid.width, grid.height) == (512, 512)
    assert grid.gsd_x == pytest.approx(3000.0 / 512)


def test_grid_default_size_scales_gsd_with_radius():
    """The point of a pixel budget: output size stays put as the AOI grows."""
    sizes = set()
    for radius in (500.0, 5000.0, 50000.0):
        g = resolve_target_grid(
            ImageRequest(lat=47.376, lon=8.548, radius_m=radius),
            default_gsd=None, default_size=512,
        )
        sizes.add((g.width, g.height))
        assert g.gsd_x == pytest.approx(2 * radius / 512)
    assert sizes == {(512, 512)}


def test_grid_explicit_args_beat_default_size():
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=1500.0, gsd=30.0)
    grid = resolve_target_grid(req, default_gsd=None, default_size=512)
    assert grid.gsd_x == pytest.approx(30.0)
    req2 = ImageRequest(lat=47.376, lon=8.548, radius_m=1500.0, size=64)
    assert resolve_target_grid(req2, None, 512).width == 64


def test_grid_default_gsd_wins_over_default_size():
    grid = resolve_target_grid(
        ImageRequest(lat=47.376, lon=8.548, radius_m=1500.0),
        default_gsd=10.0, default_size=512,
    )
    assert grid.gsd_x == pytest.approx(10.0)
    assert grid.width == 300


# --------------------------------------------------------------------------- #
# max_pixels: a fine gsd over a big radius is easy to ask for by accident
# --------------------------------------------------------------------------- #
def test_grid_rejects_absurd_pixel_count():
    from eodata_fetchers.core.errors import InvalidRequest

    req = ImageRequest(lat=47.376, lon=8.548, radius_m=20000.0, gsd=1.0)
    with pytest.raises(InvalidRequest, match="max_pixels"):
        resolve_target_grid(req)


def test_grid_max_pixels_is_overridable():
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=20000.0, gsd=1.0)
    grid = resolve_target_grid(req, max_pixels=None)
    assert (grid.width, grid.height) == (40000, 40000)


def test_grid_ordinary_request_is_under_the_cap():
    grid = resolve_target_grid(
        ImageRequest(lat=47.376, lon=8.548, radius_m=5000.0, gsd=10.0)
    )
    assert (grid.width, grid.height) == (1000, 1000)


def test_provenance_gsd_is_ground_metres_for_webmercator():
    """EPSG:3857 stores metres inflated by 1/cos(lat); provenance must not.

    Guards the reporting path: a 30 m request at lat 47 lands on a grid whose
    transform says ~44 m, and reporting that raw number would overstate the
    resolution by 47%.
    """
    from eodata_fetchers.core.geometry import ground_gsd

    req = ImageRequest(lat=47.376, lon=8.548, radius_m=5000.0, gsd=30.0,
                       crs="webmercator")
    grid = resolve_target_grid(req)
    assert grid.gsd_x == pytest.approx(30.0 / math.cos(math.radians(47.376)), rel=1e-3)
    assert ground_gsd(grid) == pytest.approx(30.0, rel=1e-3)
    assert grid.gsd_x > ground_gsd(grid) * 1.4      # the two really do differ


def test_non_square_size_yields_anisotropic_pixels():
    """Documented, not rejected: it stretches rather than crops.

    Pinned so the behaviour can't drift silently — a caller expecting a 2:1
    crop gets 2:1 squashed pixels instead.
    """
    grid = resolve_target_grid(
        ImageRequest(lat=47.376, lon=8.548, radius_m=1000.0, size=(512, 256))
    )
    assert (grid.width, grid.height) == (512, 256)
    assert grid.gsd_x == pytest.approx(2000.0 / 512)
    assert grid.gsd_y == pytest.approx(2000.0 / 256)
    assert grid.gsd_y == pytest.approx(2 * grid.gsd_x)


def test_crs_parses_and_transformers_are_built_once(monkeypatch):
    import pyproj

    from eodata_fetchers.core import geometry as g

    g.crs_of.cache_clear(); g.transformer.cache_clear()
    built = []
    real = pyproj.Transformer.from_crs
    monkeypatch.setattr(g.Transformer, "from_crs", lambda *a, **k: built.append(a) or real(*a, **k))
    grid = g.resolve_target_grid(ImageRequest(lat=46.0, lon=8.0, radius_m=1000, crs="EPSG:3857"), 10.0, None)
    for _ in range(5):
        g.ground_gsd(grid)
        g.grid_bbox_4326(grid)
    assert sorted(set(built)) == sorted(built)          # each (src, dst) pair built once
    assert g.crs_of("EPSG:3857") is g.crs_of("EPSG:3857")


def test_a_grid_with_a_list_transform_still_works():
    from eodata_fetchers.core.geometry import grid_center_lat
    from eodata_fetchers.core.types import TargetGrid

    g = resolve_target_grid(ImageRequest(lat=46.0, lon=8.0, radius_m=1000, crs="EPSG:3857"), 10.0, None)
    listed = TargetGrid(crs=g.crs, transform=list(g.transform), width=g.width, height=g.height)
    assert grid_center_lat(listed) == pytest.approx(46.0, abs=1e-3)
