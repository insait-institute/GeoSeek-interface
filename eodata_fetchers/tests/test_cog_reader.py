"""Offline tests for CogWindowReader against a synthetic local COG (no network)."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from eodata_fetchers.cache.block_cache import BlockCache, BlockCachePolicy
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.core.geometry import resolve_target_grid
from eodata_fetchers.core.types import AssetRef, ImageRequest, Provenance, StorageKind
from eodata_fetchers.io.cog import CogWindowReader

CRS = "EPSG:32632"
ORIGIN_X, ORIGIN_Y = 400000.0, 5300000.0   # UTM 32N metres
GSD = 10.0
W = H = 2048


@pytest.fixture
def cog(tmp_path):
    """A 2048x2048 10m COG with a smooth ramp and power-of-2 overviews."""
    path = tmp_path / "synthetic.tif"
    yy, xx = np.mgrid[0:H, 0:W]
    arr = ((xx + yy) % 4000 + 500).astype(np.uint16)   # nonzero -> valid
    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="uint16",
        crs=CRS, transform=from_origin(ORIGIN_X, ORIGIN_Y, GSD, GSD),
        nodata=0, tiled=True, blockxsize=256, blockysize=256,
    )
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(arr, 1)
        ds.build_overviews([2, 4, 8], Resampling.average)
    return str(path), arr


def _asset(path):
    from shapely.geometry import box
    return AssetRef(
        id="synthetic", source_id="test", datetime=None,
        footprint=box(7.9, 47.8, 8.1, 48.0), crs=CRS, native_gsd=GSD,
        assets={"gray": path}, storage=StorageKind.HTTP,
    )


def _reader(tmp_path):
    store = CacheStore(tmp_path / "cache")
    return CogWindowReader(BlockCache(store, BlockCachePolicy(cell_px=256)))


def test_cog_snap_zero_resample(cog, tmp_path):
    path, arr = cog
    reader = _reader(tmp_path)
    # centroid near the COG center, native gsd -> snap path
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)

    req = ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0)  # 100x100 px
    grid = resolve_target_grid(req)
    prov = Provenance("test", "test")
    stack = reader.read(_asset(path), ["gray"], grid, prov)

    assert stack.crs == CRS
    assert prov.cache.get("snapped") is True
    assert abs(abs(stack.transform[0]) - 10.0) < 1e-6
    assert stack.shape == (100, 100)
    # pixels should match the source ramp exactly (no resampling)
    _, _, ox, _, _, oy = stack.transform
    c0 = round((ox - ORIGIN_X) / GSD)
    r0 = round((ORIGIN_Y - oy) / GSD)
    np.testing.assert_array_equal(
        stack.bands["gray"], arr[r0:r0 + 100, c0:c0 + 100]
    )


def test_cog_overview_selection(cog, tmp_path):
    path, arr = cog
    reader = _reader(tmp_path)
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)

    # target gsd 40m -> reader should pick the decim-4 overview (40m), exact pixels
    req = ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=40.0)
    grid = resolve_target_grid(req)
    prov = Provenance("test", "test")
    stack = reader.read(_asset(path), ["gray"], grid, prov)
    assert abs(abs(stack.transform[0]) - 40.0) < 1e-6   # read at 40m overview
    assert prov.cache.get("snapped") is True            # 40m == target -> snapped


def test_cog_reader_masks_nodata(cog, tmp_path):
    path, arr = cog
    reader = _reader(tmp_path)
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    # near the corner so part of the window falls outside -> nodata fill + mask
    lon, lat = inv.transform(ORIGIN_X + 20, ORIGIN_Y - 20)
    req = ImageRequest(lat=lat, lon=lon, radius_m=300.0, gsd=10.0)
    grid = resolve_target_grid(req)
    prov = Provenance("test", "test")
    stack = reader.read(_asset(path), ["gray"], grid, prov)
    assert "gray" in stack.masks
    # some pixels are outside the asset -> masked invalid
    assert stack.masks["gray"].sum() < stack.masks["gray"].size


# --------------------------------------------------------------------------- #
# Off-asset pixels: value + mask, at every corner and for every sentinel kind.
#
# Regression for two bugs that only showed at the right/bottom edge (where the
# batched read is clipped to the asset, so rasterio's boundless fill never
# reaches those pixels) and only for a non-zero sentinel:
#   * the block cache zero-filled the gap, and
#   * ``arr != nan`` marked every pixel valid.
# --------------------------------------------------------------------------- #
VALUE = 1234.0
CORNERS = {
    "top_left": (20, -20),
    "top_right": (W * GSD - 20, -20),
    "bottom_left": (20, -(H * GSD) + 20),
    "bottom_right": (W * GSD - 20, -(H * GSD) + 20),
}


def _flat_cog(path, nodata):
    """A uniform-valued float32 COG, so 'not VALUE' == 'not covered'."""
    profile = dict(
        driver="GTiff", height=H, width=W, count=1, dtype="float32",
        crs=CRS, transform=from_origin(ORIGIN_X, ORIGIN_Y, GSD, GSD),
        nodata=nodata, tiled=True, blockxsize=256, blockysize=256,
    )
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(np.full((H, W), VALUE, dtype=np.float32), 1)
        ds.build_overviews([2, 4], Resampling.average)
    return str(path)


@pytest.mark.parametrize("corner", sorted(CORNERS))
@pytest.mark.parametrize("nodata", [-32768.0, float("nan")], ids=["sentinel", "nan"])
def test_cog_reader_off_asset_pixels_are_nodata_and_masked(tmp_path, corner, nodata):
    from pyproj import Transformer

    path = _flat_cog(tmp_path / f"{corner}.tif", nodata)
    reader = _reader(tmp_path)
    dx, dy = CORNERS[corner]
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + dx, ORIGIN_Y + dy)

    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=300.0, gsd=10.0))
    stack = reader.read(_asset(path), ["gray"], grid, Provenance("t", "t"))
    arr, mask = stack.bands["gray"], stack.masks["gray"]

    off = ~np.isclose(arr, VALUE)          # NaN compares false -> counted as off
    assert off.any(), "AOI should straddle the asset edge"
    assert (~off).any(), "AOI should also cover real pixels"

    # off-asset pixels carry the sentinel, never a silent zero
    if np.isnan(nodata):
        assert np.isnan(arr[off]).all()
    else:
        np.testing.assert_array_equal(arr[off], nodata)
    # ...and the validity mask agrees, in both directions
    assert mask[off].sum() == 0
    assert mask[~off].all()


def _make_cog(path, gsd, w, h, crs=CRS, ox=ORIGIN_X, oy=ORIGIN_Y):
    yy, xx = np.mgrid[0:h, 0:w]
    arr = ((xx + yy) % 4000 + 500).astype(np.uint16)
    profile = dict(
        driver="GTiff", height=h, width=w, count=1, dtype="uint16",
        crs=crs, transform=from_origin(ox, oy, gsd, gsd),
        nodata=0, tiled=True, blockxsize=256, blockysize=256,
    )
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(arr, 1)
        ds.build_overviews([2, 4, 8], Resampling.average)
    return str(path)


def test_cog_reader_rejects_mixed_resolution_bands(tmp_path):
    from eodata_fetchers.core.errors import Misconfigured
    from shapely.geometry import box

    p10 = _make_cog(tmp_path / "b10.tif", 10.0, 1024, 1024)
    p20 = _make_cog(tmp_path / "b20.tif", 20.0, 512, 512)
    reader = _reader(tmp_path)
    asset = AssetRef(
        id="mixed", source_id="test", datetime=None,
        footprint=box(7.9, 47.8, 8.1, 48.0), crs=CRS, native_gsd=10.0,
        assets={"R": p10, "SCL": p20}, storage=StorageKind.HTTP,
    )
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 5000, ORIGIN_Y - 5000)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    with pytest.raises(Misconfigured):
        reader.read(asset, ["R", "SCL"], grid, Provenance("t", "t"))


def test_cog_reader_accepts_homogeneous_multiband(tmp_path):
    from shapely.geometry import box

    pR = _make_cog(tmp_path / "R.tif", 10.0, 1024, 1024)
    pG = _make_cog(tmp_path / "G.tif", 10.0, 1024, 1024)
    reader = _reader(tmp_path)
    asset = AssetRef(
        id="rgb", source_id="test", datetime=None,
        footprint=box(7.9, 47.8, 8.1, 48.0), crs=CRS, native_gsd=10.0,
        assets={"R": pR, "G": pG}, storage=StorageKind.HTTP,
    )
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 5000, ORIGIN_Y - 5000)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    stack = reader.read(asset, ["R", "G"], grid, Provenance("t", "t"))
    assert set(stack.bands) == {"R", "G"}
    assert stack.bands["R"].shape == stack.bands["G"].shape


# --------------------------------------------------------------------------- #
# Header cache: PC re-signs every asset URL on each discovery call, so keying
# on the href never hits — every fetch would re-read the header over the
# network, and the dict would grow one entry per signing.
# --------------------------------------------------------------------------- #
def test_header_cache_survives_url_resigning(cog, tmp_path):
    path, _ = cog
    reader = _reader(tmp_path)
    opens = []
    real_open = rasterio.open

    def counting(href, *a, **kw):
        opens.append(href)
        return real_open(str(href).split("?")[0], *a, **kw)

    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=200.0, gsd=10.0))

    import eodata_fetchers.io.cog as cog_mod
    cog_mod.rasterio.open = counting
    try:
        for token in ("sig=aaa", "sig=bbb", "sig=ccc"):
            asset = _asset(f"{path}?{token}")      # same bytes, fresh signature
            reader.read(asset, ["gray"], grid, Provenance("t", "t"))
    finally:
        cog_mod.rasterio.open = real_open

    # one header read total, and the cache didn't grow per signature
    assert len(reader._headers) == 1
    header_opens = [h for h in opens if "OVERVIEW_LEVEL" not in str(h)]
    assert len(header_opens) <= 4, f"header re-read per signing: {len(header_opens)}"


def test_header_cache_is_bounded(cog, tmp_path):
    path, _ = cog
    reader = _reader(tmp_path)
    reader.header_cache_size = 8
    for i in range(40):
        reader._header(path, cache_key=f"asset-{i}|gray")
    assert len(reader._headers) <= 8


# --------------------------------------------------------------------------- #
# An asset's GSD lives in its own CRS units; the target's is in ground
# metres. Comparing them raw treats 44.3 WebMercator units as 44.3 ground
# metres: wrong overview, wrong provenance, and the snap never fires.
# --------------------------------------------------------------------------- #
import math as _math

from pyproj import Transformer as _Tf

_LAT, _LON = 47.376, 8.548
_INFLATION = 1.0 / _math.cos(_math.radians(_LAT))   # 3857 units per ground metre


def _asset_in(tmp_path, crs, ground_gsd_m, name):
    """A COG whose pixels are ``ground_gsd_m`` on the ground, stored in ``crs``."""
    units = ground_gsd_m * (_INFLATION if crs == "EPSG:3857" else 1.0)
    cx, cy = _Tf.from_crs("EPSG:4326", crs, always_xy=True).transform(_LON, _LAT)
    path = tmp_path / f"{name}.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2048, width=2048, count=1,
                       dtype="float32", crs=crs, nodata=-1,
                       transform=from_origin(cx - 1024 * units, cy + 1024 * units,
                                             units, units),
                       tiled=True, blockxsize=256, blockysize=256) as ds:
        ds.write(np.full((2048, 2048), 7.0, dtype=np.float32), 1)
        ds.build_overviews([2, 4, 8], Resampling.average)
    from shapely.geometry import box
    return AssetRef(name, "t", None, box(0, 0, 1, 1), crs, units,
                    {"g": str(path)}, StorageKind.HTTP), units


@pytest.mark.parametrize("asset_crs", ["EPSG:32632", "EPSG:3857"])
@pytest.mark.parametrize("target_crs", ["auto", "webmercator"])
@pytest.mark.parametrize("req_gsd,want_decim", [(30.0, 1), (60.0, 2), (120.0, 4)])
def test_overview_is_chosen_on_ground_resolution(tmp_path, asset_crs, target_crs,
                                                 req_gsd, want_decim):
    asset, units = _asset_in(tmp_path, asset_crs, 30.0, f"a{req_gsd}")
    reader = _reader(tmp_path)
    grid = resolve_target_grid(ImageRequest(lat=_LAT, lon=_LON, radius_m=3000.0,
                                            gsd=req_gsd, crs=target_crs))
    prov = Provenance("t", "t")
    stack = reader.read(asset, ["g"], grid, prov)

    # decimation is judged on ground resolution, whatever units either side uses
    assert abs(stack.transform[0]) == pytest.approx(units * want_decim, rel=1e-6)
    # ...and provenance reports ground metres, comparable with actual_gsd
    assert prov.source_gsd == pytest.approx(30.0 * want_decim, rel=1e-3)


@pytest.mark.parametrize("crs", ["EPSG:32632", "EPSG:3857"])
def test_matching_resolution_snaps_in_either_crs(tmp_path, crs):
    """A 3857 asset on a 3857 target at the same pixel size must reach the
    zero-resampling path, exactly as a UTM asset on a UTM target does."""
    asset, _ = _asset_in(tmp_path, crs, 30.0, "snap")
    target = "webmercator" if crs == "EPSG:3857" else "auto"
    reader = _reader(tmp_path)
    grid = resolve_target_grid(ImageRequest(lat=_LAT, lon=_LON, radius_m=2000.0,
                                            gsd=30.0, crs=target))
    prov = Provenance("t", "t")
    reader.read(asset, ["g"], grid, prov)
    assert prov.cache.get("snapped") is True


def test_webmercator_asset_does_not_get_a_spurious_upsample_warning(tmp_path):
    from eodata_fetchers.core.pipeline import _run_source
    from eodata_fetchers.core.spec import SourcePlan
    from eodata_fetchers.discovery.base import Discovery
    from eodata_fetchers.transforms.colorize import GrayColorize
    from eodata_fetchers.transforms.stretch import Stretch
    from eodata_fetchers.transforms.warp import Warp

    asset, _ = _asset_in(tmp_path, "EPSG:3857", 30.0, "warn")

    class D(Discovery):
        source_id = "t"
        def discover(self, q): return [asset]

    plan = SourcePlan(id="t", quality="q", discovery=D(), reader=_reader(tmp_path),
                      transforms=[Warp(), Stretch(mode="fixed", vmin=0, vmax=10),
                                  GrayColorize("g")], bands=["g"])
    req = ImageRequest(lat=_LAT, lon=_LON, radius_m=2000.0, gsd=30.0,
                       crs="webmercator")
    grid = resolve_target_grid(req)
    res = _run_source(plan, req, grid, None)
    assert res.provenance.warnings == [], "source is 30 m; nothing was upsampled"


# --------------------------------------------------------------------------- #
# exact_grid
# --------------------------------------------------------------------------- #
def _offset_asset(tmp_path, dx, dy, name):
    cx, cy = _Tf.from_crs("EPSG:4326", CRS, always_xy=True).transform(_LON, _LAT)
    return _asset_at(tmp_path, cx - 10000 + dx, cy + 10000 + dy, name)


def _asset_at(tmp_path, ox, oy, name):
    path = tmp_path / f"{name}.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2048, width=2048, count=1,
                       dtype="float32", crs=CRS, nodata=-1,
                       transform=from_origin(ox, oy, 10.0, 10.0),
                       tiled=True, blockxsize=256, blockysize=256) as ds:
        ds.write(np.full((2048, 2048), 3.0, dtype=np.float32), 1)
        ds.build_overviews([2, 4], Resampling.average)
    from shapely.geometry import box
    return AssetRef(name, "t", None, box(0, 0, 1, 1), CRS, 10.0,
                    {"g": str(path)}, StorageKind.HTTP)


def _read_origin(tmp_path, asset, exact_grid):
    reader = _reader(tmp_path / f"r{asset.id}{exact_grid}")
    grid = resolve_target_grid(ImageRequest(lat=_LAT, lon=_LON, radius_m=500.0,
                                            gsd=10.0, exact_grid=exact_grid))
    prov = Provenance("t", "t")
    stack = reader.read(asset, ["g"], grid, prov, exact_grid=exact_grid)
    return stack.transform, grid.transform, prov


def test_snapping_misaligns_two_sources_with_different_tile_origins(tmp_path):
    """The status quo, pinned: each source is individually resample-free but
    they land on different grids (S2 MGRS and Landsat WRS-2 share no origin)."""
    a = _offset_asset(tmp_path, 0, 0, "A")
    b = _offset_asset(tmp_path, 3, -7, "B")
    ta, _, pa = _read_origin(tmp_path, a, exact_grid=False)
    tb, _, pb = _read_origin(tmp_path, b, exact_grid=False)
    assert pa.cache["snapped"] is pb.cache["snapped"] is True
    assert (ta[2], ta[5]) != (tb[2], tb[5])          # different origins


def test_exact_grid_makes_two_sources_pixel_aligned(tmp_path):
    a = _offset_asset(tmp_path, 0, 0, "A")
    b = _offset_asset(tmp_path, 3, -7, "B")
    ta, want, pa = _read_origin(tmp_path, a, exact_grid=True)
    tb, _, pb = _read_origin(tmp_path, b, exact_grid=True)
    # A's pixels already lie on the requested grid: read as is. B's are 3/7 m off: warped.
    assert pa.cache.get("snapped") and ta == want
    assert not pb.cache.get("snapped")
    # both land on the requested grid, so they stack pixel-for-pixel
    from eodata_fetchers.transforms.base import TransformContext
    from eodata_fetchers.transforms.warp import Warp
    outs = []
    for asset in (a, b):
        reader = _reader(tmp_path / f"w{asset.id}")
        grid = resolve_target_grid(ImageRequest(lat=_LAT, lon=_LON, radius_m=500.0,
                                                gsd=10.0, exact_grid=True))
        prov = Provenance("t", "t")
        st = reader.read(asset, ["g"], grid, prov, exact_grid=True)
        st = Warp().apply(st, TransformContext(target_grid=grid, provenance=prov))
        outs.append((st.transform, prov.n_resamplings))
    assert outs[0][0] == outs[1][0] == want
    assert (outs[0][1], outs[1][1]) == (0, 1)    # none for A (on the lattice), one for B


def test_exact_grid_default_preserves_snapping(tmp_path):
    a = _offset_asset(tmp_path, 0, 0, "A")
    _, _, prov = _read_origin(tmp_path, a, exact_grid=False)
    assert prov.cache["snapped"] is True
    assert prov.n_resamplings == 0


# --------------------------------------------------------------------------- #
# MultiResCogReader: bands on different grids within one asset.
#
# The bands worth masking with are deliberately coarser than the imagery (S2
# SCL is 20 m against 10 m RGB), which is exactly what CogWindowReader refuses.
# --------------------------------------------------------------------------- #
from eodata_fetchers.io.cog import MultiResCogReader

_SCL_CLASSES = (4, 5, 8, 9)          # vegetation, bare, cloud-med, cloud-high


def _s2_like_asset(tmp_path, name="s2"):
    """10 m 'RGB' + a 20 m categorical 'SCL', sharing CRS and origin like real S2."""
    fine = tmp_path / f"{name}_R.tif"
    coarse = tmp_path / f"{name}_SCL.tif"
    n = 512
    with rasterio.open(fine, "w", driver="GTiff", height=n, width=n, count=1,
                       dtype="uint16", crs=CRS, nodata=0,
                       transform=from_origin(ORIGIN_X, ORIGIN_Y, 10.0, 10.0),
                       tiled=True, blockxsize=256, blockysize=256) as ds:
        ds.write(np.full((n, n), 1500, dtype=np.uint16), 1)
        ds.build_overviews([2, 4], Resampling.average)
    # quadrants of distinct class codes, so nearest-vs-bilinear is detectable
    scl = np.zeros((n // 2, n // 2), dtype=np.uint8)
    h = n // 4
    scl[:h, :h], scl[:h, h:] = _SCL_CLASSES[0], _SCL_CLASSES[1]
    scl[h:, :h], scl[h:, h:] = _SCL_CLASSES[2], _SCL_CLASSES[3]
    with rasterio.open(coarse, "w", driver="GTiff", height=n // 2, width=n // 2,
                       count=1, dtype="uint8", crs=CRS, nodata=0,
                       transform=from_origin(ORIGIN_X, ORIGIN_Y, 20.0, 20.0),
                       tiled=True, blockxsize=256, blockysize=256) as ds:
        ds.write(scl, 1)
        ds.build_overviews([2], Resampling.nearest)
    from shapely.geometry import box
    return AssetRef("s2item", "test", None, box(7.9, 47.8, 8.1, 48.0), CRS, 10.0,
                    {"R": str(fine), "SCL": str(coarse)}, StorageKind.HTTP)


def _center_grid(radius_m=500.0, gsd=10.0):
    from pyproj import Transformer
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 2000, ORIGIN_Y - 2000)
    return resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=radius_m,
                                            gsd=gsd))


def _multires(tmp_path, **kw):
    store = CacheStore(tmp_path / "mcache")
    return MultiResCogReader(BlockCache(store, BlockCachePolicy(cell_px=256)), **kw)


def test_single_res_reader_still_refuses_mixed_bands(tmp_path):
    """The restriction stays on the hot path; only MultiResCogReader lifts it."""
    from eodata_fetchers.core.errors import Misconfigured

    asset = _s2_like_asset(tmp_path)
    with pytest.raises(Misconfigured):
        _reader(tmp_path).read(asset, ["R", "SCL"], _center_grid(),
                               Provenance("t", "t"))


def test_multires_returns_all_bands_on_the_reference_grid(tmp_path):
    asset = _s2_like_asset(tmp_path)
    prov = Provenance("t", "t")
    stack = _multires(tmp_path).read(asset, ["R", "SCL"], _center_grid(), prov)

    assert set(stack.bands) == {"R", "SCL"}
    assert stack.bands["R"].shape == stack.bands["SCL"].shape
    assert abs(stack.transform[0]) == pytest.approx(10.0)   # the fine grid


def test_multires_preserves_categorical_codes(tmp_path):
    """Nearest, not bilinear: interpolating class 4 and 5 would invent 4.5."""
    asset = _s2_like_asset(tmp_path)
    stack = _multires(tmp_path).read(asset, ["R", "SCL"], _center_grid(),
                                     Provenance("t", "t"))
    present = set(np.unique(stack.bands["SCL"])) - {0}
    assert present, "SCL should carry class codes"
    assert present <= set(_SCL_CLASSES), f"invented codes: {present}"


def test_multires_charges_the_extra_resample_to_the_aux_band(tmp_path):
    asset = _s2_like_asset(tmp_path)
    prov = Provenance("t", "t")
    _multires(tmp_path).read(asset, ["R", "SCL"], _center_grid(), prov)

    aux = [op for op in prov.resampling_log if "SCL" in op]
    assert len(aux) == 1, prov.resampling_log
    assert "nearest" in aux[0]
    # the imagery itself is untouched: reference band snapped, so 0 so far
    assert prov.cache.get("snapped") is True
    assert not [op for op in prov.resampling_log if "'R'" in op]


def test_multires_reports_the_reference_bands_source_gsd(tmp_path):
    """Not the auxiliary group's — source_gsd describes the imagery."""
    asset = _s2_like_asset(tmp_path)
    prov = Provenance("t", "t")
    _multires(tmp_path).read(asset, ["R", "SCL"], _center_grid(), prov)
    assert prov.source_gsd == pytest.approx(10.0)


def test_multires_accumulates_cache_stats_across_groups(tmp_path):
    asset = _s2_like_asset(tmp_path)
    prov = Provenance("t", "t")
    _multires(tmp_path).read(asset, ["R", "SCL"], _center_grid(), prov)
    # both groups were read, so the miss count must span them
    assert prov.cache["misses"] >= 2


def test_multires_reference_band_is_selectable(tmp_path):
    asset = _s2_like_asset(tmp_path)
    stack = _multires(tmp_path, reference_band="SCL").read(
        asset, ["R", "SCL"], _center_grid(), Provenance("t", "t")
    )
    assert abs(stack.transform[0]) == pytest.approx(20.0)   # the coarse grid


def test_multires_is_a_passthrough_for_homogeneous_bands(cog, tmp_path):
    """No behaviour change when there is only one grid."""
    path, _ = cog
    grid = _center_grid()
    p1, p2 = Provenance("t", "t"), Provenance("t", "t")
    a = _reader(tmp_path / "a").read(_asset(path), ["gray"], grid, p1)
    b = _multires(tmp_path / "b").read(_asset(path), ["gray"], grid, p2)
    np.testing.assert_array_equal(a.bands["gray"], b.bands["gray"])
    assert a.transform == b.transform
    assert p1.resampling_log == p2.resampling_log == []


# --------------------------------------------------------------------------- #
# Error typing + tolerances + multi-res provenance
# --------------------------------------------------------------------------- #
def test_map_rio_error_maps_http_status():
    from eodata_fetchers.io.cog import _map_rio_error
    from eodata_fetchers.core.errors import AuthError, NoCoverage, TransientNetwork
    assert isinstance(_map_rio_error(Exception("... HTTP response code: 403"), "u"), AuthError)
    assert isinstance(_map_rio_error(Exception("... HTTP response code: 401"), "u"), AuthError)
    assert isinstance(_map_rio_error(Exception("404: Not Found"), "u"), NoCoverage)
    assert isinstance(_map_rio_error(Exception("connection reset by peer"), "u"), TransientNetwork)


def test_homogeneity_tolerates_subpixel_origin_noise(tmp_path):
    from shapely.geometry import box
    from pyproj import Transformer
    pR = _make_cog(tmp_path / "R.tif", 10.0, 1024, 1024)
    pG = _make_cog(tmp_path / "G.tif", 10.0, 1024, 1024, ox=ORIGIN_X + 1e-9)  # ULP noise
    reader = _reader(tmp_path)
    asset = AssetRef("rgb", "t", None, box(7.9, 47.8, 8.1, 48.0), CRS, 10.0,
                     {"R": pR, "G": pG}, StorageKind.HTTP)
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 5000, ORIGIN_Y - 5000)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    # must not raise Misconfigured for a 1e-9 origin difference
    stack = reader.read(asset, ["R", "G"], grid, Provenance("t", "t"))
    assert set(stack.bands) == {"R", "G"}


def test_multires_snapped_flag_does_not_leak_from_aux_band(tmp_path):
    """Image band doesn't snap (gsd 60 vs 10 m overviews) but the 30 m aux band
    does (60 = its decim-2 overview); the aux's snap must not claim the image
    was snap-read."""
    from shapely.geometry import box
    from pyproj import Transformer
    from eodata_fetchers.io.cog import MultiResCogReader

    pR = _make_cog(tmp_path / "R.tif", 10.0, 2048, 2048)      # overviews 20/40/80
    pSCL = _make_cog(tmp_path / "SCL.tif", 30.0, 683, 683)    # overviews 60/120/240
    store = CacheStore(tmp_path / "cache")
    reader = MultiResCogReader(BlockCache(store, BlockCachePolicy(cell_px=256)))
    asset = AssetRef("s2", "t", None, box(7.9, 47.8, 8.1, 48.0), CRS, 10.0,
                     {"R": pR, "SCL": pSCL}, StorageKind.HTTP)
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 6000, ORIGIN_Y - 6000)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=1200.0, gsd=60.0))
    prov = Provenance("t", "t")
    reader.read(asset, ["R", "SCL"], grid, prov)
    # the image (R) band read at decim-4 (40 m) != 60 m target -> NOT snapped
    assert prov.cache.get("snapped") is not True


# --------------------------------------------------------------------------- #
# Single-file RGB and geographic-CRS assets
# --------------------------------------------------------------------------- #
def test_band_index_reads_the_right_band_of_a_multiband_file(tmp_path):
    from shapely.geometry import box
    path = tmp_path / "rgb.tif"
    profile = dict(driver="GTiff", height=512, width=512, count=3, dtype="uint8", crs=CRS,
                   transform=from_origin(ORIGIN_X, ORIGIN_Y, 1.0, 1.0),
                   tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **profile) as ds:
        for i, v in enumerate((10, 20, 30), start=1):
            ds.write(np.full((512, 512), v, dtype=np.uint8), i)
    asset = AssetRef(id="rgb", source_id="test", datetime=None,
                     footprint=box(7.9, 47.8, 8.1, 48.0), crs=CRS, native_gsd=1.0,
                     assets={b: str(path) for b in "RGB"}, storage=StorageKind.HTTP,
                     props={"band_index": {"R": 1, "G": 2, "B": 3}})
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(
        ORIGIN_X + 256, ORIGIN_Y - 256)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=50.0, gsd=1.0))
    stack = _reader(tmp_path).read(asset, ["R", "G", "B"], grid, Provenance("t", "t"))
    assert [int(np.median(stack.bands[b])) for b in "RGB"] == [10, 20, 30]


def test_geographic_pixel_size_is_converted_to_ground_metres():
    from eodata_fetchers.core.geometry import to_ground_gsd
    deg = 0.05 / (111_320.0 * np.cos(np.radians(42.0)))      # a 5 cm pixel
    assert to_ground_gsd("EPSG:4326", deg, 42.0) == pytest.approx(0.05)
    assert to_ground_gsd("EPSG:32635", 0.05, 42.0) == 0.05     # metric: unchanged


def test_geographic_cog_picks_the_overview_by_ground_resolution(tmp_path):
    from shapely.geometry import box
    lat0, lon0 = 42.15, 24.72
    deg = 0.05 / (111_320.0 * np.cos(np.radians(lat0)))       # 5 cm at this latitude
    path = tmp_path / "geo.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2048, width=2048, count=1,
                       dtype="uint8", crs="EPSG:4326", nodata=0, tiled=True,
                       blockxsize=256, blockysize=256,
                       transform=from_origin(lon0 - 1024 * deg, lat0 + 1024 * deg * 0.74, deg, deg * 0.74)) as ds:
        ds.write(np.full((2048, 2048), 99, dtype=np.uint8), 1)
        ds.build_overviews([2, 4, 8], Resampling.average)
    asset = AssetRef(id="geo", source_id="test", datetime=None,
                     footprint=box(lon0 - 0.01, lat0 - 0.01, lon0 + 0.01, lat0 + 0.01),
                     crs="EPSG:4326", native_gsd=0.05, assets={"gray": str(path)},
                     storage=StorageKind.HTTP)
    grid = resolve_target_grid(ImageRequest(lat=lat0, lon=lon0, radius_m=20.0, gsd=0.2))
    prov = Provenance("t", "t")
    _reader(tmp_path).read(asset, ["gray"], grid, prov)
    # 4x overview = 0.2 m; treating degrees as metres would have read full resolution
    assert prov.source_gsd == pytest.approx(0.2, rel=0.01)


def test_a_warm_cache_needs_no_header_open_in_a_new_process(cog, tmp_path, monkeypatch):
    """The header is cached with the cells: a second reader on the same store
    (a new process) serves a cached window without opening the COG at all."""
    from pyproj import Transformer

    from eodata_fetchers.io import cog as cog_mod

    path, arr = cog
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    first = _reader(tmp_path).read(_asset(path), ["gray"], grid, Provenance("t", "t"))

    opened = []
    real = cog_mod.rasterio.open
    monkeypatch.setattr(cog_mod.rasterio, "open", lambda p, *a, **k: opened.append(p) or real(p, *a, **k))
    prov = Provenance("t", "t")
    again = _reader(tmp_path).read(_asset(path), ["gray"], grid, prov)
    assert opened == [] and prov.cache["hits"] > 0 and not prov.cache.get("misses")
    np.testing.assert_array_equal(again.bands["gray"], first.bands["gray"])


# --------------------------------------------------------------------------- #
# Signing at download: discovery leaves hrefs unsigned, the reader signs only
# when it opens a file over the network, so a cached read signs nothing.
# --------------------------------------------------------------------------- #
class _CountingSigner:
    def __init__(self):
        self.signed = []

    def sign(self, href):
        self.signed.append(href)
        return href                       # a local file: nothing to append


def test_the_reader_signs_only_what_it_downloads(cog, tmp_path):
    import dataclasses

    from pyproj import Transformer

    path, _ = cog
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    signer = _CountingSigner()
    asset = dataclasses.replace(_asset(path), signer=signer)

    _reader(tmp_path).read(asset, ["gray"], grid, Provenance("t", "t"))
    assert signer.signed == [path, path]          # the header open, then the cells' read
    signer.signed.clear()
    _reader(tmp_path).read(asset, ["gray"], grid, Provenance("t", "t"))    # a new process, all cached
    assert signer.signed == []


def test_an_asset_ref_with_a_pc_signer_pickles(monkeypatch):
    import pickle

    from eodata_fetchers.io.auth import PCSigner

    monkeypatch.setenv("PC_SDK_SUBSCRIPTION_KEY", "secret")
    a = AssetRef(id="x", source_id="pc.test", datetime=None, footprint=None, crs=CRS,
                 native_gsd=GSD, assets={"gray": "https://acct.blob.core.windows.net/c/x.tif"},
                 storage=StorageKind.AZURE, signer=PCSigner())
    blob = pickle.dumps(a)
    assert b"secret" not in blob                  # the key is read from the env, never pickled
    b = pickle.loads(blob)
    assert b == a and isinstance(b.signer, PCSigner) and b.signer._key == "secret"


def test_bands_read_in_parallel_keep_counts_and_background_priority(tmp_path):
    """Bands in separate files are read on a pool: same pixels, summed cache
    counters, and a prefetch's reads stay at background priority there."""
    from pyproj import Transformer
    from shapely.geometry import box

    from eodata_fetchers.io.net import background, is_background

    paths = {b: _make_cog(tmp_path / f"{b}.tif", 10.0, 1024, 1024) for b in "RGB"}
    asset = AssetRef(id="rgb", source_id="test", datetime=None, footprint=box(7.9, 47.8, 8.1, 48.0),
                     crs=CRS, native_gsd=10.0, assets=paths, storage=StorageKind.HTTP)
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + 5000, ORIGIN_Y - 5000)
    grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=500.0, gsd=10.0))
    reader = _reader(tmp_path)
    seen = []
    real = reader._read_band

    def spy(*a, **k):
        seen.append(is_background())
        return real(*a, **k)
    reader._read_band = spy
    with background():
        cold = reader.read(asset, list("RGB"), grid, Provenance("t", "t"))
    assert seen == [True] * 3
    prov = Provenance("t", "t")
    warm = reader.read(asset, list("RGB"), grid, prov)
    assert prov.cache["hits"] >= 3 and prov.cache["hits"] % 3 == 0     # every band's cells, summed
    assert not prov.cache.get("misses")
    for b in "RGB":
        np.testing.assert_array_equal(warm.bands[b], cold.bands[b])
    np.testing.assert_array_equal(warm.bands["R"], warm.bands["B"])     # same ramp in every file


def test_an_exact_grid_already_on_the_lattice_is_read_without_a_warp(cog, tmp_path):
    """exact_grid keeps the requested grid; when that grid is the asset's pixel
    lattice the read lands on it as is (snapped, unpadded). Half a pixel off, it warps."""
    from eodata_fetchers.core.types import TargetGrid

    path, arr = cog
    c0, r0 = 700, 900
    on = TargetGrid(CRS, (GSD, 0.0, ORIGIN_X + c0 * GSD, 0.0, -GSD, ORIGIN_Y - r0 * GSD), 120, 80)
    prov = Provenance("t", "t")
    st = _reader(tmp_path).read(_asset(path), ["gray"], on, prov, exact_grid=True)
    assert st.transform == on.transform and st.shape == (80, 120) and prov.cache.get("snapped")
    np.testing.assert_array_equal(st.bands["gray"], arr[r0:r0 + 80, c0:c0 + 120])

    off = TargetGrid(CRS, (GSD, 0.0, ORIGIN_X + (c0 + 0.5) * GSD, 0.0, -GSD, ORIGIN_Y - r0 * GSD), 120, 80)
    prov = Provenance("t", "t")
    st = _reader(tmp_path).read(_asset(path), ["gray"], off, prov, exact_grid=True)
    assert st.shape != (80, 120) and not prov.cache.get("snapped")       # padded: Warp resamples it
