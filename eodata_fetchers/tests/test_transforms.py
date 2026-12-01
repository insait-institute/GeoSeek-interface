"""Unit tests for transforms: order validation, warp, radiometry, stretch, colorize."""
from __future__ import annotations

import numpy as np
import pytest

from eodata_fetchers.core.errors import Misconfigured
from eodata_fetchers.core.geometry import resolve_target_grid
from eodata_fetchers.core.types import ImageRequest, Provenance, TargetGrid
from eodata_fetchers.transforms.base import (
    RasterStack,
    TransformContext,
    validate_transform_order,
)
from eodata_fetchers.transforms.colorize import GrayColorize, RGBColorize
from eodata_fetchers.transforms.radiometry import Radiometry, sentinel2_l2a_radiometry
from eodata_fetchers.transforms.stretch import Stretch
from eodata_fetchers.transforms.warp import Warp


def _ctx(grid):
    return TransformContext(target_grid=grid, provenance=Provenance("t", "t"))


def _grid():
    return resolve_target_grid(
        ImageRequest(lat=46.0, lon=8.0, radius_m=500.0, gsd=10.0)
    )


# --------------------------------------------------------------------------- #
# order validation
# --------------------------------------------------------------------------- #
def test_order_ok():
    validate_transform_order([Radiometry(), Warp(), Stretch(mode="fixed", vmin=0, vmax=1)])


def test_order_rejects_out_of_phase():
    with pytest.raises(Misconfigured):
        validate_transform_order([Warp(), Radiometry()])  # PRE after WARP


def test_order_rejects_double_warp():
    with pytest.raises(Misconfigured):
        validate_transform_order([Warp(), Warp()])


# --------------------------------------------------------------------------- #
# radiometry
# --------------------------------------------------------------------------- #
def test_radiometry_scale_offset():
    stack = RasterStack(bands={"R": np.array([[1500, 2500]], dtype=np.uint16)},
                        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))
    out = sentinel2_l2a_radiometry(bands=("R",)).apply(stack, _ctx(_grid()))
    # (DN - 1000)/10000 -> (500/10000, 1500/10000)
    np.testing.assert_allclose(out.bands["R"], [[0.05, 0.15]], rtol=1e-6)


def test_radiometry_clips():
    stack = RasterStack(bands={"R": np.array([[0, 20000]], dtype=np.uint16)},
                        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))
    out = Radiometry(scale=1/10000, offset=-1000, bands=("R",), clip=(0, 1)).apply(
        stack, _ctx(_grid())
    )
    assert out.bands["R"].min() == 0.0 and out.bands["R"].max() == 1.0


# --------------------------------------------------------------------------- #
# stretch
# --------------------------------------------------------------------------- #
def test_stretch_fixed_range():
    stack = RasterStack(bands={"R": np.array([[0.0, 0.15, 0.3]], dtype=np.float32)},
                        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))
    out = Stretch(mode="fixed", vmin=0.0, vmax=0.3).apply(stack, _ctx(_grid()))
    np.testing.assert_allclose(out.bands["R"], [[0, 127.5, 255]], atol=0.6)


def test_stretch_percentile():
    arr = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    stack = RasterStack(bands={"R": arr}, crs="EPSG:32632",
                        transform=(10, 0, 0, 0, -10, 0))
    out = Stretch(mode="percentile", pmin=0, pmax=100).apply(stack, _ctx(_grid()))
    assert out.bands["R"].min() == pytest.approx(0.0, abs=0.5)
    assert out.bands["R"].max() == pytest.approx(255.0, abs=0.5)


# --------------------------------------------------------------------------- #
# colorize
# --------------------------------------------------------------------------- #
def test_rgb_colorize():
    stack = RasterStack(
        bands={"R": np.full((2, 2), 300.0), "G": np.full((2, 2), 100.0),
               "B": np.full((2, 2), -5.0)},
        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0),
    )
    out = RGBColorize().apply(stack, _ctx(_grid()))
    assert out.bands["R"][0, 0] == 255  # clipped high
    assert out.bands["G"][0, 0] == 100
    assert out.bands["B"][0, 0] == 0    # clipped low
    assert out.bands["R"].dtype == np.uint8


def test_gray_colorize_replicates():
    stack = RasterStack(bands={"gray": np.full((2, 2), 128.0)},
                        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))
    out = GrayColorize("gray").apply(stack, _ctx(_grid()))
    assert set(out.bands) == {"R", "G", "B"}
    assert out.bands["R"][0, 0] == out.bands["G"][0, 0] == out.bands["B"][0, 0] == 128


# --------------------------------------------------------------------------- #
# warp
# --------------------------------------------------------------------------- #
def test_warp_identity_when_grid_matches():
    grid = _grid()
    stack = RasterStack(
        bands={"R": np.ones((grid.height, grid.width), dtype=np.float32)},
        crs=grid.crs, transform=grid.transform,
    )
    ctx = _ctx(grid)
    out = Warp().apply(stack, ctx)
    assert out is stack                      # identity, same object
    assert ctx.provenance.n_resamplings == 0


def test_warp_reprojects_when_crs_differs():
    grid = _grid()   # EPSG:32632
    # a source stack in EPSG:4326 covering the same rough area
    stack = RasterStack(
        bands={"R": np.ones((50, 50), dtype=np.float32)},
        crs="EPSG:4326",
        transform=(0.001, 0, 7.99, 0, -0.001, 46.01),
    )
    ctx = _ctx(grid)
    out = Warp().apply(stack, ctx)
    assert out.crs == grid.crs
    assert out.bands["R"].shape == (grid.height, grid.width)
    assert ctx.provenance.n_resamplings == 1


# --------------------------------------------------------------------------- #
# SAR transforms
# --------------------------------------------------------------------------- #
def test_linear_to_db():
    from eodata_fetchers.transforms.sar import LinearToDb
    stack = RasterStack(
        bands={"vv": np.array([[1.0, 0.1, 0.0]], dtype=np.float32)},
        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0),
    )
    out = LinearToDb(["vv"]).apply(stack, _ctx(_grid()))
    # 10*log10(1)=0 ; 10*log10(0.1)=-10 ; 0 clamped to floor -> very negative
    assert out.bands["vv"][0, 0] == pytest.approx(0.0, abs=1e-4)
    assert out.bands["vv"][0, 1] == pytest.approx(-10.0, abs=1e-3)
    assert out.bands["vv"][0, 2] < -50


def test_bandmath_ratio():
    from eodata_fetchers.transforms.sar import BandMath
    stack = RasterStack(
        bands={"vv": np.full((2, 2), -8.0, np.float32),
               "vh": np.full((2, 2), -15.0, np.float32)},
        crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0),
    )
    out = BandMath("ratio", {"vv": 1.0, "vh": -1.0}).apply(stack, _ctx(_grid()))
    np.testing.assert_allclose(out.bands["ratio"], 7.0)  # -8 - (-15)


# --------------------------------------------------------------------------- #
# Sentinel-2 per-scene BOA offset
# --------------------------------------------------------------------------- #
def _s2_ctx(scene_props):
    return TransformContext(target_grid=_grid(), provenance=Provenance("t", "t"),
                            options={"scene_props": scene_props})


def _s2_stack():
    return RasterStack(bands={"R": np.array([[1500, 2500]], dtype=np.uint16)},
                       crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))


def test_s2_offset_applied_for_new_baseline():
    from eodata_fetchers.transforms.radiometry import Sentinel2Radiometry
    out = Sentinel2Radiometry(("R",)).apply(_s2_stack(), _s2_ctx({"s2:processing_baseline": "05.11"}))
    np.testing.assert_allclose(out.bands["R"], [[0.05, 0.15]], rtol=1e-6)  # (DN-1000)/1e4


def test_s2_no_offset_for_old_baseline():
    from eodata_fetchers.transforms.radiometry import Sentinel2Radiometry
    out = Sentinel2Radiometry(("R",)).apply(_s2_stack(), _s2_ctx({"s2:processing_baseline": "03.00"}))
    np.testing.assert_allclose(out.bands["R"], [[0.15, 0.25]], rtol=1e-6)  # DN/1e4, no offset


def test_s2_missing_baseline_assumes_modern_and_warns():
    from eodata_fetchers.transforms.radiometry import Sentinel2Radiometry
    ctx = _s2_ctx({})
    out = Sentinel2Radiometry(("R",)).apply(_s2_stack(), ctx)
    np.testing.assert_allclose(out.bands["R"], [[0.05, 0.15]], rtol=1e-6)  # default -1000
    assert any("baseline" in w for w in ctx.provenance.warnings)


# --------------------------------------------------------------------------- #
# Warp and invalid pixels.
#
# Scaling transforms move the nodata *value* (and a clip can fold it back into
# the valid range), so by warp time only the mask is trustworthy. Invalid pixels
# ride along as NaN so GDAL drops them from the resampling kernel instead of
# averaging them into their valid neighbours.
# --------------------------------------------------------------------------- #
GSD, OX, OY = 10.0, 500000.0, 5000000.0
N = 64


def _half_valid_stack(dtype=np.float32, value=-10.0, fill=-100.0):
    """Left half real data, right half fill; mask marks the split."""
    arr = np.full((N, N), value, dtype=dtype)
    arr[:, N // 2:] = fill
    mask = np.ones((N, N), bool)
    mask[:, N // 2:] = False
    return RasterStack(
        bands={"b": arr}, crs="EPSG:32632",
        transform=(GSD, 0.0, OX, 0.0, -GSD, OY),
        masks={"b": mask}, nodata={"b": fill},
    )


def _shifted_grid():
    """Same CRS, half-pixel offset and a different gsd -> a genuine warp."""
    return TargetGrid("EPSG:32632",
                      (GSD * 1.1, 0.0, OX + 5, 0.0, -GSD * 1.1, OY - 5), N, N)


def test_warp_does_not_bleed_fill_into_valid_pixels():
    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"),
                           resampling="bilinear")
    out = Warp().apply(_half_valid_stack(), ctx)
    arr, mask = out.bands["b"], out.masks["b"]
    assert mask.any() and not mask.all()
    # every pixel the mask calls valid must carry the true value, including the
    # ones adjacent to the boundary
    np.testing.assert_allclose(arr[mask], -10.0, atol=1e-4)


def test_warp_marks_invalid_pixels_nan():
    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"))
    out = Warp().apply(_half_valid_stack(), ctx)
    assert np.isnan(out.bands["b"][~out.masks["b"]]).all()
    assert np.isnan(out.nodata["b"])


def test_warp_mask_is_derived_not_separately_reprojected():
    """One reproject per float band, not two: the mask falls out of isfinite."""
    import eodata_fetchers.transforms.warp as warp_mod

    calls = []
    real = warp_mod.reproject

    def counting(*a, **kw):
        calls.append(kw.get("src_nodata"))
        return real(*a, **kw)

    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"))
    warp_mod.reproject = counting
    try:
        Warp().apply(_half_valid_stack(), ctx)
    finally:
        warp_mod.reproject = real
    assert len(calls) == 1, f"expected 1 reproject for 1 band, got {len(calls)}"


def test_warp_integer_band_with_mask_still_gets_a_warped_mask():
    """uint8 can't hold NaN, so that path keeps the explicit mask reproject."""
    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"),
                           resampling="nearest")
    stack = _half_valid_stack(dtype=np.uint8, value=200, fill=0)
    out = Warp().apply(stack, ctx)
    assert out.bands["b"].dtype == np.uint8
    assert "b" in out.masks
    assert out.masks["b"].any() and not out.masks["b"].all()


def test_warp_counts_exactly_one_resampling():
    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"))
    Warp().apply(_half_valid_stack(), ctx)
    assert ctx.provenance.n_resamplings == 1


# --------------------------------------------------------------------------- #
# Stretch / colorize must survive the NaN that Warp introduces.
# --------------------------------------------------------------------------- #
def _nan_stack():
    arr = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32)
    return RasterStack(bands={"R": arr.copy(), "G": arr.copy(), "B": arr.copy()},
                       crs="EPSG:32632", transform=(10, 0, 0, 0, -10, 0))


@pytest.mark.parametrize("per_band", [False, True])
def test_stretch_percentile_ignores_nan_when_computing_stats(per_band):
    """A single NaN must not poison the percentiles.

    Checking only that the output is finite is not enough: NaN stats produce a
    NaN ``norm``, which the invalid-pixel guard then renders as 0 -- finite, but
    a uniformly black image. So assert the stretch actually spans the range of
    the *finite* values (1..4 here).
    """
    ctx = _ctx(_grid())
    out = Stretch(mode="percentile", per_band=per_band).apply(_nan_stack(), ctx)
    for band in out.bands.values():
        assert np.isfinite(band).all()
        assert band[0, 0] < 20, "the low finite value should map near 0"
        assert band[1, 1] > 235, "the high finite value should map near 255"
        assert band[1, 0] == 0, "the NaN pixel renders black"


def test_stretch_renders_invalid_pixels_black():
    ctx = _ctx(_grid())
    out = Stretch(mode="fixed", vmin=0.0, vmax=4.0).apply(_nan_stack(), ctx)
    assert out.bands["R"][1, 0] == 0.0        # the NaN pixel
    assert out.bands["R"][1, 1] == pytest.approx(255.0)


def test_colorize_never_casts_nan_to_uint8():
    ctx = _ctx(_grid())
    out = RGBColorize().apply(_nan_stack(), ctx)
    for band in out.bands.values():
        assert band.dtype == np.uint8
    assert out.bands["R"][1, 0] == 0


def test_fixed_stretch_without_bounds_fails_at_construction():
    """A source author should hear about this when writing the chain, not when
    a request hits it and dies inside numpy."""
    with pytest.raises(Misconfigured):
        Stretch(mode="fixed")
    with pytest.raises(Misconfigured):
        Stretch(mode="fixed", vmin=0.0)
    Stretch(mode="fixed", vmin=0.0, vmax=1.0)      # complete: fine
    Stretch(mode="percentile")                     # derives its own: fine


def test_landsat_c2l2_radiometry_shared_helper():
    from eodata_fetchers.transforms.radiometry import landsat_c2l2_radiometry
    stack = RasterStack(bands={"R": np.array([[10000, 20000]], dtype=np.uint16)},
                        crs="EPSG:32632", transform=(30, 0, 0, 0, -30, 0))
    out = landsat_c2l2_radiometry(("R",)).apply(stack, _ctx(_grid()))
    np.testing.assert_allclose(
        out.bands["R"], [[10000 * 2.75e-5 - 0.2, 20000 * 2.75e-5 - 0.2]], rtol=1e-5)


def _rgb_stack(dtype, shared_mask=True):
    """Three bands with different values and one validity mask (a reader's R, G, B)."""
    rng = np.random.default_rng(0)
    bands = {b: (rng.random((N, N)) * 200).astype(dtype) for b in "RGB"}
    mask = np.ones((N, N), bool)
    mask[:, N // 2:] = False
    masks = {b: (mask if shared_mask else mask.copy()) for b in "RGB"}
    return RasterStack(bands=bands, crs="EPSG:32632",
                       transform=(GSD, 0.0, OX, 0.0, -GSD, OY), masks=masks)


@pytest.mark.parametrize("dtype,calls", [(np.uint8, 2), (np.float32, 1)])
@pytest.mark.parametrize("shared_mask", [True, False])
def test_warp_reprojects_bands_sharing_a_mask_together(dtype, calls, shared_mask, monkeypatch):
    """One reproject for the three bands (plus one for an integer group's mask),
    with the same pixels as warping each band on its own."""
    import eodata_fetchers.transforms.warp as warp_mod

    tg = _shifted_grid()
    ctx = TransformContext(target_grid=tg, provenance=Provenance("t", "t"))
    seen = []
    real = warp_mod.reproject

    def counting(*a, **kw):
        seen.append(kw["source"].shape)
        return real(*a, **kw)
    monkeypatch.setattr(warp_mod, "reproject", counting)
    stack = _rgb_stack(dtype, shared_mask)
    out = Warp().apply(stack, ctx)
    assert len(seen) == calls and seen[0] == (3, N, N)

    for b in "RGB":
        one = RasterStack(bands={b: stack.bands[b]}, crs=stack.crs, transform=stack.transform,
                          masks={b: stack.masks[b]})
        ref = Warp().apply(one, TransformContext(target_grid=tg, provenance=Provenance("t", "t")))
        np.testing.assert_array_equal(out.bands[b], ref.bands[b])
        np.testing.assert_array_equal(out.masks[b], ref.masks[b])


def test_warp_keeps_bands_with_different_masks_apart(monkeypatch):
    import eodata_fetchers.transforms.warp as warp_mod

    seen = []
    real = warp_mod.reproject

    def counting(*a, **kw):
        seen.append(kw["source"].shape)
        return real(*a, **kw)
    monkeypatch.setattr(warp_mod, "reproject", counting)
    stack = _rgb_stack(np.float32)
    other = stack.masks["B"].copy()
    other[: N // 2] = False
    stack.masks["B"] = other
    Warp().apply(stack, _ctx(_shifted_grid()))
    assert sorted(seen) == [(1, N, N), (2, N, N)]


def test_warp_threads_follow_the_env(monkeypatch):
    from eodata_fetchers.transforms.warp import warp_threads

    monkeypatch.setenv("EODATA_WARP_THREADS", "3")
    assert warp_threads() == 3
    monkeypatch.delenv("EODATA_WARP_THREADS")
    assert 1 <= warp_threads() <= 8
