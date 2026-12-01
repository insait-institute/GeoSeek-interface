"""Planetary Computer raster sources (anonymous STAC + signed COG reads).

Each builder returns a self-contained :class:`SourcePlan` (discovery + reader +
transform chain + quality tier + attribution). Modalities import and compose
these directly, in priority order; nothing here is modality-specific beyond the
rendering choice baked into the transform chain.
"""
from __future__ import annotations

from ..core.spec import SourcePlan
from ..core.types import StorageKind
from ..discovery.stac import StacDiscovery
from ..io.auth import PCSigner
from ..transforms.colorize import GrayColorize, RGBColorize
from ..transforms.radiometry import landsat_c2l2_radiometry, sentinel2_l2a_radiometry
from ..transforms.sar import AmplitudeToDb, BandMath, LinearToDb
from ..transforms.stretch import Stretch
from ..transforms.warp import Warp
from ..io.net import HostPolicy

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
# What PC's STAC API takes: one collection per search (inventory() then searches
# per collection), and the fields extension (window searches ask only for what a
# record keeps; see discovery.stac._ITEM_FIELDS).
HOST_POLICIES = {
    # STAC search, keyed by provider so every collection shares one budget,
    # which is how the provider counts it.
    "pc": HostPolicy(rpm=120, max_concurrency=4, burst=10),
    # COG pixel reads, one token per header open or batched block-cache read
    # (GDAL's range requests inside a read are not counted). Separate from the
    # search key: blob storage is a different service. The breaker threshold
    # matches the concurrency, so one network blip that fails every read in
    # flight at once does not shut off a provider's pixels. Hrefs are SAS-signed:
    # a 403 is an expired token (a plan executed late), not a refusing host, so
    # it must not block the freshly signed reads behind it.
    "pc:cog": HostPolicy(rpm=600, max_concurrency=8, burst=60, breaker_threshold=8,
                         auth_trips_breaker=False),
}
_PC_SEARCH = dict(multi_collection=False, fields_ext=True)

# S1 RTC dB visualization ranges (gamma-naught).
VV_DB = (-25.0, 0.0)
VH_DB = (-30.0, -5.0)
RATIO_DB = (0.0, 15.0)


# --------------------------------------------------------------------------- #
# Sentinel-2 L2A RGB
# --------------------------------------------------------------------------- #
def sentinel2_l2a(ctx) -> SourcePlan:
    return SourcePlan(
        id="pc.sentinel-2-l2a", quality="l2a",
        discovery=StacDiscovery(
            PC_STAC, ["sentinel-2-l2a"], "pc.sentinel-2-l2a",
            storage=StorageKind.AZURE, signer=PCSigner(),
            asset_map={"R": "B04", "G": "B03", "B": "B02", "SCL": "SCL"}, native_gsd=10.0,   # SCL: aux QA band for cloud_over_bbox
            meta_cache=ctx.meta_cache, net=ctx.net, **_PC_SEARCH,
        ),
        reader=ctx.cog_reader(),
        transforms=[
            sentinel2_l2a_radiometry(bands=("R", "G", "B")),
            Warp(),
            Stretch(mode="fixed", vmin=0.0, vmax=0.3, gamma=0.8),
            RGBColorize(),
        ],
        bands=["R", "G", "B"],
        attribution="Contains modified Copernicus Sentinel-2 data (via Planetary Computer)",
        max_cloud=None,
        variants={"l2a"},
    )


# --------------------------------------------------------------------------- #
# Landsat 8/9 Collection-2 Level-2 RGB
# --------------------------------------------------------------------------- #
def landsat_c2l2(ctx) -> SourcePlan:
    return SourcePlan(
        id="pc.landsat-c2-l2", quality="c2l2",
        discovery=StacDiscovery(
            PC_STAC, ["landsat-c2-l2"], "pc.landsat-c2-l2",
            storage=StorageKind.AZURE, signer=PCSigner(),
            asset_map={"R": "red", "G": "green", "B": "blue", "qa_pixel": "qa_pixel"},   # qa_pixel: aux QA band for cloud_over_bbox
            native_gsd=30.0,
            query_filter={"platform": {"in": ["landsat-8", "landsat-9"]}},
            meta_cache=ctx.meta_cache, net=ctx.net, **_PC_SEARCH,
        ),
        reader=ctx.cog_reader(),
        transforms=[
            landsat_c2l2_radiometry(),
            Warp(),
            Stretch(mode="fixed", vmin=0.0, vmax=0.3, gamma=0.8),
            RGBColorize(),
        ],
        bands=["R", "G", "B"],
        attribution="Landsat imagery courtesy of USGS/NASA (via Planetary Computer)",
        max_cloud=None,
    )


# --------------------------------------------------------------------------- #
# Sentinel-1 RTC
# --------------------------------------------------------------------------- #
def _s1_discovery(ctx, asset_map=None):
    """RTC discovery. ``asset_map`` defaults to the VV/VH pair.

    It is a parameter rather than a constant because the map is part of the
    discovery cache key (``StacDiscovery._cache_key``): each polarisation plan
    gets its own cache entry, so adding one never invalidates another's.
    """
    return StacDiscovery(
        PC_STAC, ["sentinel-1-rtc"], "pc.sentinel-1-rtc",
        storage=StorageKind.AZURE, signer=PCSigner(),
        asset_map=asset_map or {"vv": "vv", "vh": "vh"}, native_gsd=10.0,
        meta_cache=ctx.meta_cache, net=ctx.net, **_PC_SEARCH,
    )


_S1_ATTR = "Contains modified Copernicus Sentinel-1 data (RTC via Planetary Computer)"


def sentinel1_rtc_vv_mono(ctx) -> SourcePlan:
    return SourcePlan(
        id="pc.sentinel-1-rtc.vv_mono", quality="rtc",
        discovery=_s1_discovery(ctx), reader=ctx.cog_reader(),
        transforms=[
            LinearToDb(["vv"]),
            Warp(),
            Stretch(mode="fixed", vmin=VV_DB[0], vmax=VV_DB[1], bands=["vv"]),
            GrayColorize("vv"),
        ],
        bands=["vv"], attribution=_S1_ATTR, variants={"vv_mono"},
    )


def sentinel1_rtc_vv_vh(ctx) -> SourcePlan:
    return SourcePlan(
        id="pc.sentinel-1-rtc.vv_vh", quality="rtc",
        discovery=_s1_discovery(ctx), reader=ctx.cog_reader(),
        transforms=[
            LinearToDb(["vv", "vh"]),
            Warp(),
            BandMath("ratio", {"vv": 1.0, "vh": -1.0}),
            Stretch(mode="fixed", vmin=VV_DB[0], vmax=VV_DB[1], bands=["vv"]),
            Stretch(mode="fixed", vmin=VH_DB[0], vmax=VH_DB[1], bands=["vh"]),
            Stretch(mode="fixed", vmin=RATIO_DB[0], vmax=RATIO_DB[1], bands=["ratio"]),
            RGBColorize(r="vv", g="vh", b="ratio"),
        ],
        bands=["vv", "vh"], attribution=_S1_ATTR, variants={"vv_vh"},
    )


_S1_GRD_ATTR = "Contains modified Copernicus Sentinel-1 data (GRD via Planetary Computer)"

# GRD digital numbers are uncalibrated and their absolute level varies scene to scene, so the
# fixed dB window the RTC chains use does not transfer. 2-98% per scene is what keeps open water,
# sea ice and a berg all legible in one frame.
_GRD_STRETCH = dict(mode="percentile", pmin=2.0, pmax=98.0)


def _s1_grd_discovery(ctx, asset_map):
    return StacDiscovery(
        PC_STAC, ["sentinel-1-grd"], "pc.sentinel-1-grd",
        storage=StorageKind.AZURE, signer=PCSigner(),
        asset_map=asset_map, native_gsd=40.0,      # EW mode; IW is 10 m, warp handles either
        meta_cache=ctx.meta_cache, net=ctx.net, **_PC_SEARCH,
    )


def _s1_grd_plan(ctx, pol: str) -> SourcePlan:
    """Detected-amplitude GRD in `pol`, georeferenced from its GCPs.

    Last resort of the Sentinel-1 chain, reached only where NO RTC scene exists. That is not a
    rare corner: Planetary Computer produces RTC essentially over land, so an iceberg in the open
    Southern Ocean has plenty of acquisitions and no RTC at all -- measured on 145 failing drift
    positions, 80% had no RTC scene within +/-1 day while 78% had a GRD one, and 64% of them
    covered at least half a 100 km frame.

    Over water the missing terrain correction costs nothing (there is no terrain), which is why
    this is a genuine fall-back rather than a degraded one for that case; provenance still records
    the tier and the warning so a land-side consumer can tell the difference.
    """
    return SourcePlan(
        id=f"pc.sentinel-1-grd.{pol}_mono", quality="grd_degraded",
        discovery=_s1_grd_discovery(ctx, {pol: pol}), reader=ctx.gcp_reader(),
        transforms=[
            AmplitudeToDb([pol]),
            Warp(),
            Stretch(bands=[pol], **_GRD_STRETCH),
            GrayColorize(pol),
        ],
        bands=[pol], attribution=_S1_GRD_ATTR, variants={"vv_mono"},
        rank_by_coverage=True,
        degraded_warning=("Sentinel-1 GRD: detected amplitude, not terrain-corrected "
                          "gamma-naught; levels are not comparable between scenes"),
        require_coverage=0.5,
    )


def sentinel1_grd_hh_mono(ctx) -> SourcePlan:
    return _s1_grd_plan(ctx, "hh")


def sentinel1_grd_vv_mono(ctx) -> SourcePlan:
    return _s1_grd_plan(ctx, "vv")


def sentinel1_rtc_hh_mono(ctx) -> SourcePlan:
    """Single co-pol fall-back for scenes acquired in HH.

    Polar and sea-ice acquisitions are HH (or HH+HV), not VV: an Antarctic RTC
    item carries exactly one asset, ``hh``. The VV plans then fail the band
    check in the COG reader with ``Misconfigured`` -- a ``FailOverError``, so the
    pipeline advances here rather than to ``NoDataAvailable``. Kept as a separate
    plan (instead of widening the VV plans' asset map) so that anywhere VV
    exists, nothing about the served scene, the bands read or the discovery
    cache key changes.

    HH gamma-naught over open water and ice spans the same range as VV, so the
    rendering is identical bar the band name.
    """
    return SourcePlan(
        id="pc.sentinel-1-rtc.hh_mono", quality="rtc",
        discovery=_s1_discovery(ctx, {"hh": "hh"}), reader=ctx.cog_reader(),
        transforms=[
            LinearToDb(["hh"]),
            Warp(),
            Stretch(mode="fixed", vmin=VV_DB[0], vmax=VV_DB[1], bands=["hh"]),
            GrayColorize("hh"),
        ],
        bands=["hh"], attribution=_S1_ATTR, variants={"vv_mono"},
        rank_by_coverage=True,
        # SAR carries no cloud cover, so ``rank_best_scene`` ranks on recency
        # alone and will happily pick a frame whose footprint clips a corner of
        # a large AOI. Polar AOIs are large (a tabular berg is tens of km), so
        # require half the AOI covered: on a 100 km box this both rejects
        # useless frames and makes the ranker choose the covering scene of the
        # same date over the clipping one (A68 calving: 98% -> 26% blank).
        require_coverage=0.5,
    )
