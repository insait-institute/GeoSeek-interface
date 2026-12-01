"""NASA GIBS rendered true-color tile sources (keyless WMTS).

Finished RGB browse tiles, so the transform chain is just Warp -> RGBColorize.
"""
from __future__ import annotations

from ..cache.ttl import DAY, settled_ttl
from ..core.spec import SourcePlan
from ..discovery.wmts import WmtsDiscovery
from ..io.tiles import TileReader
from ..transforms.colorize import RGBColorize
from ..transforms.warp import Warp
from ..io.net import HostPolicy

GIBS_BASE = (
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/{layer}/default/{{time}}/"
    "GoogleMapsCompatible_Level{level}/{{z}}/{{y}}/{{x}}.{ext}"
)
# GIBS CDN: generous fair-use, but stay reasonable and lightly spaced.
HOST_POLICIES = {"gibs": HostPolicy(rpm=240, max_concurrency=4, burst=8)}
GIBS_ATTR = "Imagery courtesy of NASA EOSDIS GIBS"
_GIBS_MAX_ZOOM = 9   # true-color Level9 ~ 250 m/px at the equator


def _tile_ttl(date: str):
    """A tile is keyed by its date, so a past day's tile is final -- except that
    the ``best`` endpoint serves near-real-time imagery first and swaps in the
    science-quality product later. Short-lived while that can happen, then kept."""
    return settled_ttl(date, fresh=DAY, settle_days=30)


def _gibs_source(source_id: str, layer: str, ctx, *, max_zoom: int = _GIBS_MAX_ZOOM, ext: str = "jpg") -> SourcePlan:
    """`max_zoom`/`ext` follow the layer's TileMatrixSet and format in GIBS' GetCapabilities
    (true colour: Level9 jpeg)."""
    return SourcePlan(
        id=source_id, quality="gibs_render",
        discovery=WmtsDiscovery(
            source_id, GIBS_BASE.format(layer=layer, level=max_zoom, ext=ext),
            max_zoom=max_zoom, attribution=GIBS_ATTR,
        ),
        reader=TileReader(ctx.net, ctx.tile_cache, host_key="gibs", tile_ttl=_tile_ttl),
        transforms=[Warp(), RGBColorize()],
        bands=["R", "G", "B"], attribution=GIBS_ATTR,
    )


def modis_terra(ctx) -> SourcePlan:
    return _gibs_source(
        "gibs.modis-terra", "MODIS_Terra_CorrectedReflectance_TrueColor", ctx
    )


def viirs_noaa20(ctx) -> SourcePlan:
    return _gibs_source(
        "gibs.viirs-noaa20", "VIIRS_NOAA20_CorrectedReflectance_TrueColor", ctx
    )
