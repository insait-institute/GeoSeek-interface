"""Geometry / planning layer — pure, no network, no GDAL I/O.

Turns an :class:`ImageRequest` into a concrete :class:`TargetGrid`, chooses the
"least area distortion" CRS for ``crs="auto"``, selects WebMercator zoom levels,
and snaps a target grid onto a source pixel grid to enable zero-resampling reads.

Everything here is deterministic and unit-testable without any external service.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Tuple

from pyproj import CRS, Transformer

from .errors import InvalidRequest
from .types import CRSSpec, ImageRequest, TargetGrid

# WebMercator ground resolution at zoom 0, latitude 0 (m/px), tile size 256.
_WEBMERC_RES0 = 156543.03392804097
POLAR_LAT_LIMIT = 80.0  # above this |lat|, UTM is unusable -> polar stereographic

# Ceiling on output raster area (10000x10000). A 3-band float32 stack at this
# size is already ~1.2 GB before the warp destination, so anything past it is
# almost certainly an accidental radius_m/gsd combination rather than intent.
MAX_OUTPUT_PIXELS = 100_000_000


# Parsed CRSs and transformers are cached: a composite plans up to 64 scenes,
# each needing the same few. pyproj (>= 3.1) objects are thread-safe.
@lru_cache(maxsize=256)
def crs_of(crs_str: str) -> CRS:
    """``CRS.from_user_input``, cached."""
    return CRS.from_user_input(crs_str)


@lru_cache(maxsize=256)
def transformer(src: str, dst: str) -> Transformer:
    """An ``always_xy`` transformer from ``src`` to ``dst``, cached."""
    return Transformer.from_crs(src, dst, always_xy=True)


# EPSG codes for the Universal Polar Stereographic system (WGS84).
EPSG_UPS_NORTH = 5041
EPSG_UPS_SOUTH = 5042


# --------------------------------------------------------------------------- #
# CRS selection
# --------------------------------------------------------------------------- #
def utm_epsg(lat: float, lon: float) -> int:
    """EPSG code of the UTM zone containing ``(lat, lon)``."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 if lat >= 0 else 32700) + zone


def laea_proj4(lat: float, lon: float) -> str:
    """A Lambert Azimuthal Equal-Area PROJ string centered on the point.

    Exact-area at the center, minimal area distortion over a small AOI.
    """
    return (
        f"+proj=laea +lat_0={lat:.8f} +lon_0={lon:.8f} "
        f"+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )


def resolve_crs(spec: CRSSpec, lat: float, lon: float) -> str:
    """Resolve a CRS spec to a concrete CRS identifier string.

    * ``"auto"``  -> local UTM, or Universal Polar Stereographic if |lat| > 80.
    * ``"equal_area"`` -> per-request LAEA centered on the point (PROJ string).
    * ``"webmercator"`` -> ``"EPSG:3857"``.
    * anything else is treated as an explicit CRS identifier and passed through.
    """
    if spec == "auto":
        if abs(lat) > POLAR_LAT_LIMIT:
            return f"EPSG:{EPSG_UPS_NORTH if lat >= 0 else EPSG_UPS_SOUTH}"
        return f"EPSG:{utm_epsg(lat, lon)}"
    if spec == "equal_area":
        return laea_proj4(lat, lon)
    if spec == "webmercator":
        return "EPSG:3857"
    return spec


def _crs_scale_at(crs_str: str, lat: float) -> float:
    """Meters-in-CRS per ground-meter at ``lat`` (approx).

    WebMercator stretches by 1/cos(lat); UTM/LAEA/UPS are metric and ~1 over a
    small AOI, so ``radius_m`` and ``gsd`` are interpreted as true ground meters
    for those. Only WebMercator needs the correction.
    """
    if crs_of(crs_str).to_epsg() == 3857:
        return 1.0 / math.cos(math.radians(lat))
    return 1.0


def grid_center_lat(grid: TargetGrid) -> float:
    """Latitude of the grid center (EPSG:4326)."""
    minx, miny, maxx, maxy = grid.bounds()
    _, lat = transformer(grid.crs, "EPSG:4326").transform((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    return lat


def to_ground_gsd(crs_str: str, gsd: float, lat: float) -> float:
    """Convert a pixel size expressed in ``crs_str`` units to ground metres.

    Metric CRSs (UTM/LAEA/UPS) already store ground metres, so this is the
    identity for them. WebMercator stores metres inflated by 1/cos(lat).

    Use this before comparing *any* two resolutions that might live in different
    CRSs — an asset's native GSD against a target GSD, for instance. Comparing
    them raw silently treats 44.3 WebMercator units as 44.3 ground metres, which
    picks the wrong overview and misreports the source resolution.

    A geographic CRS (EPSG:4326) stores
    degrees; ``gsd`` is taken as the *x* pixel size, the one a GeoTIFF transform's
    ``a`` term gives, so one degree of longitude is 111.32 km * cos(lat).
    """
    if crs_of(crs_str).is_geographic:
        return gsd * 111_320.0 * math.cos(math.radians(lat))
    return gsd / _crs_scale_at(crs_str, lat)


def ground_gsd(grid: TargetGrid) -> float:
    """The grid's *ground* resolution in metres/px, regardless of its CRS.

    Metric CRSs (UTM/LAEA/UPS) already store ground metres in the transform, so
    this returns ``gsd_x`` unchanged. WebMercator stores metres inflated by
    1/cos(lat), so this divides it back out — giving a value directly comparable
    to a source's native (metric) GSD for overview / zoom selection.
    """
    if crs_of(grid.crs).to_epsg() == 3857:
        return to_ground_gsd(grid.crs, grid.gsd_x, grid_center_lat(grid))
    return grid.gsd_x


# --------------------------------------------------------------------------- #
# WebMercator zoom
# --------------------------------------------------------------------------- #
def webmercator_resolution(lat: float, zoom: int, tile_size: int = 256) -> float:
    """Ground resolution (m/px) of a WebMercator tile grid at ``lat``/``zoom``."""
    return _WEBMERC_RES0 * math.cos(math.radians(lat)) * 256.0 / tile_size / (2 ** zoom)


def select_webmercator_zoom(
    lat: float, target_gsd: float, tile_size: int = 256, max_zoom: int = 24
) -> int:
    """Smallest zoom whose tile resolution at ``lat`` is <= ``target_gsd``.

    Uses the latitude-correct resolution so we neither over- nor under-zoom.
    """
    if target_gsd <= 0:
        raise InvalidRequest("target_gsd must be positive")
    for z in range(0, max_zoom + 1):
        if webmercator_resolution(lat, z, tile_size) <= target_gsd:
            return z
    return max_zoom


# --------------------------------------------------------------------------- #
# Size / GSD resolution
# --------------------------------------------------------------------------- #
def _resolve_size_gsd(
    req: ImageRequest,
    default_gsd: Optional[float],
    default_size: Optional[int] = None,
) -> Tuple[int, int, float, float]:
    """Return (width, height, gsd_x_ground, gsd_y_ground).

    ``radius_m`` + exactly one of ``size`` / ``gsd`` pins the grid. If both are
    given they must agree within tolerance. If neither, the modality's
    ``default_gsd`` is used, then its ``default_size``.

    A modality declares ``default_size`` instead of ``default_gsd`` when it has
    no native resolution to fall back on — a rendered basemap looks the same at
    any scale, so "give me a 512 px picture of this area" is the meaningful
    default, whereas a fixed metres-per-pixel silently turns a large ``radius_m``
    into an enormous raster.
    """
    if req.radius_m <= 0:
        raise InvalidRequest("radius_m must be positive")
    side = 2.0 * req.radius_m
    size = req.size_wh()

    if size is not None:
        w, h = size
        if w <= 0 or h <= 0:
            raise InvalidRequest("size must be positive")
        gsd_x = side / w
        gsd_y = side / h
        if req.gsd is not None:
            # Both given: verify the implied gsd matches within 1%.
            implied = side / req.gsd
            for n in (w, h):
                if abs(n - implied) / implied > 0.01:
                    raise InvalidRequest(
                        f"size {size} and gsd {req.gsd} disagree "
                        f"(side={side}m implies ~{implied:.1f}px)"
                    )
        return w, h, gsd_x, gsd_y

    gsd = req.gsd if req.gsd is not None else default_gsd
    if gsd is None and default_size is not None:
        n = int(default_size)
        if n <= 0:
            raise InvalidRequest("default_size must be positive")
        return n, n, side / n, side / n
    if gsd is None:
        raise InvalidRequest(
            "one of size / gsd must be given "
            "(or a modality default_gsd / default_size)"
        )
    if gsd <= 0:
        raise InvalidRequest("gsd must be positive")
    n = max(1, round(side / gsd))
    return n, n, gsd, gsd


# --------------------------------------------------------------------------- #
# Grid resolution
# --------------------------------------------------------------------------- #
def resolve_target_grid(
    req: ImageRequest,
    default_gsd: Optional[float] = None,
    default_size: Optional[int] = None,
    *,
    max_pixels: Optional[int] = MAX_OUTPUT_PIXELS,
) -> TargetGrid:
    """Resolve an :class:`ImageRequest` into a north-up :class:`TargetGrid`.

    The AOI is a square of side ``2*radius_m`` centered on ``(lat, lon)`` in the
    chosen CRS. Output pixel size equals the requested/derived ground GSD,
    corrected for the CRS's local scale (only WebMercator differs from ~1).

    ``max_pixels`` caps ``width * height``: a large ``radius_m`` combined with a
    fine ``gsd`` is easy to ask for by accident and would allocate tens of
    gigabytes before any source is even contacted. Pass ``None`` to disable.
    """
    crs_str = resolve_crs(req.crs, req.lat, req.lon)
    w, h, gsd_x_g, gsd_y_g = _resolve_size_gsd(req, default_gsd, default_size)

    if max_pixels is not None and w * h > max_pixels:
        raise InvalidRequest(
            f"requested grid {w}x{h} = {w * h:,} px exceeds max_pixels "
            f"({max_pixels:,}); reduce radius_m ({req.radius_m:g} m) or "
            f"coarsen gsd ({gsd_x_g:.3g} m/px)"
        )

    scale = _crs_scale_at(crs_str, req.lat)
    gsd_x = gsd_x_g * scale
    gsd_y = gsd_y_g * scale

    cx, cy = transformer("EPSG:4326", crs_str).transform(req.lon, req.lat)

    half_x = (w * gsd_x) / 2.0
    half_y = (h * gsd_y) / 2.0
    origin_x = cx - half_x
    origin_y = cy + half_y  # north-up: top-left is max-y

    transform = (gsd_x, 0.0, origin_x, 0.0, -gsd_y, origin_y)
    return TargetGrid(crs=crs_str, transform=transform, width=w, height=h)


# --------------------------------------------------------------------------- #
# Grid snapping (enables zero-resampling reads)
# --------------------------------------------------------------------------- #
def _same_crs(a: str, b: str) -> bool:
    try:
        return crs_of(a) == crs_of(b)
    except Exception:
        return False


def snap_grid_to_asset(
    grid: TargetGrid,
    asset_crs: str,
    asset_origin: Tuple[float, float],
    asset_gsd: float,
    gsd_tol: float = 1e-3,
) -> Optional[TargetGrid]:
    """Snap ``grid`` onto the asset's pixel grid, or return ``None``.

    Returns a snapped :class:`TargetGrid` (origin shifted by <= half a pixel, GSD
    replaced by the asset's) **iff** the CRS matches and the GSD matches within
    ``gsd_tol`` (relative). Reading such a grid from the asset requires **zero**
    resampling. If the grids are incompatible, returns ``None`` and the caller
    must warp (one resampling).
    """
    if not _same_crs(grid.crs, asset_crs):
        return None
    if abs(grid.gsd_x - asset_gsd) / asset_gsd > gsd_tol:
        return None
    if abs(grid.gsd_y - asset_gsd) / asset_gsd > gsd_tol:
        return None

    ax, ay = asset_origin
    _, _, ox, _, _, oy = grid.transform
    # Snap top-left origin to the nearest asset pixel corner.
    col = round((ox - ax) / asset_gsd)
    row = round((ay - oy) / asset_gsd)
    snapped_x = ax + col * asset_gsd
    snapped_y = ay - row * asset_gsd

    transform = (asset_gsd, 0.0, snapped_x, 0.0, -asset_gsd, snapped_y)
    return TargetGrid(
        crs=grid.crs, transform=transform, width=grid.width, height=grid.height
    )


def grid_bbox_4326(grid: TargetGrid) -> Tuple[float, float, float, float]:
    """AOI bounding box in EPSG:4326 (west, south, east, north)."""
    minx, miny, maxx, maxy = grid.bounds()
    tr = transformer(grid.crs, "EPSG:4326")
    xs, ys = [], []
    for x, y in [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]:
        lon, lat = tr.transform(x, y)
        xs.append(lon)
        ys.append(lat)
    return (min(xs), min(ys), max(xs), max(ys))
