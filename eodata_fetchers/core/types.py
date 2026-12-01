"""Shared datatypes for eodata_fetchers.

These are deliberately dependency-light (dataclasses + a few pyproj/shapely
types) so the geometry/planning layer stays pure and unit-testable without any
network or GDAL involvement.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple, Union

from PIL import Image

# --------------------------------------------------------------------------- #
# Time
# --------------------------------------------------------------------------- #
# A point in time, a closed interval, or None (=> "latest available").
TimeInstant = _dt.datetime
TimeRange = Tuple[_dt.datetime, _dt.datetime]
TimeSpec = Optional[Union[TimeInstant, TimeRange]]

# A CRS is referenced by an authority string ("EPSG:32633") or one of the
# symbolic auto-selection modes resolved by the geometry layer.
CRSMode = Literal["auto", "equal_area", "webmercator"]
CRSSpec = Union[str, CRSMode]


class StorageKind(str, Enum):
    """How an asset's bytes are physically reached."""

    HTTP = "http"          # plain HTTPS GET (optionally signed URL)
    AZURE = "azure"        # Azure blob (PC signed hrefs)
    TILE = "tile"          # WMTS/XYZ tile endpoint


class ResamplingMethod(str, Enum):
    NEAREST = "nearest"
    BILINEAR = "bilinear"
    CUBIC = "cubic"
    LANCZOS = "lanczos"
    AVERAGE = "average"


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ImageRequest:
    """A raster fetch request centered on a geographic point.

    The AOI is a *square* of side ``2 * radius_m`` centered on ``(lat, lon)``.
    The output grid is pinned by ``radius_m`` plus exactly one of ``size`` /
    ``gsd`` (validated in ``core.geometry``).
    """

    lat: float
    lon: float
    radius_m: float
    time: TimeSpec = None
    size: Optional[Union[int, Tuple[int, int]]] = None   # px; int -> square
    gsd: Optional[float] = None                            # m/px
    crs: CRSSpec = "auto"
    resampling: ResamplingMethod = ResamplingMethod.BILINEAR
    # Cloud-cover ceiling in percent. None (default) -> no limit: every scene in
    # the window is a candidate and the clearest is served first.
    max_cloud: Optional[float] = None
    # True (default): when the served scene does not cover the whole grid (a
    #   frame wider than a tile, a swath edge), the remaining scenes of the window
    #   are read onto the same grid in rank order and composited first-valid until
    #   the grid is full. Every scene used is listed in provenance.asset_ids.
    # False: one scene only.
    composite: bool = True
    # Explicit scenes to serve (AssetRefs from ``inventory`` or a previous discovery): the fetch skips
    # discovery and ranks/composites these, per source plan by ``source_id``. None -> discover.
    scenes: Optional[List["AssetRef"]] = None
    # False (default): let a reader snap the window onto the source pixel grid
    #   when CRS and resolution already match -- zero resamplings, at the cost of
    #   a sub-pixel origin shift that differs per source.
    # True: land on exactly the requested grid, costing one resample. Needed when
    #   several sources must stack pixel-for-pixel, since each would otherwise
    #   snap to its own tile origin.
    exact_grid: bool = False

    def size_wh(self) -> Optional[Tuple[int, int]]:
        """Normalize ``size`` to a (width, height) tuple, or None."""
        if self.size is None:
            return None
        if isinstance(self.size, int):
            return (self.size, self.size)
        return tuple(self.size)  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Grids
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TargetGrid:
    """The resolved output grid: a CRS + affine + raster dimensions.

    ``transform`` is a GDAL-style affine as a 6-tuple ``(a, b, c, d, e, f)``
    mapping pixel (col, row) -> CRS (x, y):
        x = a*col + b*row + c
        y = d*col + e*row + f
    For a north-up grid: a = gsd_x, e = -gsd_y, b = d = 0.
    """

    crs: str                              # authority string, e.g. "EPSG:32633"
    transform: Tuple[float, float, float, float, float, float]
    width: int
    height: int

    @property
    def gsd_x(self) -> float:
        return abs(self.transform[0])

    @property
    def gsd_y(self) -> float:
        return abs(self.transform[4])

    def bounds(self) -> Tuple[float, float, float, float]:
        """(minx, miny, maxx, maxy) in the grid CRS."""
        a, b, c, d, e, f = self.transform
        # corners at (0,0) and (width, height)
        x0, y0 = c, f
        x1 = a * self.width + b * self.height + c
        y1 = d * self.width + e * self.height + f
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def provider_of(source_id: str) -> str:
    """The provider a source id names by convention (``"pc.sentinel-2-l2a"`` -> ``"pc"``).

    Only the default: a discovery may declare another (``Discovery.provider``).
    The provider keys the host policies (``"pc"``, ``"pc:cog"``) and the block
    cache's cell sizes. This is the one place the prefix is parsed.
    """
    return source_id.split(".", 1)[0]


@dataclass(frozen=True)
class AssetRef:
    """A concrete, fetchable reference produced by the discovery layer."""

    id: str
    source_id: str
    datetime: Optional[_dt.datetime]
    footprint: object                     # shapely geometry in EPSG:4326
    crs: str                              # native CRS of the asset
    native_gsd: float
    assets: Dict[str, str]                # band/role -> href or tile-template
    storage: StorageKind
    props: Dict[str, object] = field(default_factory=dict)
    # Whose service serves it (host policies, cell sizes); set by the discovery,
    # defaulting to ``provider_of(source_id)``.
    provider: str = ""
    # Signs an href for download (``PCSigner``), or None. ``assets`` stay unsigned.
    signer: Optional[object] = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if not self.provider:
            object.__setattr__(self, "provider", provider_of(self.source_id))

    def href(self, band: str) -> str:
        """``band``'s href ready to download: signed when the asset has a signer.

        Signing happens here, when a read needs the network, not at discovery:
        a read served from the cache then signs nothing (no token request), and
        a download long after discovery never uses an expired link.
        """
        href = self.assets[band]
        return href if self.signer is None else self.signer.sign(href)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class Provenance:
    """Everything needed to audit which source/scene/tier served a sample."""

    source_id: str
    quality_tier: str
    asset_ids: List[str] = field(default_factory=list)
    datetimes: List[_dt.datetime] = field(default_factory=list)
    actual_gsd: float = 0.0           # ground m/px of the delivered grid
    source_gsd: Optional[float] = None  # ground m/px actually available upstream
    scene_selection: str = ""         # how the served scene was picked
    crs: str = ""
    # Catalogue cloud cover in percent (``eo:cloud_cover``), weighted by the share
    # of the frame each scene filled; None when no served scene has a figure.
    # Catalogue figures cover each scene's whole tile, not the AOI.
    cloud_fraction: Optional[float] = None
    # Per scene, index-aligned with ``asset_ids``: its catalogue cloud figure
    # (None if it has none) and the fraction of the frame's pixels it supplied.
    scene_cloud: List[Optional[float]] = field(default_factory=list)
    scene_shares: List[float] = field(default_factory=list)
    resampling_log: List[str] = field(default_factory=list)
    cache: Dict[str, object] = field(default_factory=dict)
    attribution: str = ""
    warnings: List[str] = field(default_factory=list)

    def note_resample(self, description: str) -> None:
        self.resampling_log.append(description)

    @property
    def n_resamplings(self) -> int:
        return len(self.resampling_log)


@dataclass
class FetchResult:
    """The primary raster result. ``image`` is a PIL RGB image."""

    image: Image.Image
    grid: TargetGrid
    provenance: Provenance

    def attributed(self, **stamp_kw) -> Image.Image:
        """A copy of ``image`` with the credit line drawn on it (for display).

        ``image`` itself is never stamped; see :mod:`core.attribution`.
        """
        from .attribution import provenance_text, stamp
        return stamp(self.image, provenance_text(self.provenance), **stamp_kw)
