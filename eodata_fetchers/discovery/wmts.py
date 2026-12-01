"""WMTS/XYZ 'discovery' — trivial: the layer exists for a resolved date.

Returns a single :class:`AssetRef` whose ``assets['tile']`` is a URL template with
``{z}/{x}/{y}`` placeholders and the time dimension already filled. The
:class:`~eodata_fetchers.io.tiles.TileReader` computes the actual tile set from
the target grid.
"""
from __future__ import annotations

import datetime as _dt
from typing import List, Optional

from shapely.geometry import box

from ..core.timespec import normalize_timespec
from ..core.types import AssetRef, StorageKind
from .base import Discovery, DiscoveryQuery


def resolve_date(time, fallback_lag_days: int = 2) -> Optional[str]:
    """Resolve a time spec to a single ``YYYY-MM-DD`` string for a WMTS ``TIME``.

    Deliberately *not* ``core.timespec.normalize_timespec``: a per-date tile
    endpoint (GIBS) needs one calendar day, not the ``(lo, hi)`` window that
    raster discovery uses. The rules are aligned where they can be — a
    range takes its end day, an instant takes its own day — but ``None`` maps to
    "a recent day with data" (today minus a lag) rather than "unbounded", which
    a single-date endpoint can't express.
    """
    if time is None:
        d = _dt.date.today() - _dt.timedelta(days=fallback_lag_days)
        return d.isoformat()
    if isinstance(time, tuple):
        end = time[1]
        return end.date().isoformat() if isinstance(end, _dt.datetime) else str(end)
    if isinstance(time, _dt.datetime):
        return time.date().isoformat()
    return str(time)


def _day(v) -> _dt.date:
    """The calendar day of a window bound: a datetime, a date or an ISO string (as ``resolve_date`` takes)."""
    if isinstance(v, _dt.datetime):
        return v.date()
    if isinstance(v, _dt.date):
        return v
    return _dt.date.fromisoformat(str(v)[:10])


class WmtsDiscovery(Discovery):
    def __init__(
        self,
        source_id: str,
        url_template: str,          # contains {time} (optional), {z}, {x}, {y}
        *,
        max_zoom: int = 9,
        tile_size: int = 256,
        has_time: bool = True,
        tile_crs: str = "EPSG:3857",
        attribution: str = "",
    ):
        self.source_id = source_id
        self.url_template = url_template
        self.max_zoom = max_zoom
        self.tile_size = tile_size
        self.has_time = has_time
        self.tile_crs = tile_crs
        self.attribution = attribution

    def discover(self, query: DiscoveryQuery) -> List[AssetRef]:
        date = resolve_date(query.time) if self.has_time else ""
        template = (
            self.url_template.replace("{time}", date) if self.has_time
            else self.url_template
        )
        ref = AssetRef(
            id=f"{self.source_id}@{date or 'static'}",
            source_id=self.source_id,
            datetime=(_dt.datetime.fromisoformat(date) if date else None),
            footprint=box(*query.bbox),
            crs=self.tile_crs,
            native_gsd=0.0,   # depends on zoom; resolved by the reader
            assets={"tile": template},
            storage=StorageKind.TILE, provider=self.provider,
            props={"max_zoom": self.max_zoom, "tile_size": self.tile_size,
                   "time": date, "layer": self.source_id},
        )
        return [ref]

    def inventory(self, query: DiscoveryQuery) -> List[AssetRef]:
        """A daily layer has no catalogue: one ref per calendar day of the window, without network."""
        if not self.has_time:
            return self.discover(query)
        lo, hi = normalize_timespec(query.time)
        out, d, last = [], _day(lo), _day(hi)
        while d <= last:
            t = _dt.datetime.combine(d, _dt.time(12, 0))
            out += self.discover(DiscoveryQuery(bbox=query.bbox, time=t))
            d += _dt.timedelta(days=1)
        return out
