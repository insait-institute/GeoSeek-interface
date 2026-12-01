"""The agent's frame of reference: km east/north of the start point, days counted from the start day.

Positions use an azimuthal equidistant projection centred on the start point, so a distance read in km is a true
ground distance in every direction, at any latitude. The real coordinates and dates stay inside the client: the
backend and the logs get lat/lon and ISO dates, the model only offsets.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from pyproj import CRS, Transformer


@dataclass
class Frame:
    lat0: float
    lon0: float
    day0: str  # YYYY-MM-DD

    @cached_property
    def _fwd(self) -> Transformer:
        aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={self.lat0} +lon_0={self.lon0} +datum=WGS84 +units=m +no_defs")
        return Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)

    @cached_property
    def _inv(self) -> Transformer:
        aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={self.lat0} +lon_0={self.lon0} +datum=WGS84 +units=m +no_defs")
        return Transformer.from_crs(aeqd, "EPSG:4326", always_xy=True)

    def to_latlon(self, east_km: float, north_km: float) -> tuple[float, float]:
        lon, lat = self._inv.transform(east_km * 1000.0, north_km * 1000.0)
        return lat, lon

    def to_km(self, lat: float, lon: float) -> tuple[float, float]:
        x, y = self._fwd.transform(lon, lat)
        return x / 1000.0, y / 1000.0

    def date(self, offset: int) -> str:
        return (dt.date.fromisoformat(self.day0) + dt.timedelta(days=int(offset))).isoformat()

    def offset(self, date: str) -> int:
        return (dt.date.fromisoformat(date[:10]) - dt.date.fromisoformat(self.day0)).days


# ------------------------------------------------------------------------------------------- a served picture's grid
def _to_wgs84(crs: str) -> Transformer:
    return Transformer.from_crs(CRS.from_user_input(crs), "EPSG:4326", always_xy=True)


def pixel_to_lonlat(grid: dict[str, Any], col: float, row: float) -> tuple[float, float]:
    """The same mapping the backend uses to place a picture (geoseek_ui.geometry.pixel_to_lonlat)."""
    a, b, c, d, e, f = grid["transform"]
    return _to_wgs84(grid["crs"]).transform(a * col + b * row + c, d * col + e * row + f)
