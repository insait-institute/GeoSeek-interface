"""Geometry from data, never from pixels: footprints from tracks, image placement from grids, distances."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from pyproj import CRS, Transformer
from shapely.geometry import Point, box, shape
from shapely.geometry.base import BaseGeometry

Corners = list[list[float]]  # [[lon,lat] TL, TR, BR, BL]


@lru_cache(maxsize=256)
def _to_wgs84(crs: str) -> Transformer:
    return Transformer.from_crs(CRS.from_user_input(crs), "EPSG:4326", always_xy=True)


@lru_cache(maxsize=256)
def _from_wgs84(crs: str) -> Transformer:
    return Transformer.from_crs("EPSG:4326", CRS.from_user_input(crs), always_xy=True)


def footprint_geometry(period: dict[str, Any]) -> BaseGeometry:
    """A period's footprint as a shapely geometry in WGS84: `geometry` when it has one, else its `bbox`."""
    if period.get("geometry"):
        return shape(period["geometry"])
    b = period["bbox"]
    return box(b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])


def footprint_geojson(period: dict[str, Any]) -> dict[str, Any]:
    if period.get("geometry"):
        return period["geometry"]
    b = period["bbox"]
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [b["min_lon"], b["min_lat"]],
                [b["max_lon"], b["min_lat"]],
                [b["max_lon"], b["max_lat"]],
                [b["min_lon"], b["max_lat"]],
                [b["min_lon"], b["min_lat"]],
            ]
        ],
    }


def footprint_bounds(period: dict[str, Any]) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat)."""
    if period.get("geometry"):
        g = shape(period["geometry"])
        if g.geom_type == "Point":  # a point side with no radius: a 1 km box so the map has something to frame
            d = 0.005
            return (g.x - d, g.y - d, g.x + d, g.y + d)
        return g.bounds
    b = period["bbox"]
    return (b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])


def pixel_to_lonlat(grid: dict[str, Any], col: float, row: float) -> tuple[float, float]:
    a, b, c, d, e, f = grid["transform"]
    x = a * col + b * row + c
    y = d * col + e * row + f
    lon, lat = _to_wgs84(grid["crs"]).transform(x, y)
    return lon, lat


def grid_corners(grid: dict[str, Any]) -> Corners:
    """The image's four corners in WGS84, TL TR BR BL: what a map needs to place it."""
    w, h = grid["width"], grid["height"]
    return [list(pixel_to_lonlat(grid, c, r)) for c, r in ((0, 0), (w, 0), (w, h), (0, h))]


def grid_footprint(grid: dict[str, Any]) -> BaseGeometry:
    from shapely.geometry import Polygon

    return Polygon(grid_corners(grid))


def lonlat_to_pixel(grid: dict[str, Any], lon: float, lat: float) -> tuple[float, float]:
    x, y = _from_wgs84(grid["crs"]).transform(lon, lat)
    a, b, c, d, e, f = grid["transform"]
    det = a * e - b * d
    col = (e * (x - c) - b * (y - f)) / det
    row = (-d * (x - c) + a * (y - f)) / det
    return col, row


def crop_window(grid: dict[str, Any], lat: float, lon: float, radius_m: float) -> tuple[int, int, int, int] | None:
    """Pixel window (x0, y0, x1, y1) of the square request in the grid, clipped to the grid; None if disjoint."""
    return rect_window(grid, lat, lon, radius_m, radius_m)


def rect_window(
    grid: dict[str, Any], lat: float, lon: float, half_e_m: float, half_n_m: float
) -> tuple[int, int, int, int] | None:
    """Pixel window of a rectangle (half-width east-west, half-height north-south, in metres) centred on lat/lon,
    clipped to the grid; None if disjoint."""
    col, row = lonlat_to_pixel(grid, lon, lat)
    gx, gy = abs(grid["transform"][0]), abs(grid["transform"][4])
    x0 = math.floor(col - half_e_m / gx)
    x1 = math.ceil(col + half_e_m / gx)
    y0 = math.floor(row - half_n_m / gy)
    y1 = math.ceil(row + half_n_m / gy)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(grid["width"], x1), min(grid["height"], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def sub_grid(grid: dict[str, Any], window: tuple[int, int, int, int]) -> dict[str, Any]:
    x0, y0, x1, y1 = window
    a, b, c, d, e, f = grid["transform"]
    return {
        "crs": grid["crs"],
        "transform": [a, b, a * x0 + b * y0 + c, d, e, d * x0 + e * y0 + f],
        "width": x1 - x0,
        "height": y1 - y0,
    }


def scaled_grid(grid: dict[str, Any], img_w: int, img_h: int) -> dict[str, Any]:
    """The same extent on another pixel size (a sheet rendered smaller than its frame)."""
    if img_w == grid["width"] and img_h == grid["height"]:
        return dict(grid)
    sx, sy = grid["width"] / img_w, grid["height"] / img_h
    a, b, c, d, e, f = grid["transform"]
    return {"crs": grid["crs"], "transform": [a * sx, b * sy, c, d * sx, e * sy, f], "width": img_w, "height": img_h}


def square_polygon(lat: float, lon: float, radius_m: float) -> dict[str, Any]:
    """The requested square AOI as a GeoJSON polygon (equirectangular approximation)."""
    return rect_polygon(lat, lon, radius_m, radius_m)


def rect_polygon(lat: float, lon: float, half_e_m: float, half_n_m: float) -> dict[str, Any]:
    """A rectangle centred on lat/lon as a GeoJSON polygon (equirectangular approximation)."""
    dlat = half_n_m / 111_320.0
    dlon = half_e_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [lon - dlon, lat - dlat],
                [lon + dlon, lat - dlat],
                [lon + dlon, lat + dlat],
                [lon - dlon, lat + dlat],
                [lon - dlon, lat - dlat],
            ]
        ],
    }


def distance_km(lat: float, lon: float, geom: BaseGeometry) -> float:
    """Distance from a point to a WGS84 geometry in km; 0 when inside. Measured in an azimuthal
    equidistant projection centred on the point, so it is exact for the nearest edge."""
    if geom.contains(Point(lon, lat)):
        return 0.0
    aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    t = Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)
    from shapely.ops import transform as shp_transform

    g = shp_transform(t.transform, geom)
    return float(g.distance(Point(0, 0))) / 1000.0
