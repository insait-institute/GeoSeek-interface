"""The map a human solver sees, rendered for a model: the pictures of one day drawn together, each warped onto its
true footprint, on the UI's blank canvas, in the UI's projection (Web Mercator). Like the UI's MapLibre image layers,
a picture is placed by its four corners with a projective warp; later pictures lie on top of earlier ones.
"""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

BACKGROUND = (0xE4, 0xE4, 0xE7)  # the UI map's background colour (MapView.tsx)
BLUE = (0x4A, 0x90, 0xFF)  # the start point
R = 6378137.0


def merc(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, 85.0511), -85.0511)
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def unmerc(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)


class View:
    """A canvas over an area: centre (lat, lon), ground width and height in km, at most max_px on its longest side."""

    def __init__(self, lat: float, lon: float, width_km: float, height_km: float, max_px: int = 1000):
        self.cx, self.cy = merc(lon, lat)
        k = 1.0 / max(math.cos(math.radians(lat)), 1e-6)  # Mercator metres per ground metre at the centre
        self.w_m, self.h_m = width_km * 1000.0 * k, height_km * 1000.0 * k
        s = max_px / max(self.w_m, self.h_m)
        self.px_w, self.px_h = max(1, round(self.w_m * s)), max(1, round(self.h_m * s))
        self.sx, self.sy = self.px_w / self.w_m, self.px_h / self.h_m

    def to_px(self, lon: float, lat: float) -> tuple[float, float]:
        x, y = merc(lon, lat)
        return (x - self.cx) * self.sx + self.px_w / 2, (self.cy - y) * self.sy + self.px_h / 2

    def to_lonlat(self, col: float, row: float) -> tuple[float, float]:
        return unmerc((col - self.px_w / 2) / self.sx + self.cx, self.cy - (row - self.px_h / 2) / self.sy)


def _homography(dst: list[tuple[float, float]], src: list[tuple[float, float]]) -> list[float]:
    """PIL PERSPECTIVE coefficients mapping canvas pixels (dst) to picture pixels (src)."""
    a = []
    for (x, y), (u, v) in zip(dst, src, strict=True):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = [c for uv in src for c in uv]
    return list(np.linalg.solve(np.array(a, dtype=float), np.array(b, dtype=float)))


def render(view: View, pictures: list[tuple[bytes, list[list[float]]]], start: tuple[float, float]) -> bytes:
    """pictures: (PNG bytes, corners [[lon, lat] TL, TR, BR, BL]) bottom to top. Returns the canvas as PNG."""
    canvas = Image.new("RGBA", (view.px_w, view.px_h), BACKGROUND + (255,))
    for png, corners in pictures:
        with Image.open(io.BytesIO(png)) as im:
            src = im.convert("RGBA")
        w, h = src.size
        dst = [view.to_px(lon, lat) for lon, lat in corners]
        try:
            coeffs = _homography(dst, [(0, 0), (w, 0), (w, h), (0, h)])
        except np.linalg.LinAlgError:
            continue  # a degenerate footprint (far outside the view): nothing to draw
        warped = src.transform(canvas.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)
        canvas.alpha_composite(warped)
    x, y = view.to_px(start[1], start[0])
    ImageDraw.Draw(canvas).ellipse([x - 6, y - 6, x + 6, y + 6], fill=BLUE + (255,), outline=(0, 0, 0, 255), width=2)
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def overlaps(view: View, corners: list[list[float]]) -> bool:
    pts = [view.to_px(lon, lat) for lon, lat in corners]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return max(xs) > 0 and min(xs) < view.px_w and max(ys) > 0 and min(ys) < view.px_h


def view_args(view: View) -> dict[str, Any]:
    (w, n), (e, s) = view.to_lonlat(0, 0), view.to_lonlat(view.px_w, view.px_h)
    return {"bounds": [[w, s], [e, n]]}
