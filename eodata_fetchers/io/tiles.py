"""WMTS/XYZ tile reader.

Picks a WebMercator zoom from the target GSD, fetches the covering tiles (via
the tile cache + the :class:`NetClient` politeness layer), mosaics them into a
WebMercator :class:`RasterStack`, and lets the Warp transform reproject to the
target grid.
"""
from __future__ import annotations

import hashlib
import io as _io
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from loguru import logger
from PIL import Image

from ..cache.simple_caches import TileCache
from ..core.errors import NoCoverage, RequestTooLarge, TransientNetwork
from ..core.geometry import (
    grid_center_lat,
    ground_gsd,
    select_webmercator_zoom,
    transformer,
    webmercator_resolution,
)
from ..core.types import AssetRef, TargetGrid
from ..io.net import NetClient, bind_context
from ..transforms.base import RasterStack
from .base import Reader

_WEBMERC_MAX = 20037508.342789244   # half-extent of EPSG:3857 (m)
_EDGE_LINE_TOL = 40                 # see TileReader._repair_blank_edges
_FILL_MIN_PX = 15                   # see TileReader._blank_fill
_FILL_RING_PX = 3
_FILL_RING_TOL = 60

# A tile TTL in seconds, ``None`` (never expires), or a function of the tile's
# time key (a GIBS date) returning one.
TileTTL = Union[Optional[float], Callable[[str], Optional[float]]]


def _box(mask: np.ndarray, k: int, *, all_: bool) -> np.ndarray:
    """k x k box test per pixel via an integral image: window all True / any True.

    Edge-padded, so a region running off the tile counts as continuing.
    """
    h = k // 2
    m = np.pad(mask.astype(np.int32), h, mode="edge")
    s = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    win = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return win == k * k if all_ else win > 0


class TileReader(Reader):
    def __init__(self, net: NetClient, tile_cache: TileCache, *, host_key: str,
                 tile_ttl: TileTTL = 30 * 24 * 3600, max_tiles: int = 256,
                 tile_workers: int = 8,
                 blank_rgb: Optional[Tuple[int, int, int]] = None,
                 blank_tol: int = 4,
                 placeholder_md5: Sequence[str] = ()):
        self.net = net
        self.tile_cache = tile_cache
        self.host_key = host_key
        self.tile_ttl = tile_ttl
        # Tiles of one mosaic are fetched concurrently: a tile round-trip is
        # latency, not bandwidth (~0.5-1 s each), so a 256-tile frame fetched
        # one tile at a time costs minutes. The host's politeness policy (rpm
        # bucket + concurrency semaphore in NetClient) still bounds the load,
        # whatever this number is; it only caps threads per mosaic.
        self.tile_workers = max(1, int(tile_workers))
        # Hard ceiling on tiles per request. Tile count grows with the *square*
        # of the AOI side, so a plausible-looking radius_m can silently become
        # thousands of requests -- the bulk use every tile provider forbids.
        self.max_tiles = max_tiles
        # Some servers answer "no data here" with a 200 and a solid fill instead
        # of a 404 (pure white, say). A tile
        # that is entirely this colour (within ``blank_tol``, for JPEG ringing)
        # is treated like a missing one -- masked, so the pipeline's composite
        # can fill it from the next scene.
        self.blank_rgb = (None if blank_rgb is None
                          else np.asarray(blank_rgb, dtype=np.int16).reshape(3, 1, 1))
        self.blank_tol = int(blank_tol)
        # Byte-identical "no imagery here" tiles served with a 200 (a
        # "map data not yet available" placeholder), treated as missing.
        self.placeholder_md5 = frozenset(placeholder_md5)

    def read(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid,
             provenance, *, exact_grid: bool = False) -> RasterStack:
        tile_size = int(asset.props.get("tile_size", 256))
        max_zoom = int(asset.props.get("max_zoom", 22))
        layer = asset.props.get("layer", asset.source_id)
        time = asset.props.get("time", "")

        # AOI center latitude (for lat-correct zoom) and bbox in EPSG:3857.
        b3857 = self._bbox_3857(target_grid)
        clat = grid_center_lat(target_grid)
        # Ground GSD so a WebMercator target grid doesn't over-zoom (its stored
        # metres are inflated by 1/cos(lat)).
        zoom = min(max_zoom, select_webmercator_zoom(clat, ground_gsd(target_grid), tile_size))

        # True ground resolution of the chosen zoom. Matters because max_zoom
        # often caps below the request (GIBS true-color stops at ~250 m), and
        # without this the result would claim the requested gsd it upsampled to.
        provenance.source_gsd = webmercator_resolution(clat, zoom, tile_size)
        if asset.native_gsd and asset.native_gsd > provenance.source_gsd:
            # A tile pyramid can be finer than the imagery it was
            # rendered from; claim the imagery, not the grid.
            provenance.source_gsd = float(asset.native_gsd)

        n = 2 ** zoom
        ts_m = 2 * _WEBMERC_MAX / n            # tile side in metres
        x0 = int(math.floor((b3857[0] + _WEBMERC_MAX) / ts_m))
        x1 = int(math.floor((b3857[2] + _WEBMERC_MAX) / ts_m))
        y0 = int(math.floor((_WEBMERC_MAX - b3857[3]) / ts_m))
        y1 = int(math.floor((_WEBMERC_MAX - b3857[1]) / ts_m))
        x0, x1 = max(0, x0), min(n - 1, x1)
        y0, y1 = max(0, y0), min(n - 1, y1)
        if x1 < x0 or y1 < y0:
            raise NoCoverage(f"{layer}: AOI outside tile grid at z{zoom}")

        nx, ny = (x1 - x0 + 1), (y1 - y0 + 1)
        if nx * ny > self.max_tiles:
            # Before allocating the mosaic or issuing a single request.
            raise RequestTooLarge(
                f"{layer}: AOI needs {nx}x{ny} = {nx * ny} tiles at z{zoom}, "
                f"over the {self.max_tiles}-tile limit for host '{self.host_key}'; "
                f"reduce radius_m or request a coarser gsd / smaller size"
            )
        mosaic = np.zeros((3, ny * tile_size, nx * tile_size), dtype=np.uint8)
        # Validity mask: False over tiles the layer didn't serve, so a missing
        # tile is distinguishable from genuine black data (and Warp can drop it
        # from the resampling kernel instead of bleeding it into neighbours).
        valid = np.zeros((ny * tile_size, nx * tile_size), dtype=bool)
        stats = {"hits": 0, "misses": 0, "bytes_fetched": 0}
        template = asset.assets["tile"]
        missing = 0
        coords = [(tx, ty) for ty in range(y0, y1 + 1) for tx in range(x0, x1 + 1)]

        def one(xy):
            tx, ty = xy
            st = {"hits": 0, "misses": 0, "bytes_fetched": 0}
            try:
                return self._tile(template, layer, zoom, tx, ty, time, tile_size, st), st
            except NoCoverage:
                # One tile the layer doesn't serve shouldn't sink the whole
                # mosaic; leave it black and account for it.
                return None, st

        workers = min(self.tile_workers, len(coords))
        if workers <= 1:
            results = [one(xy) for xy in coords]
        else:
            with ThreadPoolExecutor(workers) as ex:
                run = bind_context(one)          # keep prefetch's background priority
                futs = [ex.submit(run, xy) for xy in coords]
                try:
                    results = [f.result() for f in futs]
                except BaseException:
                    # A tile that fails for real (rate limit, network) fails the
                    # mosaic; don't let the pool keep hammering the host for it.
                    for f in futs:
                        f.cancel()
                    raise
        partial = 0
        for (tx, ty), (tile, st) in zip(coords, results):
            for k in stats:
                stats[k] += st[k]
            if tile is None:
                missing += 1
                continue
            arr, tile_valid = tile
            r = (ty - y0) * tile_size
            c = (tx - x0) * tile_size
            mosaic[:, r:r + tile_size, c:c + tile_size] = arr
            if tile_valid is None:
                valid[r:r + tile_size, c:c + tile_size] = True
            else:
                partial += 1
                valid[r:r + tile_size, c:c + tile_size] = tile_valid

        if missing == nx * ny:
            raise NoCoverage(
                f"{layer}: no tiles served at z{zoom} for time '{time}' "
                f"({nx}x{ny} tiles, all missing or blank)"
            )
        if missing:
            stats["missing_tiles"] = missing
            provenance.warnings.append(
                f"{layer}: {missing}/{nx * ny} tiles unavailable at z{zoom} "
                f"for time '{time}'; masked"
            )
        if partial:
            stats["partial_tiles"] = partial

        provenance.cache.update(stats)
        logger.debug(f"[{layer}] z{zoom} tiles x[{x0}:{x1}] y[{y0}:{y1}] "
                     f"hits={stats['hits']} misses={stats['misses']}")

        # mosaic geotransform in EPSG:3857
        px = ts_m / tile_size
        origin_x = -_WEBMERC_MAX + x0 * ts_m
        origin_y = _WEBMERC_MAX - y0 * ts_m
        transform = (px, 0.0, origin_x, 0.0, -px, origin_y)
        if missing or partial:
            # Float bands so Warp's NaN path drops the gaps (no bleed); colorize
            # turns any remaining NaN back to black.
            fmos = mosaic.astype(np.float32)
            fmos[:, ~valid] = np.nan
            return RasterStack(
                bands={"R": fmos[0], "G": fmos[1], "B": fmos[2]},
                crs="EPSG:3857", transform=transform,
                masks={"R": valid, "G": valid, "B": valid},
            )
        return RasterStack(
            bands={"R": mosaic[0], "G": mosaic[1], "B": mosaic[2]},
            crs="EPSG:3857", transform=transform,
        )

    # -- helpers ----------------------------------------------------------- #
    def _tile(self, template, layer, z, x, y, time, tile_size, stats):
        """``(pixels (3, H, W), validity (H, W) or None = all valid)``."""
        cached = self.tile_cache.get(layer, z, x, y, time)
        arr = None
        if cached is not None:
            try:
                arr = self._decode(cached, tile_size)
            except TransientNetwork:
                # A cached body that is not an image would fail every
                # read of it. Treat it as a miss; the put below replaces it.
                logger.warning(f"{layer}: cached tile z{z}/{x}/{y} {time} does not decode, fetching it again")
                cached = None
        if cached is not None:
            stats["hits"] += 1
            data = cached
        else:
            stats["misses"] += 1
            url = template.format(z=z, x=x, y=y)
            data = self.net.get_bytes(
                url, host_key=self.host_key, flight_key=f"{layer}|{z}|{x}|{y}|{time}"
            )
            stats["bytes_fetched"] += len(data)
            arr = self._decode(data, tile_size)      # before caching: a body that does not decode is never cached
            ttl = self.tile_ttl(time) if callable(self.tile_ttl) else self.tile_ttl
            self.tile_cache.put(layer, z, x, y, data, time=time, ttl=ttl)
        if self.placeholder_md5 and hashlib.md5(data).hexdigest() in self.placeholder_md5:
            raise NoCoverage(f"{layer}: placeholder tile z{z}/{x}/{y}")
        if self.blank_rgb is not None:
            dist = np.abs(arr.astype(np.int16) - self.blank_rgb).max(axis=0)
            if (dist <= self.blank_tol).all():
                raise NoCoverage(f"{layer}: blank tile z{z}/{x}/{y}")
            # A lone 1-px line is JPEG-smeared into its neighbour (measured
            # 223-252 on a white fill), so the edge test is looser than the tile's.
            arr = self._repair_blank_edges(arr, dist <= _EDGE_LINE_TOL)
            fill = self._blank_fill(dist, self.blank_tol)
            if fill is not None:
                return arr, ~fill
        return arr, None

    @staticmethod
    def _blank_fill(dist: np.ndarray, tol: int) -> Optional[np.ndarray]:
        """Pixels of a tile that are server fill rather than imagery, or None.

        Where a coverage boundary crosses a tile, the outside is fill colour.
        Taken as fill: uniform blank (``dist <= tol``) regions at least
        ``_FILL_MIN_PX`` wide that touch the tile border (the area outside a
        footprint always does), grown by a few px to take in the JPEG ringing
        at the boundary. Small or interior bright features (a white roof, a
        car) are left alone.
        """
        blank = dist <= tol
        if blank.mean() < 0.002:
            return None
        core = _box(blank, _FILL_MIN_PX, all_=True)
        if not (core[0].any() or core[-1].any() or core[:, 0].any() or core[:, -1].any()):
            return None
        region = _box(core, _FILL_MIN_PX + 2 * _FILL_RING_PX, all_=False)
        fill = region & (dist <= _FILL_RING_TOL)
        return fill if fill.any() else None

    @staticmethod
    def _repair_blank_edges(arr: np.ndarray, blank: np.ndarray) -> np.ndarray:
        """Fill a 1-px blank line along a tile edge from its inner neighbour.

        Reprojecting servers leave a one-pixel fill-colour
        line on some tile edges, which shows as a seam across the mosaic. Only a
        line whose neighbour is data is touched: at a coverage boundary the blank
        runs deeper than one pixel and is left for the mask/composite.
        """
        edges = [(np.s_[:, :, 0], np.s_[:, :, 1], blank[:, 0], blank[:, 1]),
                 (np.s_[:, :, -1], np.s_[:, :, -2], blank[:, -1], blank[:, -2]),
                 (np.s_[:, 0, :], np.s_[:, 1, :], blank[0, :], blank[1, :]),
                 (np.s_[:, -1, :], np.s_[:, -2, :], blank[-1, :], blank[-2, :])]
        out = None
        for edge, inner, b_edge, b_inner in edges:
            if b_edge.all() and not b_inner.all():
                out = arr.copy() if out is None else out
                out[edge] = out[inner]
        return arr if out is None else out

    @staticmethod
    def _decode(data: bytes, tile_size: int) -> np.ndarray:
        try:
            im = Image.open(_io.BytesIO(data)).convert("RGB")
        except Exception as e:
            raise TransientNetwork(f"tile decode failed: {e}") from e
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.BILINEAR)
        return np.asarray(im).transpose(2, 0, 1)   # (3, H, W)

    @staticmethod
    def _bbox_3857(grid: TargetGrid) -> Tuple[float, float, float, float]:
        minx, miny, maxx, maxy = grid.bounds()
        tr = transformer(grid.crs, "EPSG:3857")
        xs, ys = [], []
        for x, y in [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]:
            u, v = tr.transform(x, y)
            xs.append(u)
            ys.append(v)
        return (min(xs), min(ys), max(xs), max(ys))
