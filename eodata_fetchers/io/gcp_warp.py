"""Reader for rasters georeferenced by **ground control points** instead of a geotransform.

Sentinel-1 GRD is the case this exists for. Its measurement GeoTIFFs are in radar geometry: no
CRS, an identity transform, and a grid of GCPs (typically ~500, in EPSG:4326) tying pixel
row/col to ground position. :class:`~eodata_fetchers.io.cog.CogWindowReader` cannot serve them —
it computes windows from the dataset's own affine transform, which for these files is the
identity, so every window would be meaningless.

GDAL already knows how to do the hard part: ``WarpedVRT`` builds a virtual georeferenced dataset
from the GCPs, and the source's overviews survive into it, so a wide low-resolution read still
costs an overview read rather than a full-resolution one. This reader is therefore thin: warp,
window, read.

What it gives up versus the COG reader, deliberately, because this path is a fall-back:

* **No block cache.** The cache is keyed on the asset's native pixel grid, which a GCP raster
  does not have until it has been warped, and the warp target depends on the request. Reads here
  hit the network every time (~1.2 s for a 1000 px frame, measured against Sentinel-1 GRD).
* **No grid snapping.** The warp lands on exactly ``target_grid``, so ``exact_grid`` is always
  effectively true and the argument is ignored.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import rasterio
from loguru import logger
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from ..core.errors import NoCoverage
from ..core.types import AssetRef, TargetGrid
from ..transforms.base import RasterStack
from .base import Reader
from .cog import _DEFAULT_GDAL_ENV, _map_rio_error, gate_for, gdal_env_with_auth


class GcpWarpReader(Reader):
    """Warp a GCP-georeferenced asset onto the target grid and read it."""

    def __init__(self, gdal_env: Optional[dict] = None,
                 resampling: Resampling = Resampling.bilinear, net=None, auth=None):
        self.gdal_env = {**_DEFAULT_GDAL_ENV, **(gdal_env or {})}
        self.resampling = resampling
        self.net = net
        self.auth = auth            # token provider for a bearer header, optional

    def read(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid,
             provenance, *, exact_grid: bool = False) -> RasterStack:
        gsd_x, _, ox, _, gsd_y, oy = target_grid.transform
        west, north = ox, oy
        east = ox + gsd_x * target_grid.width
        south = oy + gsd_y * target_grid.height          # gsd_y is negative (north-up)

        out: Dict[str, np.ndarray] = {}
        masks: Dict[str, np.ndarray] = {}
        for band in bands:
            if band not in asset.assets:
                raise NoCoverage(f"band '{band}' not in asset {asset.id}")
            href = asset.href(band)                              # signed at download
            env = gdal_env_with_auth(self.gdal_env, self.auth)   # before the gate: see CogWindowReader._env
            with gate_for(self.net, asset.provider):
                arr = self._read_one(href, target_grid, (west, south, east, north), env)
            # 0 is the SAR nodata convention here and also the value outside the
            # swath, so it doubles as the validity mask.
            masks[band] = arr > 0
            out[band] = arr.astype(np.float32)

        if not any(m.any() for m in masks.values()):
            raise NoCoverage(f"{asset.id}: warped window is entirely nodata")

        provenance.cache["gcp_warp"] = True
        provenance.warnings.append(
            "georeferenced from GCPs (radar geometry); not terrain corrected")
        return RasterStack(
            bands=out, crs=target_grid.crs,
            transform=tuple(target_grid.transform)[:6], masks=masks,
            nodata={b: 0.0 for b in out},
        )

    def _read_one(self, href: str, grid: TargetGrid, bounds, env: dict) -> np.ndarray:
        west, south, east, north = bounds
        try:
            with rasterio.Env(**env):
                with rasterio.open(href) as ds:
                    gcps, gcp_crs = ds.get_gcps()
                    if not gcps:
                        raise NoCoverage(
                            f"{href[:80]}: no GCPs, and no geotransform either — "
                            "this reader only serves GCP-georeferenced rasters")
                    with WarpedVRT(ds, src_crs=gcp_crs, crs=grid.crs,
                                   resampling=self.resampling) as vrt:
                        win = from_bounds(west, south, east, north, vrt.transform)
                        # WarpedVRT refuses boundless reads, so a window that runs
                        # off the scene has to be clipped and padded by hand.
                        clipped = win.intersection(
                            rasterio.windows.Window(0, 0, vrt.width, vrt.height))
                        if clipped.width < 1 or clipped.height < 1:
                            raise NoCoverage(f"{href[:80]}: AOI outside the scene footprint")
                        full = win.width == clipped.width and win.height == clipped.height
                        if full:
                            return vrt.read(1, window=win,
                                            out_shape=(grid.height, grid.width),
                                            resampling=self.resampling)
                        # Partial overlap: read what exists, place it in the right
                        # part of an otherwise-nodata frame.
                        scale_x = grid.width / win.width
                        scale_y = grid.height / win.height
                        sub_w = max(1, int(round(clipped.width * scale_x)))
                        sub_h = max(1, int(round(clipped.height * scale_y)))
                        sub = vrt.read(1, window=clipped, out_shape=(sub_h, sub_w),
                                       resampling=self.resampling)
                        arr = np.zeros((grid.height, grid.width), dtype=sub.dtype)
                        c0 = min(max(int(round((clipped.col_off - win.col_off) * scale_x)), 0),
                                 max(grid.width - sub_w, 0))
                        r0 = min(max(int(round((clipped.row_off - win.row_off) * scale_y)), 0),
                                 max(grid.height - sub_h, 0))
                        arr[r0:r0 + sub_h, c0:c0 + sub_w] = sub
                        logger.debug(f"[gcp_warp] partial overlap {sub_w}x{sub_h} of "
                                     f"{grid.width}x{grid.height} for {href[:60]}")
                        return arr
        except rasterio.errors.RasterioIOError as e:
            raise _map_rio_error(e, href) from e
