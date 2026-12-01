"""The single reproject step (WARP phase).

If the incoming stack is already on the target CRS at the target GSD (the
grid-snap case), Warp is an identity — zero resampling. Otherwise it reprojects
every band to the target grid in one resampling operation.

**Invalid pixels ride along as NaN.** Scaling transforms (``Radiometry``,
``LinearToDb``) move the nodata *value* — and a clip can fold it back into the
valid range — so the nodata number is not trustworthy by the time we warp. The
validity *mask* is. Float bands therefore have their invalid pixels set to NaN
and are warped with ``src_nodata=nan``, which makes GDAL exclude them from the
resampling kernel rather than averaging them into their valid neighbours (for
SAR, where the fill sits at −100 dB, that averaging put a >30 dB error on the
pixel next to a scene edge). The warped mask is then just ``isfinite`` of the
result, so this costs one reproject per band instead of two.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject

from ..core.geometry import crs_of
from ..core.threads import cpu_threads
from ..core.types import TargetGrid
from .base import Phase, RasterStack, Transform, TransformContext

_RESAMPLING = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "lanczos": Resampling.lanczos,
    "average": Resampling.average,
}


def warp_threads() -> int:
    """Threads per reproject: ``EODATA_WARP_THREADS``, else this process's CPUs (at most 8)."""
    env = os.environ.get("EODATA_WARP_THREADS")
    return max(1, int(env)) if env else cpu_threads()


def _reproject(src, dst, src_t, src_crs, dst_t, dst_crs, resampling,
               src_nodata=None, dst_nodata=None):
    reproject(
        source=src, destination=dst,
        src_transform=src_t, src_crs=src_crs,
        dst_transform=dst_t, dst_crs=dst_crs,
        resampling=resampling,
        src_nodata=src_nodata, dst_nodata=dst_nodata,
        num_threads=warp_threads(), warp_mem_limit=512,
    )
    return dst


def _same_nodata(a, b) -> bool:
    return a == b or (a is not None and b is not None and np.isnan(a) and np.isnan(b))


def _groups(stack: RasterStack) -> List[List[str]]:
    """Band names that can be warped in one call: same dtype, nodata and mask."""
    groups: List[List[str]] = []
    for name, arr in stack.bands.items():
        mask = stack.masks.get(name)
        for g in groups:
            ref = g[0]
            ref_mask = stack.masks.get(ref)
            if (stack.bands[ref].dtype == arr.dtype
                    and _same_nodata(stack.nodata.get(ref), stack.nodata.get(name))
                    and (mask is ref_mask or (mask is not None and ref_mask is not None
                                              and np.array_equal(mask, ref_mask)))):
                g.append(name)
                break
        else:
            groups.append([name])
    return groups


def _same_crs(a: str, b: str) -> bool:
    try:
        return crs_of(a) == crs_of(b)
    except Exception:
        return False


class Warp(Transform):
    phase = Phase.WARP

    def __init__(self, mask_resampling: str = "nearest"):
        self.mask_resampling = mask_resampling

    def _is_identity(self, stack: RasterStack, tg: TargetGrid) -> bool:
        if not _same_crs(stack.crs, tg.crs):
            return False
        sh, sw = stack.shape
        if (sw, sh) != (tg.width, tg.height):
            return False
        # same gsd within tolerance (origin may differ by the sub-pixel snap)
        return abs(abs(stack.transform[0]) - tg.gsd_x) / tg.gsd_x < 1e-3

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        tg = ctx.target_grid
        if self._is_identity(stack, tg):
            # zero-resample path; pixels already on the (snapped) target grid
            return stack

        resampling = _RESAMPLING.get(ctx.resampling, Resampling.bilinear)
        src_crs = crs_of(stack.crs)
        dst_crs = crs_of(tg.crs)
        src_t = Affine(*stack.transform)
        dst_t = Affine(*tg.transform)
        shape = (tg.height, tg.width)

        out_bands: Dict[str, np.ndarray] = {}
        out_masks: Dict[str, np.ndarray] = {}
        out_nodata: Dict[str, float] = {}
        for names in _groups(stack):
            arr = np.stack([stack.bands[n] for n in names])
            mask = stack.masks.get(names[0])
            declared = stack.nodata.get(names[0])

            if mask is not None and np.issubdtype(arr.dtype, np.floating):
                # Preferred path. Punch the invalid pixels out as NaN and warp
                # with NaN as nodata: GDAL then drops them from the resampling
                # kernel instead of averaging them into their valid neighbours.
                # The warped validity mask falls out of the result for free, so
                # this also costs one reproject per band rather than two.
                arr[:, ~mask] = np.nan               # arr is np.stack's copy
                dst = np.full((len(names),) + shape, np.nan, dtype=arr.dtype)
                _reproject(arr, dst, src_t, src_crs, dst_t, dst_crs, resampling,
                           np.nan, np.nan)
                for k, n in enumerate(names):
                    out_bands[n] = dst[k]
                    out_masks[n] = np.isfinite(dst[k])
                    out_nodata[n] = float("nan")
                continue

            # Fallback: integer bands (can't hold NaN) and bands with no mask.
            fill = declared if declared is not None else 0
            dst = np.full((len(names),) + shape, fill, dtype=arr.dtype)
            _reproject(src=arr, dst=dst, src_t=src_t, src_crs=src_crs,
                       dst_t=dst_t, dst_crs=dst_crs, resampling=resampling,
                       src_nodata=declared, dst_nodata=declared)
            dstm = None
            if mask is not None:
                # Integer bands with a mask: the validity channel still needs its
                # own (nearest) warp, since it couldn't ride along as NaN. The
                # group shares one mask, so once for all of its bands.
                dstm = np.zeros(shape, dtype=np.uint8)
                _reproject(mask.astype(np.uint8), dstm, src_t, src_crs, dst_t,
                           dst_crs, _RESAMPLING[self.mask_resampling], None, None)
                dstm = dstm.astype(bool)
            for k, n in enumerate(names):
                out_bands[n] = dst[k]
                if declared is not None:
                    out_nodata[n] = declared
                if dstm is not None:
                    out_masks[n] = dstm

        ctx.provenance.note_resample(f"warp -> {tg.crs} @ {tg.gsd_x:.2f} ({ctx.resampling})")
        return RasterStack(
            bands=out_bands, crs=tg.crs, transform=tg.transform,
            masks=out_masks, nodata=out_nodata,
        )
