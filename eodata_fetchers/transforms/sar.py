"""SAR-specific transforms: linear power -> dB, and a band-math helper.

Sentinel-1 RTC assets are linear gamma-naught power (float32). ML/visual use
wants decibels; the standard VV/VH false color adds a VV-VH (dB ratio) band.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .base import Phase, RasterStack, Transform, TransformContext

_DB_FLOOR = 1e-10   # clamp before log10 so nodata/zeros don't blow up


class LinearToDb(Transform):
    phase = Phase.PRE_WARP

    def __init__(self, bands: Optional[Sequence[str]] = None):
        self.bands = bands

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        names = self.bands or stack.band_names()
        out: Dict[str, np.ndarray] = dict(stack.bands)
        for n in names:
            if n not in stack.bands:
                continue
            p = stack.bands[n].astype(np.float32)
            out[n] = 10.0 * np.log10(np.maximum(p, _DB_FLOOR))
        return RasterStack(
            bands=out, crs=stack.crs, transform=stack.transform,
            masks=stack.masks, nodata={},
        )


class AmplitudeToDb(Transform):
    """Detected amplitude -> dB, i.e. ``20*log10(DN)``.

    Sentinel-1 GRD measurement bands are uint16 *amplitude* digital numbers with no calibration
    LUT applied, unlike RTC's linear gamma-naught power which :class:`LinearToDb` handles. The
    factor is therefore 20, not 10. The result is not calibrated backscatter -- absolute level
    varies between scenes -- so it is meant to be paired with a percentile stretch rather than
    the fixed dB range the RTC chains use.
    """

    phase = Phase.PRE_WARP

    def __init__(self, bands: Optional[Sequence[str]] = None):
        self.bands = bands

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        names = self.bands or stack.band_names()
        out: Dict[str, np.ndarray] = dict(stack.bands)
        for n in names:
            if n not in stack.bands:
                continue
            dn = stack.bands[n].astype(np.float32)
            out[n] = 20.0 * np.log10(np.maximum(dn, 1.0))
        return RasterStack(
            bands=out, crs=stack.crs, transform=stack.transform,
            masks=stack.masks, nodata={},
        )


class BandMath(Transform):
    """Add a derived band as a linear combination of existing bands.

    ``new = sum(coeffs[b] * bands[b])``. Used for the VV-VH dB ratio.
    """

    phase = Phase.POST_WARP

    def __init__(self, out_band: str, coeffs: Dict[str, float]):
        self.out_band = out_band
        self.coeffs = coeffs

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        acc = None
        for b, c in self.coeffs.items():
            term = c * stack.bands[b].astype(np.float32)
            acc = term if acc is None else acc + term
        out = dict(stack.bands)
        out[self.out_band] = acc
        return RasterStack(
            bands=out, crs=stack.crs, transform=stack.transform,
            masks=stack.masks, nodata={},
        )
