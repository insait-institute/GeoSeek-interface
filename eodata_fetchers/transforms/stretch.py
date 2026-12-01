"""Contrast stretch (POST_WARP): map physical values to 0..255 per band.

Percentile stats are computed over the *valid and finite* pixels of the final
(warped) extent, not the padded read, so the stretch reflects what the user
sees. Both filters matter: Warp leaves invalid pixels as NaN, and a single NaN
turns ``np.percentile`` into NaN, which would blank the entire band.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.errors import Misconfigured
from .base import Phase, RasterStack, Transform, TransformContext


class Stretch(Transform):
    phase = Phase.POST_WARP

    def __init__(
        self,
        mode: str = "fixed",                       # "fixed" | "percentile"
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        pmin: float = 2.0,
        pmax: float = 98.0,
        gamma: float = 1.0,
        bands: Optional[Sequence[str]] = None,
        per_band: bool = False,
    ):
        if mode == "fixed" and (vmin is None or vmax is None):
            raise Misconfigured(
                "Stretch(mode='fixed') needs both vmin and vmax; "
                "use mode='percentile' to derive them from the data"
            )
        self.mode = mode
        self.vmin = vmin
        self.vmax = vmax
        self.pmin = pmin
        self.pmax = pmax
        self.gamma = gamma
        self.bands = bands
        self.per_band = per_band

    @staticmethod
    def _sample(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
        """Pixels eligible for percentile stats: valid *and* finite.

        Warp leaves invalid pixels as NaN, so both filters are needed — one NaN
        is enough to turn ``np.percentile`` into NaN and poison the whole band.
        """
        vals = arr[mask] if mask is not None else arr.ravel()
        return vals[np.isfinite(vals)]

    def _percentiles(self, vals: np.ndarray) -> Tuple[float, float]:
        if vals.size == 0:
            return 0.0, 1.0
        lo = float(np.percentile(vals, self.pmin))
        hi = float(np.percentile(vals, self.pmax))
        return lo, max(hi, lo + 1e-6)

    def _range(self, arr: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[float, float]:
        if self.mode == "fixed":
            return float(self.vmin), float(self.vmax)
        return self._percentiles(self._sample(arr, mask))

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        names = self.bands or stack.band_names()
        out: Dict[str, np.ndarray] = dict(stack.bands)

        shared = None
        if not self.per_band and self.mode == "percentile":
            samples = [self._sample(stack.bands[n], stack.masks.get(n)) for n in names]
            shared = self._percentiles(
                np.concatenate(samples) if samples else np.empty(0)
            )

        for n in names:
            arr = stack.bands[n].astype(np.float32)
            lo, hi = shared if shared is not None else self._range(
                arr, stack.masks.get(n)
            )
            with np.errstate(invalid="ignore"):
                norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
                if self.gamma != 1.0:
                    norm = np.power(norm, self.gamma)
            # Invalid pixels render black rather than as uint8 garbage; the
            # mask remains the machine-readable record of where they are.
            out[n] = (np.where(np.isfinite(norm), norm, 0.0) * 255.0).astype(np.float32)
        return RasterStack(
            bands=out, crs=stack.crs, transform=stack.transform,
            masks=stack.masks, nodata={},
        )
