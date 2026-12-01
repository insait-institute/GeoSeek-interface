"""Colorize (POST_WARP): assemble named bands into an R/G/B uint8 stack.

The final stack carries bands ``R``, ``G``, ``B`` which the pipeline turns into a
PIL image. Inputs are expected already stretched to 0..255.
"""
from __future__ import annotations

import numpy as np

from .base import Phase, RasterStack, Transform, TransformContext


def _u8(arr: np.ndarray) -> np.ndarray:
    """0..255 uint8. NaN (an invalid pixel that reached here) renders black --
    casting NaN to an integer dtype is undefined, so never let it through."""
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0),
                   0, 255).astype(np.uint8)


class RGBColorize(Transform):
    phase = Phase.POST_WARP

    def __init__(self, r: str = "R", g: str = "G", b: str = "B"):
        self.r, self.g, self.b = r, g, b

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        def u8(name):
            return _u8(stack.bands[name])

        return RasterStack(
            bands={"R": u8(self.r), "G": u8(self.g), "B": u8(self.b)},
            crs=stack.crs, transform=stack.transform,
        )


class GrayColorize(Transform):
    """Single band -> gray R=G=B (e.g. SAR VV monochrome)."""

    phase = Phase.POST_WARP

    def __init__(self, band: str = "gray"):
        self.band = band

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        g = _u8(stack.bands[self.band])
        return RasterStack(
            bands={"R": g, "G": g, "B": g}, crs=stack.crs, transform=stack.transform
        )
