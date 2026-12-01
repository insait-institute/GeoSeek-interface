"""Radiometric scaling (PRE_WARP): DN -> physical reflectance / backscatter.

Kept minimal and explicit so the *same* correction is applied uniformly across a
corpus (the consistency principle). The S2 helper folds in the post-2022
baseline offset (``BOA_ADD_OFFSET`` = -1000), a common silent ML bug.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .base import Phase, RasterStack, Transform, TransformContext


def _scale_offset(stack: RasterStack, bands, scale: float, offset: float,
                  clip: Optional[tuple], keep_mask: bool = True) -> RasterStack:
    """``(DN + offset) * scale``, optionally clipped, over ``bands`` -> new stack."""
    out: Dict[str, np.ndarray] = dict(stack.bands)
    for n in bands:
        if n not in stack.bands:
            continue
        val = (stack.bands[n].astype(np.float32) + offset) * scale
        if clip is not None:
            val = np.clip(val, clip[0], clip[1])
        out[n] = val
    return RasterStack(
        bands=out, crs=stack.crs, transform=stack.transform,
        masks=stack.masks if keep_mask else {}, nodata={},
    )


class Radiometry(Transform):
    phase = Phase.PRE_WARP

    def __init__(
        self,
        scale: float = 1.0,
        offset: float = 0.0,
        bands: Optional[Sequence[str]] = None,
        clip: Optional[tuple] = None,
        keep_mask: bool = True,
    ):
        self.scale = scale
        self.offset = offset
        self.bands = bands
        self.clip = clip
        self.keep_mask = keep_mask

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        names = self.bands or stack.band_names()
        return _scale_offset(stack, names, self.scale, self.offset, self.clip,
                             self.keep_mask)


class Sentinel2Radiometry(Transform):
    """S2 L2A DN -> surface reflectance, with the **per-scene** BOA offset.

    The BOA_ADD_OFFSET (=-1000) only exists for processing baseline >= 04.00
    (acquisitions after ~Jan 2022); older scenes have no offset. Providers don't
    all serve this the same way, so we decide per scene from metadata placed on
    ``ctx.options["scene_props"]`` by the pipeline:

    * ``s2:processing_baseline`` >= 04.00 -> -1000, otherwise 0;
    * if neither is present -> assume modern (-1000) and record a warning.

    (PC serves raw ESA products and exposes ``s2:processing_baseline`` but no
    offset field.)
    """

    phase = Phase.PRE_WARP

    def __init__(self, bands: Sequence[str] = ("R", "G", "B"),
                 scale: float = 1.0 / 10000.0, clip: Optional[tuple] = (0.0, 1.0)):
        self.bands = tuple(bands)
        self.scale = scale
        self.clip = clip

    @staticmethod
    def _offset(props: dict, provenance) -> float:
        # ``s2:processing_baseline`` (PC), else ``processing:version``.
        baseline = props.get("s2:processing_baseline") or props.get("processing:version")
        if baseline is None:
            provenance.warnings.append(
                "S2: no processing_baseline in metadata; assuming BOA offset -1000"
            )
            return -1000.0
        try:
            return -1000.0 if float(baseline) >= 4.0 else 0.0
        except (TypeError, ValueError):
            provenance.warnings.append(f"S2: unparseable processing_baseline {baseline!r}")
            return -1000.0

    def apply(self, stack: RasterStack, ctx: TransformContext) -> RasterStack:
        props = (ctx.options or {}).get("scene_props", {})
        offset = self._offset(props, ctx.provenance)
        return _scale_offset(stack, self.bands, self.scale, offset, self.clip)


def sentinel2_l2a_radiometry(bands=("R", "G", "B")):
    """S2 L2A DN -> surface reflectance with the per-scene BOA baseline offset."""
    return Sentinel2Radiometry(bands=bands)


def landsat_c2l2_radiometry(bands=("R", "G", "B")) -> Radiometry:
    """Landsat Collection-2 Level-2 surface reflectance: ``DN * 2.75e-5 - 0.2``.

    The USGS C2 L2 scaling, uniform across OLI/ETM+/TM. One home for the
    constants.
    """
    return Radiometry(scale=2.75e-5, offset=-0.2 / 2.75e-5, bands=bands,
                      clip=(0.0, 1.0))
