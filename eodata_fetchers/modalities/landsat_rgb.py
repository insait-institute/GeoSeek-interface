"""Landsat Collection-2 Level-2 RGB modality."""
from __future__ import annotations

from ..core.registry import raster_modality
from ..sources import pc

landsat_rgb = raster_modality(
    "landsat_rgb",
    default_gsd=30.0,
    sources=[pc.landsat_c2l2],
)
