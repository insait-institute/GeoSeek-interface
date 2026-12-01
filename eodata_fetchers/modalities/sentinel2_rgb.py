"""Sentinel-2 L2A RGB modality."""
from __future__ import annotations

from ..core.registry import raster_modality
from ..sources import pc

sentinel2_rgb = raster_modality(
    "sentinel2_rgb",
    default_gsd=10.0,
    variants={"l2a"},
    default_variant="l2a",
    sources=[pc.sentinel2_l2a],
)
