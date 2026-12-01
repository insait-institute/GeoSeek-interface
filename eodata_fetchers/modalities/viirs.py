"""VIIRS true-color modality: GIBS rendered tiles."""
from __future__ import annotations

from ..core.registry import raster_modality
from ..sources import gibs

viirs = raster_modality(
    "viirs",
    default_gsd=250.0,
    sources=[gibs.viirs_noaa20],
)
