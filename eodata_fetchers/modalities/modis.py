"""MODIS true-color modality: GIBS rendered tiles."""
from __future__ import annotations

from ..core.registry import raster_modality
from ..sources import gibs

modis = raster_modality(
    "modis",
    default_gsd=250.0,
    sources=[gibs.modis_terra],
)
