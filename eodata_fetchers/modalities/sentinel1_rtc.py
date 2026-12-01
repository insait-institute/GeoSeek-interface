"""Sentinel-1 modality: ``vv_mono`` and ``vv_vh`` variants.

``vv_mono`` is one co-pol band: VV where it exists, HH where it does not (polar
and sea-ice scenes are acquired in HH). Planetary Computer's analysis-ready RTC
comes first. Raw GRD, georeferenced from its GCPs, follows: it is the only
Sentinel-1 over open ocean, where no RTC is produced.
"""
from __future__ import annotations

from ..core.registry import raster_modality
from ..sources import pc

sentinel1_rtc = raster_modality(
    "sentinel1_rtc",
    default_gsd=10.0,
    variants={"vv_mono", "vv_vh"},
    default_variant="vv_mono",
    sources=[
        pc.sentinel1_rtc_vv_mono,
        pc.sentinel1_rtc_vv_vh,
        pc.sentinel1_rtc_hh_mono,
        pc.sentinel1_grd_vv_mono,
        pc.sentinel1_grd_hh_mono,
    ],
)
