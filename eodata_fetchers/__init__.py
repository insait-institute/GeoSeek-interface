"""eodata_fetchers — satellite imagery of any place and day, for GeoSeek.

Each modality is a callable ``(lat, lon, radius_m, *, time, size|gsd, crs, ...)``
returning a PIL RGB image (pass ``result=True`` for the full :class:`FetchResult`
with provenance).
"""
from __future__ import annotations

from typing import Optional

from .core.context import FetcherContext, default_context, set_default_context
from .core.prefetch import PrefetchConfig, PrefetchHandle
from .core.registry import MODALITIES_REGISTRY, ModalityEntry, list_modalities
from .core.types import AssetRef, FetchResult, ImageRequest, TimeSpec
from .core.inventory import inventory
from .core.cloud import cloud_over_bbox
from .core.remote import RemoteContext
from .core.compose import overlay

# Importing each modality module registers it and defines its public callable.
from .modalities.landsat_rgb import landsat_rgb
from .modalities.modis import modis
from .modalities.sentinel1_rtc import sentinel1_rtc
from .modalities.sentinel2_rgb import sentinel2_rgb
from .modalities.viirs import viirs

__all__ = [
    "FetcherContext", "RemoteContext", "default_context", "set_default_context",
    "list_modalities", "MODALITIES_REGISTRY", "ModalityEntry",
    "ImageRequest", "FetchResult", "TimeSpec",
    "PrefetchConfig", "PrefetchHandle", "prefetch", "prefetch_event",
    "AssetRef", "inventory", "cloud_over_bbox", "overlay",
    # raster modalities
    "sentinel2_rgb", "landsat_rgb", "sentinel1_rtc", "modis", "viirs",
]


def prefetch(modality, requests, *, variant=None, background=True, radius_factor=None, strict=False,
             ctx: Optional[FetcherContext] = None) -> PrefetchHandle:
    """Warm the cache for an explicit batch of ImageRequests. ``radius_factor`` widens each read (1.0: exactly the
    request's grid); ``strict`` raises a request that could not be warmed instead of skipping it."""
    ctx = ctx or default_context()
    return ctx.prefetch(modality, requests, variant, background=background,
                        radius_factor=radius_factor, strict=strict)


def prefetch_event(lat, lon, radius_m, *, modalities, time_window=None,
                   max_scenes_per_modality=3, radius_factor=None, gsd=None,
                   background=True, ctx: Optional[FetcherContext] = None) -> PrefetchHandle:
    """Warm an area x time-window x modalities neighborhood around an event."""
    ctx = ctx or default_context()
    return ctx.prefetch_event(
        lat, lon, radius_m, modalities=modalities, time_window=time_window,
        max_scenes_per_modality=max_scenes_per_modality,
        radius_factor=radius_factor, gsd=gsd, background=background,
    )
