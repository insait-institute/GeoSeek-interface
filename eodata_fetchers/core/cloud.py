"""Cloud over a box, from a scene's own quality band, read only inside the box.

A catalogue's ``eo:cloud_cover`` describes the whole tile and says nothing about a small AOI inside it. This
reads the scene's QA band over the AOI and counts cloud pixels there. The QA asset must be part of the
scene's ``assets`` (see the ``aux`` entries of the source plans' ``asset_map``), which an inventory or a
discovery result already carries (signed here, for the read) -- so no catalogue lookup is needed.

    pct = cloud_over_bbox(asset, (west, south, east, north))   # percent, or None when the product has no QA band

Presets, keyed by the source id prefix:
    sentinel-2 L2A   SCL classes 3 (cloud shadow), 8 (cloud medium), 9 (cloud high), 10 (thin cirrus); 0 = no data
    landsat C2 L2    QA_PIXEL bits 1 (dilated cloud), 2 (cirrus), 3 (cloud), 4 (cloud shadow); bit 0 = fill
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .types import AssetRef

# source id substring -> (asset role, kind, spec)
QA_PRESETS = {
    "sentinel-2-l2a": ("SCL", "values", {3, 8, 9, 10}),
    "landsat-c2-l2": ("qa_pixel", "bits", (1, 2, 3, 4)),
}


def qa_preset(asset: AssetRef):
    for key, preset in QA_PRESETS.items():
        if key in asset.source_id and preset[0] in asset.assets:
            return preset
    return None


def cloud_over_bbox(asset: AssetRef, bbox: Tuple[float, float, float, float], *, gdal_env: Optional[dict] = None,
                    ctx=None) -> Optional[float]:
    """Percent of the box's valid pixels that the scene's QA band marks as cloud (or shadow); None without a QA band.

    The read needs no context; ``ctx`` (or the default context) only matters when it is a fetch server's client,
    which then reads on the server."""
    from .context import remote_default
    remote = ctx if getattr(ctx, "remote", False) else (remote_default() if ctx is None else None)
    if remote is not None:
        return remote.cloud_over_bbox(asset, bbox, gdal_env=gdal_env)
    preset = qa_preset(asset)
    if preset is None:
        return None
    band, kind, spec = preset
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds
    with rasterio.Env(**(gdal_env or {})):
        with rasterio.open(asset.href(band)) as ds:
            west, south, east, north = bbox
            b = transform_bounds("EPSG:4326", ds.crs, west, south, east, north)
            win = from_bounds(*b, transform=ds.transform).round_offsets().round_lengths()
            try:
                win = win.intersection(Window(0, 0, ds.width, ds.height))
            except Exception:  # noqa: BLE001 - rasterio raises when the box lies outside the scene
                return None
            if win.width < 1 or win.height < 1:
                return None
            arr = ds.read(1, window=win)
    if kind == "values":
        valid = arr != 0
        cloud = np.isin(arr, list(spec))
    else:
        valid = (arr & 1) == 0
        cloud = np.zeros(arr.shape, dtype=bool)
        for bit in spec:
            cloud |= ((arr >> bit) & 1).astype(bool)
    n = int(valid.sum())
    return None if n == 0 else round(100.0 * float((cloud & valid).sum()) / n, 1)
