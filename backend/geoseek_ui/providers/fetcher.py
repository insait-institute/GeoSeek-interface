"""Live imagery through eodata_fetchers (Planetary Computer and GIBS need no credentials), cached on disk."""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import time
from typing import Any

from ..config import MODALITY_CUTOFF, NATIVE_GSD_M
from .base import DayInfo, FetchResult, ImageRequest, NoData, days_from_record

MODALITY_FN_NAME = {"sentinel1_sar": "sentinel1_rtc"}


def effective_gsd_m(modality: str, radius_m: float, max_px: int) -> float:
    """m/px the fetch is served at: native until the frame would exceed max_px, then coarser (modality_info)."""
    return max(NATIVE_GSD_M[modality], 2.0 * radius_m / max_px)


class FetcherProvider:
    name = "fetcher"

    def __init__(self, cfg, dataset):
        self.cfg, self.ds = cfg, dataset
        for key, env in (("eodata_cache", "EODATA_CACHE"), ("eodata_shared_blob_root", "EODATA_SHARED_BLOB_ROOT")):
            v = cfg.fetcher.get(key)
            if v and not os.environ.get(env):
                p = os.path.expandvars(os.path.expanduser(v))
                if not os.path.isabs(p) and cfg.source_file is not None:
                    p = str((cfg.source_file.parent / p).resolve())
                os.environ[env] = p
        self.out = cfg.cache_dir / "fetched"
        self.out.mkdir(parents=True, exist_ok=True)
        try:  # the fetch library logs every cache block at DEBUG; keep the server log readable
            from loguru import logger

            logger.remove()
            logger.add(lambda m: None, level="WARNING")
        except ImportError:
            pass

    def list_days(self, record, side, period_idx, modality) -> list[DayInfo]:
        return days_from_record(record, side, period_idx, modality)

    _avail: dict[tuple, dict[str, dict]] = {}

    def availability(self, modality: str, lat: float, lon: float, radius_m: float, t0: str, t1: str) -> dict[str, dict]:
        """Catalogue scenes per day over the window: STAC inventory for S2 / Landsat / S1 (one search per
        endpoint, cached by the fetch library); the daily composites exist on every day from their first date."""
        t0 = max(t0, MODALITY_CUTOFF[modality])
        if t0 > t1:
            return {}
        if modality in ("modis", "viirs"):
            d, daily = dt.date.fromisoformat(t0), {}
            while d.isoformat() <= t1:
                daily[d.isoformat()] = {"n_scenes": 1, "cloud": None}
                d += dt.timedelta(days=1)
            return daily
        key = (modality, round(lat, 2), round(lon, 2), int(radius_m // 5000), t0, t1)
        if key in self._avail:
            return self._avail[key]
        try:
            import eodata_fetchers as eo

            refs = eo.inventory(
                lat,
                lon,
                radius_m=max(radius_m, 5000.0),
                time=(
                    dt.datetime.fromisoformat(t0),
                    dt.datetime.fromisoformat(t1) + dt.timedelta(hours=23, minutes=59),
                ),
                modalities=[MODALITY_FN_NAME.get(modality, modality)],
            )
        except Exception as err:  # a failed search is not "no scenes": the caller leaves the sensor's days unknown
            raise LookupError(f"catalogue search failed for {modality}: {type(err).__name__}: {err}") from err
        out: dict[str, dict[str, Any]] = {}
        for ref in next(iter(refs.values()), []) if refs else []:
            if ref.datetime is None:
                continue
            day = ref.datetime.date().isoformat()
            cc = ref.props.get("eo:cloud_cover") if isinstance(ref.props, dict) else None
            e = out.setdefault(day, {"n_scenes": 0, "cloud": None})
            e["n_scenes"] = int(e["n_scenes"]) + 1
            if cc is not None:
                e["cloud"] = cc if e["cloud"] is None else min(e["cloud"], cc)
        self._avail[key] = out
        return out

    def fetch(self, req: ImageRequest) -> FetchResult | NoData:
        try:
            import eodata_fetchers as eo
        except ImportError as e:
            return NoData(reason=f"eodata_fetchers not importable: {e}")
        fn = getattr(eo, MODALITY_FN_NAME.get(req.modality, req.modality), None)
        if fn is None:
            return NoData(reason=f"no fetcher for {req.modality}")
        gsd = effective_gsd_m(req.modality, req.radius_m, self.cfg.max_px)
        kw: dict = {"radius_m": req.radius_m}
        if gsd > NATIVE_GSD_M[req.modality]:
            kw["gsd"] = gsd
        day0 = dt.datetime.fromisoformat(req.time)
        day1 = day0 + dt.timedelta(days=1) - dt.timedelta(seconds=1)  # that one day, not the next
        t0 = time.monotonic()
        try:
            res = fn(req.lat, req.lon, time=(day0, day1), result=True, **kw)
        except Exception as e:  # NoDataAvailable, TooCloudy, network: all are "no data" to the player
            return NoData(reason=f"{type(e).__name__}: {str(e)[:4000]}")  # the whole reason: every source tried
        elapsed = time.monotonic() - t0
        key = hashlib.sha1(repr((req.args(), gsd)).encode()).hexdigest()[:16]
        path = self.out / f"{key}.png"
        if not path.exists():
            res.image.save(path)
        prov = res.provenance
        c = prov.cache if isinstance(prov.cache, dict) else {}
        cached = bool(c) and int(c.get("misses", 0) or 0) == 0 and int(c.get("bytes_fetched", 0) or 0) == 0
        served_day = prov.datetimes[0].date().isoformat() if prov.datetimes else req.time
        return FetchResult(
            path=path,
            grid={
                "crs": res.grid.crs,
                "transform": list(res.grid.transform),
                "width": res.grid.width,
                "height": res.grid.height,
            },
            modality=req.modality,
            day=served_day,
            window=None,
            source=prov.source_id,
            scene_ids=list(prov.asset_ids),
            cloud=prov.cloud_fraction,
            coverage=None,
            gsd_m=prov.actual_gsd or gsd,
            cached=cached,
            note=f"live fetch ({prov.scene_selection or 'latest'}), "
            f"{'from cache' if cached else f'downloaded in {elapsed:.0f}s'}",
        )
