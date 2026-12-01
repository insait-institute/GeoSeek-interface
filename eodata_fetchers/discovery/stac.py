"""STAC discovery — one class, parameterized per endpoint (Planetary Computer).

Search is anonymous (keyless). For Planetary Computer, asset
hrefs stay *unsigned*: each ref carries the plan's
:class:`~eodata_fetchers.io.auth.PCSigner`, and the reader signs an href only
when it downloads (:meth:`AssetRef.href`). A read served from the cache then
signs nothing, and a download long after discovery never uses an expired link.

Discovery results are optionally cached in a :class:`MetaCache` so repeated
searches don't burn the search API. Only **unsigned** records are cached:
signed PC URLs expire.

A query with a time window caches EVERY scene in the window (all pages, the
plan's ``query_filter`` applied, no cloud ceiling, newest first) under one key
per (collections, AOI, window); each query's coverage rule is applied to that
list by :meth:`StacDiscovery.refs`, and its cloud ceiling at ranking time
(``rank_best_scene``), so a window where every scene is too cloudy is reported as
``TooCloudy``, not as empty. So a fetch, its relaxed cloud retry, a prefetch and
``inventory()`` (which writes the same entry from its merged search) share one
search. Records keep only the properties in ``_KEEP_PROPS`` (plus the plan's
``query_filter`` keys) so a window of thousands of scenes stays small.
``time=None`` ("latest") is the exception: it cannot list the whole archive, so
it asks the server for the newest ``limit`` scenes under the ceiling and caches
that page under the full query.

A cached entry is parsed once per process: each discovery keeps an LRU of its
recent entries' **unsigned** records with their footprints parsed
(:class:`_WindowLRU`), so the fetch, its relaxed retry, prefetch and the planner
re-reading one window don't each JSON-load it and parse every footprint. The
LRU honours the entry's expiry and is refreshed whenever this process writes the
entry (a search, :meth:`StacDiscovery.seed_window`). ``AssetRef`` construction
stays per call, so refs never share the cached records' dicts.
"""
from __future__ import annotations

import dataclasses as _dc
import datetime as _dt
import hashlib
import json
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from typing import Dict, List, Optional, Sequence

from loguru import logger
from shapely import wkt as _wkt
from shapely.geometry import box, shape

from ..cache.ttl import DAY, settled_ttl
from ..core.errors import EODataError, Misconfigured, TransientNetwork
from ..core.timespec import naive_utc, normalize_timespec, normalize_timespec_naive_utc, parse_iso
from ..core.types import AssetRef, StorageKind
from .base import Discovery, DiscoveryQuery, coverage_share

_now = time.time

# Quantized window cache. A window search cached under its exact box (4 decimals) and exact window is never hit
# by clients that ask for slightly different boxes or days over the same place (every model of an evaluation sweep
# picks its own): their fetches still search upstream, and those searches fill the Planetary Computer search
# slots. A window query is therefore answered from entries keyed by its box
# snapped OUT to a QUANT_DEG grid and by calendar MONTH: missing months are searched once over the snapped box, each
# month stored as its own entry, and the query cut out of them locally (its own box and window). Windows longer than
# QUANT_MAX_MONTHS keep the exact search.
QUANT_DEG = 0.5
QUANT_MAX_MONTHS = 24
QUANT_MAX_CELLS = 16        # a box over more QUANT_DEG cells keeps the exact search: a cold search over the snapped box
                            # of a 150 km box (~40 cells) and whole months runs past the fetch server's cut-off
QUANT_MAX_ABS_LAT = 60.0    # beyond it the exact search: a degree of longitude is short there, so snapping widens
                            # polar boxes several times, and dense Sentinel-1 polar passes make those searches run past
                            # the fetch server's cut-off


def _snap_bbox(bbox) -> tuple:
    """``bbox`` widened to the QUANT_DEG grid (west/south down, east/north up), clamped to the globe."""
    import math
    w, s, e, n = bbox
    q = QUANT_DEG
    return (max(-180.0, math.floor(w / q) * q), max(-90.0, math.floor(s / q) * q),
            min(180.0, math.ceil(e / q) * q), min(90.0, math.ceil(n / q) * q))


def _grid_cells(sbbox) -> List[tuple]:
    """The QUANT_DEG cells (west, south, east, north) tiling a snapped box."""
    w, s, e, n = sbbox
    q = QUANT_DEG
    nx, ny = int(round((e - w) / q)), int(round((n - s) / q))
    return [(round(w + i * q, 6), round(s + j * q, 6), round(w + (i + 1) * q, 6), round(s + (j + 1) * q, 6))
            for j in range(ny) for i in range(nx)]


def _overlaps(footprint, area) -> bool:
    """Whether a scene footprint touches ``area``. No footprint, or one GEOS cannot test even after repair (an
    invalid, self-intersecting polygon raises TopologyException), counts as
    touching: the scene is kept, as the catalogue's own search over the area would have returned it."""
    if footprint is None:
        return True
    try:
        return footprint.intersects(area)
    except Exception:  # noqa: BLE001 - shapely.errors.GEOSException
        try:
            return footprint.buffer(0).intersects(area)
        except Exception:  # noqa: BLE001
            return True


def _month_windows(lo: _dt.datetime, hi: _dt.datetime) -> List[tuple]:
    """The calendar months (naive UTC ``(first instant, last instant)``) that ``[lo, hi]`` touches."""
    out, y, m = [], lo.year, lo.month
    while (y, m) <= (hi.year, hi.month):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append((_dt.datetime(y, m, 1), _dt.datetime(ny, nm, 1) - _dt.timedelta(microseconds=1)))
        y, m = ny, nm
    return out


def _time_to_stac(time) -> Optional[str]:
    """Render a TimeSpec as a STAC ``datetime`` parameter.

    Window semantics come from :func:`core.timespec.normalize_timespec`.
    """
    bounds = normalize_timespec(time)
    if bounds is None:
        return None
    lo, hi = bounds
    return f"{lo.isoformat()}/{hi.isoformat()}"


# Newest first. With ``max_items=limit`` this makes a ``time=None`` search return
# "the N most recent scenes" rather than an arbitrary page, which is what lets it
# actually mean "latest".
_SORT_NEWEST = [{"field": "properties.datetime", "direction": "desc"}]

# Item properties kept in a cached record: exact keys, and prefixes ending in ":". The rest of a STAC item's
# properties is dropped, since a window entry holds every scene in the window. The plan's ``query_filter`` keys
# are kept too.
_KEEP_PROPS = ("eo:cloud_cover", "cloud_cover", "platform", "constellation", "instruments", "gsd", "credit",
               "end_datetime", "processing:version",
               "proj:", "s2:", "landsat:", "sar:", "sat:", "view:", "s1:")


# The item fields a record is built from, for an endpoint that takes the ``fields`` extension
# (``StacDiscovery.fields_ext``); the mapped assets are added per plan. ``properties`` is asked for whole: the
# kept prefixes (``proj:``, ``s2:``, ...) cannot be wildcarded in the extension. Measured on Planetary Computer
# (a 10 km AOI over a month): Sentinel-2 / Landsat windows 60-63% smaller, Sentinel-1 3-8%, records
# identical.
_ITEM_FIELDS = ("id", "collection", "type", "stac_version", "stac_extensions", "bbox", "geometry", "properties")
# (connect, read) seconds for every STAC API request. pystac-client's default is none at all.
_STAC_TIMEOUT = (10.0, 30.0)


def union_fields(discoveries) -> Optional[dict]:
    """The ``fields`` of one search serving several plans: the union of theirs, or None (everything) when any
    plan asks for everything."""
    parts = [d.search_fields() for d in discoveries]
    if not parts or any(f is None for f in parts):
        return None
    include = []
    for f in parts:
        include += [k for k in f["include"] if k not in include]
    return {"include": include}


# Page size of a window search. pystac-client follows every page (``limit`` is a
# page size, not a cap), so this only sets how many requests a window costs.
WINDOW_PAGE = 500


# Cached entries kept parsed in memory, per discovery.
WINDOW_LRU_SIZE = 64


class _WindowLRU:
    """Parsed cache entries: key -> ``(expires, [(record, footprint), ...])``. Thread-safe."""

    def __init__(self, size: int = WINDOW_LRU_SIZE):
        self.size = size
        self._d: "OrderedDict[str, tuple]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[list]:
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return None
            if hit[0] is not None and _now() > hit[0]:
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return hit[1]

    def put(self, key: str, parsed: list, expires: Optional[float]) -> None:
        with self._lock:
            self._d[key] = (expires, parsed)
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)


def matches_filter(props: dict, flt: dict) -> bool:
    """Client-side evaluation of a STAC ``query`` filter: {key: value} or {key: {"eq"|"in"|"lt"|"gt"...}}."""
    for key, cond in (flt or {}).items():
        v = props.get(key)
        if not isinstance(cond, dict):
            if v != cond:
                return False
            continue
        for op, arg in cond.items():
            if op == "eq" and v != arg:
                return False
            if op == "neq" and v == arg:
                return False
            if op == "in" and v not in arg:
                return False
            if op in ("lt", "lte", "gt", "gte"):
                if v is None:
                    return False
                if op == "lt" and not v < arg:
                    return False
                if op == "lte" and not v <= arg:
                    return False
                if op == "gt" and not v > arg:
                    return False
                if op == "gte" and not v >= arg:
                    return False
    return True


def newest_first(records: List[dict]) -> List[dict]:
    """Records by acquisition time, newest first (undated last). Sorted here rather than trusted to the
    server: the Sort extension is optional."""
    def epoch(r):
        if not r["datetime"]:
            return float("-inf")
        d = _dt.datetime.fromisoformat(r["datetime"])
        if d.tzinfo is None:
            d = d.replace(tzinfo=_dt.timezone.utc)
        return d.timestamp()
    return sorted(records, key=epoch, reverse=True)


@contextmanager
def typed_errors(what: str):
    """Raise any failure in the block as a fail-over error. A rejected query/collection is a permanent config
    error, not a transient blip -- Misconfigured keeps the reason diagnostic (both are FailOverError, so
    behaviour is the same)."""
    try:
        yield
    except EODataError:
        raise                      # already typed (e.g. Misconfigured)
    except Exception as e:
        if any(s in str(e) for s in ("400", "Bad Request", "Invalid", "422", "Unprocessable")):
            raise Misconfigured(f"{what}: {e}") from e
        raise TransientNetwork(f"{what}: {e}") from e


class StacDiscovery(Discovery):
    def __init__(
        self,
        endpoint: str,
        collections: Sequence[str],
        source_id: str,
        *,
        storage: StorageKind = StorageKind.HTTP,
        signer: Optional[object] = None,          # PCSigner or None
        asset_map: Optional[Dict[str, str]] = None,   # role -> STAC asset key
        native_gsd: float = 10.0,
        query_filter: Optional[dict] = None,
        meta_cache: Optional[object] = None,      # cache.simple_caches.MetaCache
        cache_ttl: float = 6 * 3600,
        settled_cache_ttl: Optional[float] = 90 * DAY,
        settle_days: float = 30,
        net: Optional[object] = None,             # io.net.NetClient
        host_key: Optional[str] = None,
        multi_collection: bool = True,
        fields_ext: bool = False,
        provider: Optional[str] = None,
    ):
        self.endpoint = endpoint
        self.collections = list(collections)
        self.source_id = source_id
        self.storage = storage
        self.signer = signer
        self.asset_map = asset_map
        self.native_gsd = native_gsd
        self.query_filter = query_filter or {}
        self.meta_cache = meta_cache
        # A search whose window ended over ``settle_days`` ago has settled (late
        # ingestion is done) and keeps ``settled_cache_ttl``; open or recent
        # windows keep the short ``cache_ttl``. Settled results still expire:
        # catalogues are occasionally reprocessed (new item ids, moved assets),
        # and only the hrefs, never the pixels, live in here.
        self.cache_ttl = cache_ttl
        self.settled_cache_ttl = settled_cache_ttl
        self.settle_days = settle_days
        self.net = net
        self.provider = provider
        # Rate-limit bucket to charge. Defaults to the provider ("pc"), so every
        # collection from one provider shares a budget, which is how the
        # provider counts it too.
        self.host_key = host_key or self.provider
        # Whether the endpoint takes several collections in one search
        # (``inventory()`` merges plans' searches when it does). Planetary
        # Computer accepts exactly one.
        self.multi_collection = multi_collection
        # Ask window searches for only the fields a record keeps (STAC ``fields``
        # extension; see ``_ITEM_FIELDS``). Off unless the endpoint is known to
        # honour it and return the same records.
        self.fields_ext = fields_ext
        self._client = None
        self._sortby_ok = True   # cleared if the server rejects the Sort extension
        self._lru = _WindowLRU()
        self.quantize = True     # window entries per snapped box and month (see QUANT_DEG); False: exact keys

    def _open(self):
        if self._client is None:
            try:
                from pystac_client import Client
            except ImportError as e:  # pragma: no cover
                raise Misconfigured("pystac-client not installed") from e
            # Without a timeout a Planetary Computer search that hangs holds its worker until the fetch server's
            # cut-off; with one it fails after the read timeout and the inventory retries it.
            self._client = Client.open(self.endpoint, timeout=_STAC_TIMEOUT)
        return self._client

    # -- public ------------------------------------------------------------ #
    def discover(self, query: DiscoveryQuery) -> List[AssetRef]:
        qp = self._quant_parts(query)
        if qp is not None:
            return self.refs(self._clip(self._quantized(query, *qp), query), query)
        if query.time is None:
            key, search = self._cache_key(query), lambda: self._search(query)
        else:
            key, search = self._window_key(query), lambda: self._search_window(query)
        parsed = self._cached(key)
        if parsed is not None:
            logger.debug(f"[{self.source_id}] discovery cache hit ({len(parsed)})")
        elif self.net is None:
            parsed = self._search_and_cache(key, query, search)
        else:
            # Concurrent identical searches (a prefetch and a fetch of the
            # same AOI) share one request: gate() rate-limits pystac-client's
            # call but can't de-duplicate it.
            parsed = self.net.single_flight(
                key, lambda: self._search_and_cache(key, query, search))

        # Rebuild AssetRefs every call (unsigned; the reader signs at download).
        return self.refs(parsed, query)

    def refs(self, parsed: List[tuple], query: DiscoveryQuery) -> List[AssetRef]:
        """Signed refs of the parsed records (``(record, footprint)`` pairs) meeting ``query.require_coverage``,
        order kept. No cloud ceiling: the pipeline applies ``max_cloud`` when ranking, so an all-cloudy window is
        ``TooCloudy``, not empty."""
        aoi = box(*query.bbox)
        out = []
        for r, footprint in parsed:
            if query.require_coverage > 0 and footprint is not None \
                    and coverage_share(footprint, aoi) < query.require_coverage:
                continue
            out.append(self._record_to_ref(r, footprint))
        return out

    def cached_window(self, query: DiscoveryQuery) -> Optional[List[AssetRef]]:
        """The refs of ``query``'s cached window entry (as :meth:`discover` reads it), or None when not cached."""
        qp = self._quant_parts(query)
        if qp is not None:
            parts = [self._cached(self._cell_key(query, c, mw)) for c in qp[1] for mw in qp[2]]
            if any(p is None for p in parts):
                return None
            return self.refs(self._clip([x for p in parts for x in p], query), query)
        parsed = self._cached(self._window_key(query))
        return None if parsed is None else self.refs(parsed, query)

    def search_window_of(self, query: DiscoveryQuery) -> tuple:
        """``(bbox, time)`` a search must cover to seed ``query``'s entries: the snapped box over its whole months
        when quantized, else its own box and window. ``inventory()`` searches this."""
        qp = self._quant_parts(query)
        if qp is None:
            return query.bbox, query.time
        return qp[0], (qp[2][0][0], qp[2][-1][1])

    def seed_window(self, query: DiscoveryQuery, items) -> List[AssetRef]:
        """Write ``query``'s window entry from the items of a wider search (more collections, no query filter),
        exactly as its own window search would have, and return its refs. Used by ``inventory()``, which searched
        :meth:`search_window_of` (so, quantized, every cell and month entry of the snapped box)."""
        records = self._window_records(
            i for i in items
            if _collection_of(i) in self.collections and matches_filter(i.properties, self.query_filter))
        qp = self._quant_parts(query)
        if qp is not None:
            return self.refs(self._clip(self._store_cells(query, qp[1], qp[2], records), query), query)
        return self.refs(self._store(self._window_key(query), query, records), query)

    # -- quantized entries: one per QUANT_DEG cell and calendar month (see QUANT_DEG) -------------- #
    def _quant_parts(self, query: DiscoveryQuery) -> Optional[tuple]:
        """``(snapped bbox, [cells], [month windows])`` for a quantizable window query, else None (no window, a
        box crossing the antimeridian, more than QUANT_MAX_CELLS cells or QUANT_MAX_MONTHS months)."""
        if not self.quantize or query.time is None:
            return None
        bounds = normalize_timespec_naive_utc(query.time)
        w, s, e, n = query.bbox
        if bounds is None or w > e or s > n or max(abs(s), abs(n)) > QUANT_MAX_ABS_LAT:
            return None
        months = _month_windows(*bounds)
        sbbox = _snap_bbox(query.bbox)
        cells = _grid_cells(sbbox)
        if not months or len(months) > QUANT_MAX_MONTHS or not cells or len(cells) > QUANT_MAX_CELLS:
            return None
        return sbbox, cells, months

    def _cell_query(self, query: DiscoveryQuery, cell, mw) -> DiscoveryQuery:
        return _dc.replace(query, bbox=tuple(cell), time=mw)

    def _cell_key(self, query: DiscoveryQuery, cell, mw) -> str:
        return self._window_key(self._cell_query(query, cell, mw))

    def _store_cells(self, query: DiscoveryQuery, cells, months, records: List[dict]) -> List[tuple]:
        """Split ``records`` (one search over ``cells`` and ``months``) per cell (footprint intersects it) and
        month (dated in it); store each entry; all parsed records. A record without a footprint goes to every
        cell and one without a date to every month (the cut keeps them)."""
        fps = [(r, _wkt.loads(r["footprint_wkt"]) if r.get("footprint_wkt") else None,
                naive_utc(parse_iso(r["datetime"])) if r.get("datetime") else None) for r in records]
        return [x for p in self._store_cell_entries(query, cells, months, fps).values() for x in p]

    def _store_cell_entries(self, query: DiscoveryQuery, cells, months, fps) -> Dict[tuple, List[tuple]]:
        """:meth:`_store_cells` per entry: ``{(cell, month): parsed}``."""
        out = {}
        for c in cells:
            cb = box(*c)
            in_cell = [(r, d) for r, fp, d in fps if _overlaps(fp, cb)]
            for mw in months:
                part = [r for r, d in in_cell if d is None or mw[0] <= d <= mw[1]]
                out[(c, mw)] = self._store(self._cell_key(query, c, mw), self._cell_query(query, c, mw), part)
        return out

    def _quantized(self, query: DiscoveryQuery, sbbox, cells, months) -> List[tuple]:
        """Every parsed record of ``query``'s cell-month entries. Missing ones are searched in ONE search over the
        box of the missing cells and the span of the missing months (single-flighted); every cell and month inside
        that search is stored, each complete."""
        parsed, missing = [], []
        for c in cells:
            for mw in months:
                p = self._cached(self._cell_key(query, c, mw))
                if p is None:
                    missing.append((c, mw))
                else:
                    parsed += p
        if missing:
            mc = sorted({c for c, _ in missing})
            mm = sorted({mw for _, mw in missing})
            rect = (min(c[0] for c in mc), min(c[1] for c in mc), max(c[2] for c in mc), max(c[3] for c in mc))
            span_cells, span_months = _grid_cells(rect), [mw for mw in months if mm[0][0] <= mw[0] <= mm[-1][0]]
            span = self._cell_query(query, rect, (mm[0][0], mm[-1][1]))

            def run():
                again = [self._cached(self._cell_key(query, c, mw)) for c, mw in missing]
                if all(p is not None for p in again):          # a flight that just finished stored them
                    return [x for p in again for x in p]
                records = self._search_window(span)
                fps = [(r, _wkt.loads(r["footprint_wkt"]) if r.get("footprint_wkt") else None,
                        naive_utc(parse_iso(r["datetime"])) if r.get("datetime") else None) for r in records]
                entries = self._store_cell_entries(query, span_cells, span_months, fps)
                return [x for pair in missing for x in entries.get(pair, [])]

            parsed += self.net.single_flight(self._window_key(span), run) if self.net is not None else run()
        return parsed

    @staticmethod
    def _clip(parsed: List[tuple], query: DiscoveryQuery) -> List[tuple]:
        """The records of ``parsed`` inside ``query``'s own box (footprint intersects it) and window (dated in
        it), newest first, each once. A record without a footprint or a date is kept (it cannot be tested)."""
        bounds = normalize_timespec_naive_utc(query.time)
        aoi, seen, out = box(*query.bbox), set(), []
        for r, fp in parsed:
            if r.get("id") in seen:
                continue
            if not _overlaps(fp, aoi):
                continue
            if bounds is not None and r.get("datetime"):
                d = naive_utc(parse_iso(r["datetime"]))
                if d < bounds[0] or d > bounds[1]:
                    continue
            seen.add(r.get("id"))
            out.append((r, fp))
        out.sort(key=lambda x: x[0].get("datetime") or "", reverse=True)
        return out

    def seed_subwindows(self, query: DiscoveryQuery, times) -> int:
        """Write the window entry of each ``time`` (a later fetch's ``time=``) from ``query``'s cached window entry,
        so that fetch is a cache hit; how many were written.

        A window search holds every scene in its window, so the scenes of a window inside it are its records dated
        inside that window. A time whose window reaches outside ``query``'s is skipped (scenes outside were never
        searched), as is every time when a record has no date (it cannot be placed), and an entry already cached is
        left as it is. Nothing is written without a cached window entry. Quantized, a fetch's window is answered from
        its month entries, which the inventory already stored, so nothing is seeded."""
        if self._quant_parts(query) is not None:
            return 0
        parsed = self._cached(self._window_key(query))
        outer = normalize_timespec_naive_utc(query.time)
        if parsed is None or outer is None or any(not r["datetime"] for r, _ in parsed):
            return 0
        dated = [(r, naive_utc(parse_iso(r["datetime"]))) for r, _ in parsed]
        n = 0
        for t in times:
            lo, hi = normalize_timespec_naive_utc(t)
            if lo < outer[0] or hi > outer[1]:
                continue
            sub = _dc.replace(query, time=t)
            key = self._window_key(sub)
            if self._cached(key) is None:
                self._store(key, sub, [r for r, d in dated if lo <= d <= hi])     # stays newest first
                n += 1
        return n

    def _window_records(self, items) -> List[dict]:
        """A window entry: the items' records, newest first."""
        return newest_first([self._item_to_record(i) for i in items])

    def _cached(self, key: str) -> Optional[List[tuple]]:
        """The parsed entry under ``key``: from the in-process LRU, else the meta cache (then remembered)."""
        if self.meta_cache is None:
            return None
        parsed = self._lru.get(key)
        if parsed is not None:
            return parsed
        hit = self.meta_cache.get_with_expiry(key)
        if hit is None:
            return None
        return self._remember(key, hit[0], hit[1])

    def _remember(self, key: str, records: List[dict], expires: Optional[float]) -> List[tuple]:
        parsed = [(r, _wkt.loads(r["footprint_wkt"]) if r["footprint_wkt"] else None) for r in records]
        if self.meta_cache is not None:
            self._lru.put(key, parsed, expires)
        return parsed

    def _store(self, key: str, query: DiscoveryQuery, records: List[dict]) -> List[tuple]:
        """Write an entry to the meta cache and the LRU; its parsed records."""
        ttl = self.ttl_for(query)
        if self.meta_cache is not None:
            self.meta_cache.put(key, records, ttl=ttl)
        return self._remember(key, records, None if ttl is None else _now() + ttl)

    def _search_and_cache(self, key: str, query: DiscoveryQuery, search) -> List[tuple]:
        # A flight that finished just before ours started already cached it.
        parsed = self._cached(key)
        if parsed is not None:
            return parsed
        return self._store(key, query, search())       # UNSIGNED, serializable dicts

    # -- search + parse (cacheable, unsigned) ------------------------------ #
    def search_fields(self) -> Optional[dict]:
        """The ``fields`` this plan's window search asks for, or None (whole items)."""
        if not self.fields_ext:
            return None
        assets = [f"assets.{k}" for k in self.asset_map.values()] if self.asset_map else ["assets"]
        return {"include": list(_ITEM_FIELDS) + assets}

    def window_items(self, collections: Sequence[str], bbox, time, query_filter: Optional[dict] = None,
                     *, what: Optional[str] = None, fields: Optional[dict] = None) -> list:
        """Every item of ``collections`` over ``bbox`` within ``time``, all pages. Shared with ``inventory()``,
        which asks for several collections at once and splits the items per plan. ``fields``: the STAC fields
        extension's include list (None: whole items). Failures are typed (:func:`typed_errors`); ``what``
        labels them."""
        search_kwargs = dict(collections=list(collections), bbox=list(bbox), limit=WINDOW_PAGE,
                             datetime=_time_to_stac(time))
        if query_filter:
            search_kwargs["query"] = dict(query_filter)
        if fields:
            search_kwargs["fields"] = fields
        # ``Client.open`` hits the network too (it fetches the catalog), so it
        # belongs inside the guard: an endpoint outage is exactly the case
        # fail-over exists for, and pystac_client.APIError isn't in our taxonomy.
        # Every PAGE is one request to the host and passes the gate on its own:
        # a window of years over a wide box runs to many pages, and charging the
        # bucket once per search would let a few searches exceed the host's limit.
        with typed_errors(what or f"STAC search {self.source_id}"):
            if self._client is None:
                with self._gate():
                    self._open()
            search = self._open().search(**search_kwargs)
            pager = getattr(search, "pages", None)
            if pager is None:                      # a client without paging: one gated call
                with self._gate():
                    return list(search.items())
            pages = pager()
            items: list = []
            while True:
                with self._gate():                 # one request per page (the closing step makes none)
                    try:
                        page = next(pages)
                    except StopIteration:
                        break
                items.extend(page)
            return items

    def _search_window(self, query: DiscoveryQuery) -> List[dict]:
        """The window's records, newest first, before any coverage rule (see :meth:`refs`)."""
        items = self.window_items(self.collections, query.bbox, query.time, self.query_filter,
                                  fields=self.search_fields())
        records = self._window_records(items)
        logger.debug(f"[{self.source_id}] STAC returned {len(records)} scenes in the window")
        return records

    def _search(self, query: DiscoveryQuery) -> List[dict]:
        """``time=None``: the newest ``limit`` scenes under the cloud ceiling, asked of the server."""
        q = dict(self.query_filter)
        if query.max_cloud is not None:
            q.setdefault("eo:cloud_cover", {"lt": query.max_cloud})

        search_kwargs = dict(
            collections=self.collections,
            bbox=list(query.bbox),
            limit=query.limit,
            max_items=query.limit,     # ``limit`` alone is a page size: pystac-client would page the whole archive
        )
        if q:
            search_kwargs["query"] = q

        with typed_errors(f"STAC search {self.source_id}"), self._gate():
            items = self._fetch_items(self._open(), search_kwargs)

        records = [self._item_to_record(item) for item in items]
        logger.debug(f"[{self.source_id}] STAC returned {len(records)} assets")
        return records

    def _gate(self):
        """Politeness gate for the search call, or a no-op without a NetClient."""
        if self.net is None:
            return nullcontext()
        return self.net.gate(self.host_key)

    def _fetch_items(self, client, search_kwargs: dict):
        """Run the search, newest-first when the API supports sorting.

        ``max_items`` bounds how many items come back, so *which* ones matters: with
        no sort the API returns an arbitrary page and ``time=None`` cannot mean
        "latest" no matter how the results are ranked afterwards. The Sort
        extension is optional, so a server that rejects it is remembered and not
        asked again.
        """
        if self._sortby_ok:
            try:
                return list(client.search(sortby=_SORT_NEWEST, **search_kwargs).items())
            except Exception as e:  # noqa: BLE001
                # Could be a genuine "Sort extension unsupported" (a 400) or just
                # a transient blip. Only disable sortby *permanently* if the
                # unsorted retry succeeds — proving the sort clause was the
                # problem. If the retry also fails, let that error propagate and
                # leave the flag alone, so one transient 500 doesn't silently
                # break "latest scene" for the rest of this object's life.
                items = list(client.search(**search_kwargs).items())
                self._sortby_ok = False
                logger.debug(
                    f"[{self.source_id}] sortby rejected ({e}); disabled for "
                    "this source, continuing unsorted"
                )
                return items
        return list(client.search(**search_kwargs).items())

    def _item_to_record(self, item) -> dict:
        """Serializable, UNSIGNED record (hrefs left raw; signed at read time)."""
        assets: Dict[str, str] = {}
        keys = self.asset_map or {k: k for k in item.assets}
        for role, akey in keys.items():
            if akey in item.assets:
                assets[role] = self._href(item.assets[akey])
        # `.get("gsd", default)` returns None for an explicit "gsd": null, and
        # float(None) would abort the whole discovery for one odd item.
        gsd = item.properties.get("gsd")
        native_gsd = float(gsd) if gsd is not None else self.native_gsd
        return {
            "id": item.id,
            "datetime": item.datetime.isoformat() if item.datetime else None,
            "footprint_wkt": _wkt.dumps(shape(item.geometry), rounding_precision=6) if item.geometry else None,
            "crs": self._item_crs(item),
            "native_gsd": native_gsd,
            "assets": assets,
            "props": _json_safe(self._kept_props(item.properties)),
        }

    def _href(self, asset) -> str:
        return asset.href

    def _kept_props(self, props: dict) -> dict:
        """The properties a record keeps: ``_KEEP_PROPS`` and the keys the plan's ``query_filter`` tests."""
        return {k: v for k, v in props.items()
                if k in self.query_filter or any(k.startswith(p) if p.endswith(":") else k == p for p in _KEEP_PROPS)}

    def _record_to_ref(self, rec: dict, footprint) -> AssetRef:
        dt = _dt.datetime.fromisoformat(rec["datetime"]) if rec["datetime"] else None
        return AssetRef(
            id=rec["id"], source_id=self.source_id, datetime=dt,
            footprint=footprint, crs=rec["crs"], native_gsd=rec["native_gsd"],
            assets=dict(rec["assets"]), storage=self.storage,
            props=dict(rec["props"]),                # the record is shared (LRU)
            provider=self.provider, signer=self.signer,     # signed by the reader, at download
        )

    # -- cache key --------------------------------------------------------- #
    def batch_key(self, query: DiscoveryQuery) -> Optional[tuple]:
        """Plans on one endpoint over one AOI and window share an inventory search
        (``core.inventory``), which then seeds each plan's window entry."""
        return (self.endpoint, tuple(round(x, 4) for x in query.bbox), _time_to_stac(query.time))

    def ttl_for(self, query: DiscoveryQuery) -> Optional[float]:
        """Cache lifetime of this query's results (see ``settle_days``)."""
        bounds = normalize_timespec(query.time)
        return settled_ttl(bounds[1] if bounds else None, fresh=self.cache_ttl,
                           settle_days=self.settle_days, settled=self.settled_cache_ttl)

    def _cache_key(self, query: DiscoveryQuery) -> str:
        """Key of a ``time=None`` search: the server applied the ceiling and the limit, so both are in it."""
        return self._key(query, max_cloud=query.max_cloud, limit=query.limit, sortby="datetime desc")

    def _window_key(self, query: DiscoveryQuery) -> str:
        """Key of a window search: one entry for every ceiling, coverage rule and limit (see :meth:`select`)."""
        return self._key(query, window="all")

    def _key(self, query: DiscoveryQuery, **extra) -> str:
        payload = {
            "endpoint": self.endpoint,
            "collections": self.collections,
            "bbox": [round(v, 4) for v in query.bbox],
            "time": _time_to_stac(query.time),
            "query_filter": self.query_filter,
            "asset_map": self.asset_map,
            **extra,
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return f"stac|{self.source_id}|{hashlib.sha256(blob.encode()).hexdigest()}"

    @staticmethod
    def _item_crs(item) -> str:
        props = item.properties
        epsg = props.get("proj:epsg") or props.get("proj:code")
        if epsg:
            if isinstance(epsg, str) and epsg.upper().startswith("EPSG:"):
                return epsg
            return f"EPSG:{epsg}"
        wkt = props.get("proj:wkt2")
        if wkt:
            return wkt
        return "EPSG:4326"


def _collection_of(item) -> Optional[str]:
    return getattr(item, "collection_id", None) or (item.get_collection().id if hasattr(item, "get_collection") else None)


def _json_safe(props: dict) -> dict:
    """Drop non-JSON-serializable STAC property values (keep the rest)."""
    safe = {}
    for k, v in props.items():
        try:
            json.dumps(v)
            safe[k] = v
        except (TypeError, ValueError):
            safe[k] = str(v)
    return safe
