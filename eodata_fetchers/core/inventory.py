"""Inventory: which scenes exist over an AOI and a time window, for several modalities, in as few
catalogue requests as possible.

``fetch`` discovers per source plan, one STAC search per collection. A caller that wants to know what
exists before fetching -- a dataset stage listing the scenes of thousands of records, a UI showing what a
site has -- would otherwise pay one search per modality per AOI. Collections hosted on the same STAC
endpoint can be asked for together (a STAC search takes a list of collections), and that is a property of
the endpoint, not of a modality, so the batching lives here, above the plans, and every plan's own
discovery cache is seeded from the answer exactly as if it had been queried alone.

    refs = inventory(lat, lon, radius_m, time=(t0, t1), modalities=["sentinel2_rgb", "landsat_rgb", "sentinel1_rtc", "modis"])
    refs["sentinel2_rgb"]   # -> [AssetRef, ...] over the window, newest first; ref.href(band) is signed

* STAC plans are grouped by (endpoint, AOI, window); each group is ONE search with the union of the
  plans' collections where the endpoint allows it (``StacDiscovery.multi_collection``;
  Planetary Computer takes one collection per search, so there it is one search per collection). The search
  follows every page, so it holds every scene in the window. Items are split back per plan by
  ``collection_id`` and each plan's own ``query_filter`` (e.g. Landsat's platform list), applied client-side,
  and written to the plan's ``MetaCache`` as the window entry its own ``discover()`` reads and writes
  (``StacDiscovery._window_key``): every scene in the window, newest first. A later ``fetch`` over the same AOI
  and window -- any cloud ceiling, its relaxed retry, a prefetch -- is a cache hit on the same list it would
  have searched, and a window ``fetch`` already cached spares the inventory its search. The plan's coverage
  rule is applied on read (``StacDiscovery.refs``), as for ``fetch``. The window entry is keyed by the AOI box,
  so a fetch hits it only over the same grid: pass the fetch's ``gsd`` / ``size`` / ``crs`` here too.
* Which plans share a search is the discovery's call (``Discovery.batch_key``): STAC plans on one endpoint over
  one AOI and window do. Every other plan is listed alone by its own ``Discovery.inventory``: daily layers
  (WMTS: MODIS, VIIRS) yield one ref per calendar day of the window without network; any other runs its
  discovery over the window.
* A modality's batched (STAC) plans are inventoried by COLLECTION, in priority order. Every plan on the first
  collection (its default source and the variants sharing it, e.g. Sentinel-1 RTC in VV and in HH) is split
  from the same search. A later STAC collection (Sentinel-1 GRD after RTC) is always searched too. Where the
  scenes found so far leave the AOI uncovered -- no scene at all, or a day whose scenes cover less than
  FULL_COVER of it -- all its scenes are listed; otherwise only its scenes on days the earlier collections do
  not list. Over open ocean, where Planetary Computer makes no RTC, the GRD fall-back is so listed and the
  pinned fetch can reach it.
* Every non-batched plan is listed, fail-overs included, so a pinned fetch can reach any source ``fetch`` would. A plan whose discovery
  fails is logged and left out, as ``fetch`` would move past it.
* A scene listed by several plans of one collection is one ref with their assets united; a ref with no asset
  under any plan's map (the fetch could not read it) is dropped.
* Independent searches run concurrently (the endpoints' host gates still cap them): the groups, and an
  endpoint's per-collection searches, and then each modality's fall-back tiers (sequential within a modality,
  since each depends on the scenes found before it). Refs keep the order a sequential run gives. A search that
  fails (a fail-over error) is logged and its plans left out; the rest of the inventory goes on. A merged
  search that fails is first retried once per collection (an endpoint not declared one-collection may refuse
  it). Identical searches in flight at once (two modalities falling back to one collection) are sent once.

No cloud ceiling is applied; every scene carries its catalogue cloud figure in ``props``. ``time`` must be a
window: "latest" has no finite inventory.
"""
from __future__ import annotations

import dataclasses as _dc
import contextvars
import json
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence

import time

from loguru import logger
from shapely.geometry import box
from shapely.ops import unary_union

from ..core.errors import FailOverError, InvalidRequest, Misconfigured, RateLimited, TransientNetwork
from ..core.geometry import grid_bbox_4326, resolve_target_grid
from ..core.types import AssetRef, ImageRequest
from ..discovery.base import DiscoveryQuery
from ..discovery.stac import _time_to_stac, union_fields
from ..io.net import bind_context

# Transient failures (a rate limit, an open circuit, a timeout, a 5xx, a resolver failure). Empty (the default): the
# source fails over like any other failure, logged and left out. Set to pauses in seconds (e.g. (5, 10, 20, 40, 60, 60))
# and the search is waited out and repeated along them, then the failure RAISES: nothing is listed short. An evaluation
# that must not depend on an archive's availability sets this.
RETRY_WAITS_S: tuple = ()
# Per-call override of RETRY_WAITS_S (``retry_waits``): the fetch server runs each client's inventory with that
# client's pauses, which a module global shared by every client could not hold.
_RETRY_WAITS: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar("eodata_inventory_retry_waits",
                                                                                  default=None)
FULL_COVER = 0.999             # a day's scenes cover the AOI when their union holds this share of it
MAX_PARALLEL = 8               # concurrent inventory searches (the host gates cap each endpoint further)


def _retry_waits() -> tuple:
    """The pauses in force: this call's (``retry_waits``), else RETRY_WAITS_S."""
    w = _RETRY_WAITS.get()
    return tuple(RETRY_WAITS_S) if w is None else w


@contextmanager
def retry_waits(waits):
    """Use ``waits`` instead of RETRY_WAITS_S for the inventories run inside the block (this thread and the
    workers it starts)."""
    token = _RETRY_WAITS.set(tuple(waits))
    try:
        yield
    finally:
        _RETRY_WAITS.reset(token)


def _retry_transient(fn, what: str):
    """``fn()``; a RateLimited or TransientNetwork failure is waited out along the retry pauses (RETRY_WAITS_S) and
    the call repeated, the last one raised. Other failures propagate at once. With no pauses this is a plain call."""
    waits = _retry_waits()
    for i, wait in enumerate(waits + (None,)):
        try:
            return fn()
        except (RateLimited, TransientNetwork) as e:
            if wait is None:
                raise
            logger.info(f"[inventory] {what}: {e!r}; retry {i + 1}/{len(waits)} in {wait} s")
            time.sleep(wait)


def _tier_key(plan):
    """Plans that search the same catalogue collection form one tier (Sentinel-1 RTC-VV and RTC-HH do)."""
    d = plan.discovery
    return (d.endpoint, tuple(d.collections), repr(sorted((d.query_filter or {}).items())))


def _plan_tiers(batched) -> List[list]:
    """Batched ``(plan, query)`` pairs of a modality, grouped by collection in priority order. The first tier is
    its default catalogue source; later tiers are its fail-over collections (Sentinel-1 GRD after RTC)."""
    tiers, index = [], {}
    for p, q in batched:
        k = (p.discovery.batch_key(q), _tier_key(p))
        if k in index:
            tiers[index[k]].append((p, q))
        else:
            index[k] = len(tiers); tiers.append([(p, q)])
    return tiers


def _readable(refs: List[AssetRef]) -> List[AssetRef]:
    return [a for a in refs if a.assets]


def _needs_fallback(refs: List[AssetRef], bbox, time) -> bool:
    """Do the scenes found so far leave the AOI uncovered: none at all, or a day on which their union covers
    less than FULL_COVER of it? Then every scene of the next collection is listed, else only those of other days."""
    aoi = box(*bbox)
    by_day = defaultdict(list)
    for a in _readable(refs):
        if a.datetime is not None and a.footprint is not None:
            by_day[a.datetime.date()].append(a.footprint)
    if not by_day:
        return True
    for fps in by_day.values():
        try:
            covered = unary_union(fps).intersection(aoi).area
        except Exception:  # noqa: BLE001 - an invalid footprint (a GEOS TopologyException)
            try:
                covered = unary_union([f.buffer(0) for f in fps]).intersection(aoi).area
            except Exception:  # noqa: BLE001 - beyond repair: search the next collection, as with no cover
                return True
        if covered < FULL_COVER * aoi.area:
            return True
    return False


def _merge_refs(refs: List[AssetRef]) -> List[AssetRef]:
    """One ref per (source, scene): plans sharing a collection list the same item with their own band maps (a
    Sentinel-1 HH-only item has no asset under the VV plan's map), so their assets are united; a ref no plan can
    read (no asset at all) is dropped."""
    merged: Dict[tuple, AssetRef] = {}
    for a in refs:
        k = (a.source_id, a.id)
        if k in merged:
            merged[k] = _dc.replace(merged[k], assets={**merged[k].assets, **a.assets})
        else:
            merged[k] = a
    return _readable(list(merged.values()))


def inventory(lat: float, lon: float, radius_m: float, *, time, modalities: Sequence[str],
              variant: Optional[str] = None, ctx=None, gsd: Optional[float] = None, size=None, crs="auto",
              limit: Optional[int] = None, seed_times: Sequence = ()) -> Dict[str, List[AssetRef]]:
    """Scenes of each modality over the square AOI of ``radius_m`` around ``(lat, lon)`` within ``time``.

    ``gsd`` / ``size`` / ``crs`` shape the AOI box exactly as they do for ``fetch``; pass the later fetch's values
    so it hits the cache this writes. ``limit`` is deprecated and ignored: a window search lists every scene.

    ``seed_times``: the ``time=`` of fetches to come over the same box without pinned scenes (a date, which a fetch
    widens to +/-1 day, or a narrower window). Each STAC plan's entry for those fetches is written from the window
    searched here (``StacDiscovery.seed_subwindows``), so they make no catalogue request. A time whose window
    reaches outside ``time`` is not seeded.
    """
    if time is None:
        raise InvalidRequest("inventory needs a time window: time=None ('latest') has no finite inventory")
    if limit is not None:
        warnings.warn("inventory(limit=...) is ignored: a window search lists every scene in the window",
                      DeprecationWarning, stacklevel=2)
    from ..core.context import default_context
    ctx = ctx or default_context()
    if getattr(ctx, "remote", False):          # a fetch server's client: the server lists, with this call's pauses
        return ctx.inventory(lat, lon, radius_m, time=time, modalities=list(modalities), variant=variant,
                             gsd=gsd, size=size, crs=crs, seed_times=list(seed_times), retry_waits=_retry_waits())
    out: Dict[str, List[AssetRef]] = {m: [] for m in modalities}          # batched (STAC) refs
    alone: Dict[str, List[AssetRef]] = {m: [] for m in modalities}        # refs of plans listed alone
    groups = defaultdict(list)                 # batch key -> [(modality, plan, query)]
    fallbacks = {}                             # modality -> (later tiers, bbox)
    seeded = []                                # (plan, query) whose window entry seeds ``seed_times``

    def query_for(plan, bbox):
        return DiscoveryQuery(bbox=bbox, time=time, max_cloud=None, require_coverage=plan.require_coverage)

    for m in modalities:
        spec = ctx.get_modality(m)
        v = variant if variant in (spec.variants or set()) else spec.default_variant
        plans = spec.sources_for(v)
        if not plans:
            continue
        # only the AOI box is needed here, so the pixel cap does not apply; it is built as fetch builds it (the grid
        # side is a whole number of pixels), so the same gsd/size/crs give the same box and the same window entry
        grid = resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=radius_m, time=time, gsd=gsd, size=size, crs=crs),
                                   spec.default_gsd, spec.default_size, max_pixels=None)
        bbox = grid_bbox_4326(grid)
        batched = []
        for p in plans:
            q = query_for(p, bbox)
            if p.discovery.batch_key(q) is not None:
                batched.append((p, q))
                if seed_times and hasattr(p.discovery, "seed_subwindows"):
                    seeded.append((p, q))
                continue
            try:
                alone[m] += _retry_transient(lambda p=p, q=q: p.discovery.inventory(q), f"{m}: {p.id}")
            except Exception as e:  # noqa: BLE001 - one source's failure must not sink the others
                if _retry_waits() and isinstance(e, (RateLimited, TransientNetwork)):
                    raise                            # waited out and still failing: the caller must not list less
                logger.warning(f"[inventory] {m}: {p.id} not listed: {e!r}")
        tiers = _plan_tiers(batched)
        if tiers:
            first = tiers[0]
            groups[first[0][0].discovery.batch_key(first[0][1])] += [(m, p, q) for p, q in first]
            if len(tiers) > 1:
                fallbacks[m] = (tiers[1:], bbox)
    for part in _run_all([lambda ms=ms: _inventory_group(ms) for ms in groups.values()]):
        for m, refs in part.items():
            out[m] += refs

    def fallback(m, rest, bbox):
        # Every later tier is searched. Where the earlier ones leave the AOI uncovered on some day (or list nothing),
        # all its scenes are added. Where they cover every day they list, only its scenes on days they
        # do not list are added: RTC can exist sparsely (Antarctic ice: one RTC day against hundreds of GRD days over
        # one box), and "covered on each RTC day" says nothing about the days RTC has no scene.
        found = list(out[m])
        for tier in rest:
            uncovered = _needs_fallback(found, bbox, time)
            more = _inventory_group([(m, p, q) for p, q in tier]).get(m, [])
            if not uncovered:
                have = {a.datetime.date() for a in found if a.datetime is not None}
                more = [a for a in more if a.datetime is not None and a.datetime.date() not in have]
            found += more
        return {m: found[len(out[m]):]}

    for part in _run_all([lambda m=m, r=rest, b=bbox: fallback(m, r, b) for m, (rest, b) in fallbacks.items()]):
        for m, refs in part.items():
            out[m] += refs
    for p, q in seeded:                        # plans whose window was not searched have no entry: skipped there
        n = p.discovery.seed_subwindows(q, seed_times)
        logger.debug(f"[inventory] {p.id}: {n} of {len(seed_times)} fetch entries seeded")
    return {m: _merge_refs(out[m] + alone[m]) for m in modalities}


def _run_all(jobs: List[Callable[[], dict]]) -> List[dict]:
    """Run independent jobs concurrently; their results in job order. Workers keep the caller's traffic class
    (``bind_context``), so a background inventory stays background."""
    if len(jobs) <= 1:
        return [j() for j in jobs]
    with ThreadPoolExecutor(min(MAX_PARALLEL, len(jobs)), thread_name_prefix="eodata-inventory") as ex:
        futures = [ex.submit(bind_context(j)) for j in jobs]
        return [f.result() for f in futures]


def _window_items(lead, collections, q0, fields, what) -> list:
    """``lead.window_items`` for one search, single-flighted: two modalities falling back to the same collection
    over the same box at once share one search (each then seeds its own entries from the items)."""
    run = lambda: lead.window_items(collections, q0.bbox, q0.time, what=what, fields=fields)  # noqa: E731
    flight = getattr(lead.net, "single_flight", None)
    if flight is None:
        return run()
    key = json.dumps(["inventory", lead.endpoint, list(collections), [round(v, 4) for v in q0.bbox],
                      _time_to_stac(q0.time), fields], default=str)
    return flight(key, run)


def _search_unit(members, collections) -> Dict[str, List[AssetRef]]:
    """One search unit: every item of ``collections`` (one search per collection unless they go in one), split
    per plan. A failing search is logged and its plans left out, as ``fetch`` would move past them.

    A merged search that fails is retried once per collection: an endpoint not declared
    ``multi_collection=False`` may refuse several collections in one search. When the merged search was
    refused (``Misconfigured``) and the retry works, the members' discoveries are marked so this context does
    not send it again; a transient failure leaves them as they were."""
    lead = members[0][1].discovery
    q0 = members[0][2]
    if hasattr(lead, "search_window_of"):         # quantized: the snapped box over whole months (stac.QUANT_DEG)
        sbbox, stime = lead.search_window_of(q0)
        q0 = _dc.replace(q0, bbox=sbbox, time=stime)
    fields = union_fields([p.discovery for _, p, _ in members])
    what = f"STAC inventory {lead.endpoint}"

    def per_collection():
        return [i for c in collections for i in _window_items(lead, (c,), q0, fields, what)]

    def search():
        if len(collections) > 1 and lead.multi_collection:
            try:
                return _window_items(lead, collections, q0, fields, what)
            except FailOverError as e:
                if _retry_waits() and isinstance(e, (RateLimited, TransientNetwork)):
                    raise                            # the whole search is repeated, not split
                logger.info(f"[inventory] {lead.endpoint}: merged search of {list(collections)} failed ({e!r}); "
                            "retrying one search per collection")
                items = per_collection()
                if isinstance(e, Misconfigured):
                    for _, p, _ in members:
                        p.discovery.multi_collection = False
                return items
        return per_collection()

    try:
        items = _retry_transient(search, f"{lead.endpoint} {list(collections)}")
    except FailOverError as e:
        if _retry_waits() and isinstance(e, (RateLimited, TransientNetwork)):
            raise                                    # waited out and still failing: never "not listed"
        logger.warning(f"[inventory] {lead.endpoint} {list(collections)} not listed: {e!r}")
        return {}
    logger.debug(f"[inventory] {lead.endpoint} {list(collections)}: {len(items)} items")
    out: Dict[str, List[AssetRef]] = defaultdict(list)
    for m, plan, query in members:
        try:
            out[m] += plan.discovery.seed_window(query, items)
        except FailOverError as e:              # one plan failing leaves the others listed
            logger.warning(f"[inventory] {m}: {plan.id} not listed: {e!r}")
    return out


def _inventory_group(members) -> Dict[str, List[AssetRef]]:
    """As few STAC searches as the endpoint allows for every plan on it: one over the union of collections, or,
    where the endpoint takes one collection per search, one per collection -- never one per plan, since plans
    sharing a collection (Sentinel-1 RTC-VV and RTC-HH) are split from the same items. Split, filter and
    cache per plan. Returns each modality's refs, in member order."""
    out: Dict[str, List[AssetRef]] = defaultdict(list)
    # cache hits first: a plan whose window is cached (by an earlier inventory or fetch) needs no request
    pending = []
    for m, plan, query in members:
        refs = plan.discovery.cached_window(query)
        if refs is not None:
            out[m] += refs
        else:
            pending.append((m, plan, query))
    if not pending:
        return out
    if pending[0][1].discovery.multi_collection:
        units = [(pending, sorted({c for _, p, _ in pending for c in p.discovery.collections}))]
    else:
        by_coll = defaultdict(list)
        for member in pending:
            by_coll[tuple(member[1].discovery.collections)].append(member)
        # a plan with several collections gets their items concatenated, as its own window entry holds them all
        units = [(sub, list(colls)) for colls, sub in by_coll.items()]
    for part in _run_all([lambda u=u: _search_unit(*u) for u in units]):
        for m, refs in part.items():
            out[m] += refs
    return out
