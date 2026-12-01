"""The builder: stitch discovery -> read -> transform per source, with fail-over.

``fetch`` resolves the target grid once, then walks the modality's sources in
priority order. Each source's fail-over error is recorded; if all fail, a
:class:`NoDataAvailable` carrying the per-source reasons is raised.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger
from PIL import Image

from shapely.geometry import box as _box

from ..discovery.base import DiscoveryQuery, coverage_share, rank_best_scene, scene_cloud, strategy_for
from ..discovery.stac import StacDiscovery
from ..transforms.base import (
    RasterStack,
    TransformContext,
    validate_transform_order,
)
from .errors import (
    NoCoverage,
    FailOverError,
    NoDataAvailable,
    NoScenesInWindow,
    RateLimited,
    RequestTooLarge,
    TerminalError,
    TooCloudy,
)
from .geometry import grid_bbox_4326, ground_gsd, resolve_target_grid  # noqa: F401 - grid_bbox_4326 re-exported
from .spec import ModalitySpec, SourcePlan
from .types import FetchResult, ImageRequest, Provenance, TargetGrid

# Sentinel for "caller didn't specify", distinct from an explicit None (which
# means "accept any cloud cover").
_UNSET = object()


def stack_to_pil(stack: RasterStack) -> Image.Image:
    """Convert a post-colorize stack to a PIL RGB image.

    Accepts either R/G/B uint8 bands or a single band (replicated). Values are
    assumed already scaled to 0..255 by the colorize transform.
    """
    names = stack.band_names()
    if all(c in stack.bands for c in ("R", "G", "B")):
        chans = [stack.bands[c] for c in ("R", "G", "B")]
    elif len(names) == 1:
        chans = [stack.bands[names[0]]] * 3
    elif len(names) >= 3:
        chans = [stack.bands[n] for n in names[:3]]
    else:
        raise ValueError(f"cannot form RGB from bands {names}")
    arr = np.stack([np.clip(c, 0, 255).astype(np.uint8) for c in chans], axis=-1)
    return Image.fromarray(arr, mode="RGB")


def _own_pinned(plan: SourcePlan, req: ImageRequest) -> list:
    """The pinned scenes (``req.scenes``) this plan can read."""
    # a scene belongs to the plan that discovered it: plans sharing one discovery (Sentinel-1's polarisation
    # variants) share its source_id, which differs from the plan id
    own = {plan.id, getattr(plan.discovery, "source_id", None)}
    assets = [a for a in req.scenes if a.source_id in own]
    # ... and only a scene that carries this plan's bands: an inventory lists a Sentinel-1 HH-only item once,
    # with no VV asset, so the VV plan fails over to the HH plan instead of failing on the missing band
    disc = plan.discovery
    if isinstance(disc, StacDiscovery) and disc.asset_map:
        assets = [a for a in assets if all(b in a.assets for b in plan.bands)]
    return assets


def _candidates(plan: SourcePlan, assets: list, max_cloud, strategy: str, bbox) -> list:
    """Scenes in the order the pipeline tries them. Shared with the batch planner,
    so a plan warms the scene ``fetch`` will read.

    Raises ``TooCloudy`` / ``NoScenesInWindow`` when none qualify.
    """
    ranked = rank_best_scene(assets, max_cloud=max_cloud, strategy=strategy)
    aoi = _box(*bbox)
    if plan.rank_by_coverage and ranked:
        # Stable: equal-coverage scenes keep rank_best_scene's order, so recency still breaks ties.
        ranked.sort(key=lambda a: -coverage_share(a.footprint, aoi))
    if not ranked:
        if assets and max_cloud is not None:
            raise TooCloudy(
                f"{plan.id}: {len(assets)} scene(s) in window, all above "
                f"max_cloud={max_cloud}"
            )
        raise NoScenesInWindow(f"{plan.id}: no scenes for query")
    # A scene whose footprint misses the AOI cannot serve it (pinned lists and wide inventories contain such
    # scenes); drop them up front.
    touching = [a for a in ranked if a.footprint is None or a.footprint.intersects(aoi)]
    return touching or ranked


def select_scenes(plan: SourcePlan, req: ImageRequest, grid: TargetGrid,
                  *, max_cloud: Optional[float] = _UNSET) -> list:
    """The scenes ``plan`` would try for ``req`` on ``grid``, best first: the pinned ones
    (``req.scenes``) or a discovery over the grid's box, then :func:`_candidates`.

    Shared by the pipeline, the batch planner and prefetch, so each picks the scene
    ``fetch`` reads and discovers with the same query (the same cache entry).
    ``max_cloud`` as in :func:`_run_source`. Raises ``TooCloudy`` /
    ``NoScenesInWindow`` when none qualify.
    """
    if max_cloud is _UNSET:
        max_cloud = req.max_cloud if req.max_cloud is not None else plan.max_cloud
    bbox = grid_bbox_4326(grid)
    if req.scenes is not None:
        # Pinned: the caller already knows the scenes (inventory()); no discovery request at all.
        assets = _own_pinned(plan, req)
        if not assets:
            raise NoScenesInWindow(f"{plan.id}: none of the {len(req.scenes)} pinned scenes belong to this source")
    else:
        assets = plan.discovery.discover(DiscoveryQuery(
            bbox=bbox,
            time=req.time,
            max_cloud=max_cloud,
            require_coverage=plan.require_coverage,
        ))
    return _candidates(plan, assets, max_cloud, strategy_for(req.time), bbox)


def _add_credit(prov: Provenance, asset) -> None:
    """Fold a scene's own credit (``props["credit"]``, e.g. the imagery provider
    behind a basemap tile) into the result's attribution, once."""
    credit = asset.props.get("credit")
    if credit and credit not in prov.attribution:
        prov.attribution = f"{prov.attribution} · {credit}" if prov.attribution else credit


def _add_scene(prov: Provenance, asset, share: float) -> None:
    """Record a served scene: id, credit, date, and its cloud figure and pixel
    share (both index-aligned with ``asset_ids``)."""
    prov.asset_ids.append(asset.id)
    _add_credit(prov, asset)
    if asset.datetime is not None:
        prov.datetimes.append(asset.datetime)
    prov.scene_cloud.append(scene_cloud(asset))
    prov.scene_shares.append(share)


def _weighted_cloud(prov: Provenance) -> Optional[float]:
    """Cloud cover of the served frame: each scene's figure weighted by the
    pixels it supplied. Scenes without a figure are left out of the mean, and
    when they supplied more than half the frame's valid pixels the frame's cloud
    is unknown (None) rather than a minority scene's figure; with no pixel
    weights at all (nothing valid), the first known figure."""
    known = [(c, s) for c, s in zip(prov.scene_cloud, prov.scene_shares) if c is not None]
    if not known:
        return None
    w = sum(s for _, s in known)
    total = sum(prov.scene_shares)
    if total > 0 and w / total < 0.5:
        return None
    if w <= 0:
        return known[0][0]
    return round(sum(c * s for c, s in known) / w, 2)


MAX_COMPOSITE_SCENES = 64      # scenes read for one frame at most (a 600 km frame of 100 km tiles is ~40)


def _stack_valid(stack: RasterStack):
    """AND of the per-band validity masks, or None when the stack carries none."""
    m = None
    for mk in stack.masks.values():
        m = mk if m is None else (m & mk)
    return m


def _render_scene(plan: SourcePlan, asset, grid: TargetGrid, req: ImageRequest, prov: Provenance,
                  *, exact_grid: bool):
    """Read one scene onto ``grid`` and run the plan's transforms.

    Returns ``(rgb uint8 array (H, W, 3), valid mask (H, W), inside mask (H, W), final stack)``. The validity
    mask is the last one the chain carried (the reader's nodata, warped; colorize drops masks); a chain that
    never carried one is taken as fully valid. ``inside`` is the reader's scene footprint when it reports one,
    else ``valid`` (every missing pixel is outside the scene).
    """
    bands = list(plan.bands) or list(asset.assets.keys())
    stack = plan.reader.read(asset, bands, grid, prov, exact_grid=exact_grid)
    footprint = stack.footprint
    valid = _stack_valid(stack)
    ctx = TransformContext(
        target_grid=grid, provenance=prov, resampling=req.resampling.value,
        options={"scene_props": dict(asset.props), "asset_id": asset.id},
    )
    for t in plan.transforms:
        stack = t.apply(stack, ctx)
        m = _stack_valid(stack)
        if m is not None:
            valid = m
    arr = np.asarray(stack_to_pil(stack))
    if valid is None or valid.shape != arr.shape[:2]:
        # No mask anywhere in the chain: the reader declared no nodata, so every pixel is real data.
        # (A black pixel is not a missing pixel.)
        valid = np.ones(arr.shape[:2], dtype=bool)
    inside = valid if footprint is None or footprint.shape != valid.shape else (footprint | valid)
    return arr, valid, inside, stack


def _run_source(
    plan: SourcePlan, req: ImageRequest, grid: TargetGrid, variant: Optional[str],
    *, max_cloud: Optional[float] = _UNSET,
) -> FetchResult:
    """Run one source end to end.

    ``max_cloud`` overrides the plan's threshold (``None`` = accept any cloud);
    left unset it resolves to the request's override, then the plan's default.
    """
    validate_transform_order(plan.transforms)
    if max_cloud is _UNSET:
        max_cloud = req.max_cloud if req.max_cloud is not None else plan.max_cloud
    prov = Provenance(
        source_id=plan.id,
        quality_tier=plan.quality,
        crs=grid.crs,
        actual_gsd=ground_gsd(grid),
        attribution=plan.attribution,
    )
    if plan.degraded_warning:
        prov.warnings.append(plan.degraded_warning)
    prov.cache["exact_grid"] = req.exact_grid

    prov.scene_selection = strategy_for(req.time) + ("+pinned" if req.scenes is not None else "")
    # If the best scene still raises NoCoverage, go on to the next.
    assets = select_scenes(plan, req, grid, max_cloud=max_cloud)
    arr = valid = inside = stack = None
    for k, best in enumerate(assets):
        try:
            arr, valid, inside, stack = _render_scene(plan, best, grid, req, prov, exact_grid=req.exact_grid)
            break
        except NoCoverage as exc:
            if k == len(assets) - 1:
                raise
            logger.debug(f"[{plan.id}] {best.id} does not cover the AOI ({exc}); trying the next scene")
    assets = assets[k:]
    _add_scene(prov, best, float(valid.mean()))
    # Report the grid the pixels actually landed on (snap may shift by <½ px).
    sh, sw = stack.shape
    final_grid = TargetGrid(crs=stack.crs, transform=stack.transform, width=sw, height=sh)

    # Composite: a frame wider than a scene (or one at a swath edge) is not served
    # by one scene. Fill what the best scene left empty from the next ranked scenes,
    # each read onto the SAME final grid, first-valid per pixel, until every pixel
    # lies inside a rendered scene. Only the frame outside the best scene drives
    # this: holes inside it (NaN on steep slopes, radar shadow) recur in the next
    # scenes of the same geometry.
    filled, reached = valid, inside
    if req.composite and not reached.all() and len(assets) > 1:
        aoi = _box(*grid_bbox_4326(final_grid))
        out, filled, reached = arr.copy(), valid.copy(), inside.copy()
        for a in assets[1:MAX_COMPOSITE_SCENES]:
            if a.footprint is not None and not a.footprint.intersects(aoi):
                continue
            try:
                arr2, valid2, inside2, _ = _render_scene(plan, a, final_grid, req, prov, exact_grid=True)
            except (RequestTooLarge, RateLimited) as exc:
                # A spending cap: every further scene would hit it too. Serve what is filled.
                prov.warnings.append(f"composite: stopped before scene {a.id} ({type(exc).__name__}: {exc})")
                break
            except Exception as exc:  # noqa: BLE001 - one bad tile must not sink the mosaic
                prov.warnings.append(f"composite: scene {a.id} skipped ({type(exc).__name__}: {exc})")
                continue
            take = valid2 & ~filled
            if take.any():
                out[take] = arr2[take]
                filled |= take
                _add_scene(prov, a, float(take.mean()))
            reached |= inside2
            if reached.all():
                break
        arr = out
        if len(prov.asset_ids) > 1:
            prov.scene_selection += "+composite"
            prov.cache["composite_scenes"] = len(prov.asset_ids)
    if not filled.all():
        prov.cache["nodata_share"] = round(1.0 - float(filled.mean()), 4)
    if req.composite and not reached.all():
        prov.warnings.append(f"{1.0 - float(reached.mean()):.1%} of the frame is outside every scene served")
    image = Image.fromarray(arr, mode="RGB")
    prov.cloud_fraction = _weighted_cloud(prov)
    prov.crs = stack.crs
    # Ground metres, so a WebMercator target doesn't report inflated resolution.
    prov.actual_gsd = ground_gsd(final_grid)
    if prov.source_gsd and prov.actual_gsd < prov.source_gsd * 0.9:
        prov.warnings.append(
            f"upsampled: output {prov.actual_gsd:.3g} m/px from source "
            f"{prov.source_gsd:.3g} m/px (no finer data available)"
        )
    return FetchResult(image=image, grid=final_grid, provenance=prov)


def fetch(
    spec: ModalitySpec,
    req: ImageRequest,
    variant: Optional[str] = None,
) -> FetchResult:
    """Fetch ``req`` for ``spec``, trying sources in priority order."""
    variant = variant or spec.default_variant
    grid = resolve_target_grid(req, spec.default_gsd, spec.default_size)

    # Sources that never made it out of their factory still owe an explanation.
    reasons: dict = dict(spec.build_errors)
    plans = spec.sources_for(variant)
    if not plans:
        raise NoDataAvailable(
            f"no source in '{spec.name}' serves variant '{variant}'", reasons
        )

    for plan in plans:
        try:
            return _run_source(plan, req, grid, variant)
        except TerminalError:
            raise                       # bad AOI/grid: no other source can help
        except FailOverError as exc:
            logger.info(f"[{spec.name}] source '{plan.id}' failed over: {exc!r}")
            reasons[plan.id] = exc
            continue
        except Exception as exc:  # noqa: BLE001
            # A source that blows up in an unforeseen way is still just one
            # source. Record it (NoDataAvailable will surface it) and carry on,
            # rather than letting it escape and kill the whole request.
            logger.opt(exception=True).warning(
                f"[{spec.name}] source '{plan.id}' raised an unexpected "
                f"{type(exc).__name__}; treating as fail-over"
            )
            reasons[plan.id] = exc
            continue

    relaxed = _retry_without_cloud_filter(spec, req, grid, variant, plans, reasons)
    if relaxed is not None:
        return relaxed

    raise NoDataAvailable(f"all sources failed for modality '{spec.name}'", reasons)


def _retry_without_cloud_filter(spec, req, grid, variant, plans, reasons):
    """Second pass over the sources that only failed because of cloud cover.

    Persistently cloudy regions would otherwise be unservable: every scene is
    rejected and the caller gets ``NoDataAvailable`` even though imagery of the
    right place and time exists. Skipped when the caller pinned ``max_cloud``
    themselves — that is an explicit instruction, not a default to work around.
    """
    if not spec.relax_cloud_if_all_fail or req.max_cloud is not None:
        return None
    for plan in plans:
        if plan.max_cloud is None:
            continue
        if not isinstance(reasons.get(plan.id), TooCloudy):
            continue
        try:
            result = _run_source(plan, req, grid, variant, max_cloud=None)
        except FailOverError as exc:
            logger.info(f"[{spec.name}] relaxed retry of '{plan.id}' failed: {exc!r}")
            continue
        result.provenance.warnings.append(
            f"cloud threshold ({plan.max_cloud}%) relaxed: every scene in the "
            f"window exceeded it; served cloud_cover (pixel-weighted)="
            f"{result.provenance.cloud_fraction}"
        )
        logger.info(f"[{spec.name}] served '{plan.id}' with the cloud filter relaxed")
        return result
    return None
