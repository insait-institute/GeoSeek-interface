"""The single public registry: modalities.

A *modality* is the unit a user calls. Sources are wired into modalities by
**direct import** (a modality lists the source factory functions it uses, in
priority order) — there is no source registry; sources are an internal concept.

Registration is declarative via :func:`raster_modality`, which both:

* registers a builder ``(FetcherContext) -> ModalitySpec`` (called lazily,
  so importing needs neither credentials nor network), and
* returns the **public callable** — the thin interface wrapper that turns
  ``(lat, lon, radius_m, ...)`` into an :class:`ImageRequest`, resolves the
  default context, and returns a PIL image.

Each modality module assigns that callable to a module-level name, which the
package re-exports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from loguru import logger

from .spec import ModalitySpec
from .types import ImageRequest, ResamplingMethod

# A source factory builds a SourcePlan for a context.
# ``core.spec`` imports nothing from here or from ``core.context``, so this is a
# plain import; only ``context`` has to be deferred (it imports this module).
SourceFactory = "Callable[[FetcherContext], object]"


@dataclass(frozen=True)
class ModalityEntry:
    name: str
    kind: str                      # "raster"
    builder: Callable              # (ctx) -> ModalitySpec
    call: Callable                 # public interface callable


MODALITIES_REGISTRY: Dict[str, ModalityEntry] = {}


def list_modalities(kind: Optional[str] = None) -> List[str]:
    return sorted(n for n, e in MODALITIES_REGISTRY.items() if kind is None or e.kind == kind)


def _source_id(factory: Callable) -> str:
    """``pc.sentinel2_l2a``-style label for a source factory."""
    mod = getattr(factory, "__module__", "?").rsplit(".", 1)[-1]
    fn = getattr(factory, "__name__", None) or repr(factory)
    return f"{mod}.{fn}"


def _build_sources(modality: str, factories: Sequence[Callable], ctx):
    """Build every source factory, surviving the ones that raise.

    A factory can fail for reasons that say nothing about the other sources —
    an optional dependency that isn't installed, a credential that isn't set.
    Letting that propagate would take down the whole modality *before* the
    pipeline's priority chain ever runs, which is precisely what the chain
    exists to avoid. So failures are collected and handed to the spec, which
    reports them in ``NoDataAvailable.reasons`` if nothing else serves.
    """
    built, errors = [], {}
    for factory in factories:
        try:
            built.append(factory(ctx))
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            sid = _source_id(factory)
            logger.warning(
                f"[{modality}] source '{sid}' failed to build, skipping: {exc!r}"
            )
            errors[sid] = exc
    return built, errors


def _stamp(ctx, attribution: Optional[bool]) -> bool:
    """Whether a plain-image return gets the credit line drawn on it.

    The call's ``attribution`` wins; ``None`` defers to the context default
    (``FetcherContext(attribution=...)``, off unless set). Off by default because
    the images feed a model, which must not read the credit off the pixels.
    """
    return bool(getattr(ctx, "attribution", False) if attribution is None else attribution)


# --------------------------------------------------------------------------- #
# Raster modalities
# --------------------------------------------------------------------------- #
def raster_modality(
    name: str,
    *,
    sources: Sequence[Callable],
    default_gsd: Optional[float] = None,
    default_size: Optional[int] = None,
    variants: Optional[set] = None,
    default_variant: Optional[str] = None,
) -> Callable:
    """Declare a raster modality; return its public callable.

    ``sources`` is a priority-ordered list of source factory functions
    ``(ctx) -> SourcePlan``. Variant routing uses each plan's own ``variants``
    (a flat list is enough; the pipeline filters per variant).
    """
    def builder(ctx) -> ModalitySpec:
        plans, build_errors = _build_sources(name, sources, ctx)
        return ModalitySpec(
            name=name,
            sources=plans,
            variants=variants or set(),
            default_variant=default_variant,
            default_gsd=default_gsd,
            default_size=default_size,
            build_errors=build_errors,
        )

    def call(lat, lon, radius_m, *, time=None, size=None, gsd=None, crs="auto",
             resampling=ResamplingMethod.BILINEAR, max_cloud=None,
             exact_grid=False, composite=True, scenes=None, variant=default_variant, ctx=None, result=False,
             attribution=None):
        # Every ImageRequest knob is reachable from here.
        from .context import default_context
        ctx = ctx or default_context()
        req = ImageRequest(lat=lat, lon=lon, radius_m=radius_m, time=time,
                           size=size, gsd=gsd, crs=crs, resampling=resampling,
                           max_cloud=max_cloud, exact_grid=exact_grid, composite=composite, scenes=scenes)
        res = ctx.fetch(name, req, variant=variant)
        if result:
            return res                  # .image stays clean; .attributed() on demand
        return res.attributed() if _stamp(ctx, attribution) else res.image

    call.__name__ = name
    call.__qualname__ = name
    MODALITIES_REGISTRY[name] = ModalityEntry(name, "raster", builder, call)
    return call
