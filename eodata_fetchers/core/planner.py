"""Cross-request batch planner: see what a batch will download before downloading it.

``ctx.plan(modality, requests)`` is a dry run for dataset generation. For each
request it does what ``fetch`` would do up to the pixel read: resolve the grid,
discover and rank scenes (metadata cache first), pick the scene, and work out
which block-cache cells the read needs. Reads of the same asset, band and
overview are grouped across requests, so overlapping AOIs are counted once.

The dry run is not free of network traffic: discovery (when not cached) and each
COG header open still go out, both small. No pixels are read.

:meth:`DownloadPlan.execute` then downloads each group's missing cells, merged
into as few padded reads as the cell layout allows. Cells close together share
one read; a scattered set is split so one read never spans mostly-unneeded
pixels (clusters at least half full). The reads run in parallel on a bounded
pool; the provider's ``<provider>:cog`` gate caps how many reach it at once.
Signed URLs (Planetary Computer) expire, so execute soon after planning, or plan
again.

Only sources whose reader plans its reads (``Reader.plannable``: the COG
readers) are planned, through the reader's ``plan_cells`` / ``missing`` /
``warm``. Tile sources are listed in ``DownloadPlan.unplanned`` with
the reason.

Each request is planned for the one scene ``fetch`` reads first. Two pipeline
paths go beyond that and are not planned, so the plan undercounts them:
``req.composite`` gap-filling from further scenes (a frame wider than a scene, or
at a swath edge), and the ``relax_cloud_if_all_fail`` retry. Those reads happen
at fetch time, as cache misses.
"""
from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from loguru import logger

from ..cache.block_cache import batch_window
from ..io.base import Reader, ReadGroup
from ..io.net import bind_context
from .errors import FailOverError, NoCoverage
from .geometry import resolve_target_grid
from .pipeline import select_scenes
from .spec import ModalitySpec, SourcePlan
from .types import AssetRef, ImageRequest, TargetGrid

Cell = Tuple[int, int]

# A merged read must be at least this full of cells we actually need.
MIN_CLUSTER_FILL = 0.5
# Concurrent reads in DownloadPlan.execute (the provider's cog gate caps them further).
MAX_PARALLEL_READS = 8


@dataclass
class CellGroup:
    """All cells a batch needs from one (asset, block-cache band, overview)."""

    plan_id: str
    read: ReadGroup                      # the reader's description of the read
    reader: Reader
    cells: Set[Cell] = field(default_factory=set)
    missing: Set[Cell] = field(default_factory=set)
    requests: Set[int] = field(default_factory=set)
    _clusters: Optional[tuple] = field(default=None, repr=False, compare=False)

    @property
    def asset(self) -> AssetRef:
        return self.read.asset

    @property
    def band(self) -> str:
        return self.read.band

    @property
    def decim(self) -> int:
        return self.read.decim

    @property
    def key(self) -> Tuple[str, str, int]:
        return (self.asset.id, self.band, self.decim)

    def read_bytes(self, cluster: Sequence[Cell]) -> int:
        """Uncompressed bytes of one merged read: the cluster's bounding box,
        clipped to the asset, as ``BlockCache`` fetches it, times the bands a
        cell holds. Cells inside the box that aren't missing are pulled too, so
        counting only the missing cells would understate it."""
        rg = self.read
        _, _, w, h = batch_window(cluster, rg.cell_px, rg.ov_size)
        return w * h * rg.count * np.dtype(rg.dtype).itemsize

    @property
    def est_bytes(self) -> int:
        return sum(self.read_bytes(cl) for cl in self.clusters())

    def clusters(self) -> List[List[Cell]]:
        """The merged reads for ``missing``; computed once per change of it."""
        snap = frozenset(self.missing)
        if self._clusters is None or self._clusters[0] != snap:
            self._clusters = (snap, cluster_cells(snap))
        return self._clusters[1]


@dataclass
class DownloadPlan:
    ctx: object
    n_requests: int
    groups: Dict[Tuple[str, str, int], CellGroup] = field(default_factory=dict)
    # (request index, reason) for requests that will not be fetched by execute().
    unplanned: List[Tuple[int, str]] = field(default_factory=list)

    # -- totals --------------------------------------------------------------- #
    @property
    def assets(self) -> Set[str]:
        return {g.asset.id for g in self.groups.values()}

    @property
    def cells_total(self) -> int:
        return sum(len(g.cells) for g in self.groups.values())

    @property
    def cells_missing(self) -> int:
        return sum(len(g.missing) for g in self.groups.values())

    @property
    def est_bytes(self) -> int:
        """Uncompressed upper bound; COG compression makes the real figure smaller."""
        return sum(g.est_bytes for g in self.groups.values())

    @property
    def reads(self) -> int:
        """Batched reads :meth:`execute` will issue."""
        return sum(len(g.clusters()) for g in self.groups.values())

    def summary(self) -> str:
        cached = self.cells_total - self.cells_missing
        lines = [
            f"{self.n_requests} request(s) -> {len(self.assets)} asset(s), "
            f"{len(self.groups)} band/overview group(s)",
            f"cells: {self.cells_total} needed, {cached} cached, {self.cells_missing} to fetch "
            f"in {self.reads} read(s), ~{self.est_bytes / 2**20:.1f} MiB uncompressed",
        ]
        for g in sorted(self.groups.values(), key=lambda g: -g.est_bytes):
            lines.append(
                f"  {g.plan_id} {g.asset.id} {g.band} 1/{g.decim}: "
                f"{len(g.missing)}/{len(g.cells)} cells missing, "
                f"{len(g.clusters())} read(s), ~{g.est_bytes / 2**20:.1f} MiB, "
                f"{len(g.requests)} request(s)")
        if self.unplanned:
            lines.append(f"unplanned: {len(self.unplanned)}")
            lines += [f"  #{i}: {why}" for i, why in self.unplanned]
        return "\n".join(lines)

    # -- execution ------------------------------------------------------------ #
    def execute(self, *, background: bool = False):
        """Download every missing cell. Returns stats, or a handle if ``background``.

        Failures are per read: one failed read is recorded in ``stats["errors"]``
        and the rest go on. ``background=True`` runs on the prefetch pool at
        background priority and returns a :class:`~.prefetch.PrefetchHandle`.
        """
        if background:
            from .prefetch import PrefetchHandle
            handle = PrefetchHandle()
            handle.futures.append(self.ctx.prefetcher.submit_background(self._execute))
            return handle
        return self._execute()

    def _execute(self) -> dict:
        stats: dict = {"reads": 0, "errors": []}
        lock = threading.Lock()

        def run(g: CellGroup, cluster):
            local: dict = {}

            def fetch(w):
                local["reads"] = local.get("reads", 0) + 1    # actual batched reads, after dedupe
                return g.read.fetch(w)

            try:
                g.reader.warm(dataclasses.replace(g.read, fetch=fetch), cluster, stats=local)
            except Exception as e:  # noqa: BLE001 - per read: one bad tile must not abort the batch
                logger.warning(f"plan read failed {g.key}: {e!r}")
                local.setdefault("errors", []).append((g.key, repr(e)))
            with lock:
                for k, v in local.items():
                    stats[k] = stats[k] + v if k in stats else v

        work = [(g, cl) for g in self.groups.values() for cl in g.clusters()]
        if len(work) <= 1:
            for w in work:
                run(*w)
            return stats
        # Workers keep the caller's traffic class: a background execute stays background.
        with ThreadPoolExecutor(min(MAX_PARALLEL_READS, len(work)), thread_name_prefix="eodata-plan") as ex:
            for f in [ex.submit(bind_context(run), *w) for w in work]:
                f.result()
        return stats


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #
def plan(ctx, modality: str, requests: Sequence[ImageRequest],
         variant: Optional[str] = None) -> DownloadPlan:
    spec: ModalitySpec = ctx.get_modality(modality)
    variant = variant or spec.default_variant
    out = DownloadPlan(ctx=ctx, n_requests=len(requests))
    for i, req in enumerate(requests):
        grid = resolve_target_grid(req, spec.default_gsd, spec.default_size)
        reasons = []
        for sp in spec.sources_for(variant):
            if not sp.reader.plannable:
                reasons.append(f"{sp.id}: {type(sp.reader).__name__} is not planned")
                continue
            try:
                if _plan_source(out, i, sp, req, grid):
                    reasons = None
                    break
            except FailOverError as e:
                reasons.append(f"{sp.id}: {e!r}")
        if reasons is not None:
            out.unplanned.append((i, "; ".join(reasons) or "no source"))
    return out


def _plan_source(out: DownloadPlan, i: int, sp: SourcePlan, req: ImageRequest,
                 grid: TargetGrid) -> bool:
    """Add request ``i``'s cells for source ``sp``; False if no scene covers it.

    Raises ``TooCloudy`` / ``NoScenesInWindow`` when no scene qualifies at all.
    """
    # The pipeline's own choice, so the plan warms the scene fetch() reads.
    for asset in select_scenes(sp, req, grid):
        bands = list(sp.bands) or list(asset.assets.keys())
        try:
            reads = sp.reader.plan_cells(asset, bands, grid, exact_grid=req.exact_grid)
        except NoCoverage:
            continue
        for rg in reads:
            _add(out, i, sp, rg)
        return True
    return False


def _add(out: DownloadPlan, i: int, sp: SourcePlan, rg: ReadGroup):
    key = (rg.asset.id, rg.band, rg.decim)
    g = out.groups.get(key)
    if g is None:
        g = out.groups[key] = CellGroup(plan_id=sp.id, read=rg, reader=sp.reader)
    new = set(rg.cells) - g.cells
    g.cells |= new
    g.missing |= set(sp.reader.missing(g.read, new))
    g.requests.add(i)


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #
def cluster_cells(cells, min_fill: float = MIN_CLUSTER_FILL) -> List[List[Cell]]:
    """Split ``cells`` into groups whose bounding boxes are at least ``min_fill`` full.

    Each group becomes one read over its bounding box. Splits at the widest gap
    along the longer axis, else at the median, so neighbouring cells stay together.
    """
    cells = sorted(set(cells))
    if not cells:
        return []
    out: List[List[Cell]] = []
    stack = [cells]
    while stack:
        cs = stack.pop()
        xs = [c[0] for c in cs]
        ys = [c[1] for c in cs]
        area = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
        if len(cs) == 1 or len(cs) / area >= min_fill:
            out.append(sorted(cs))
            continue
        axis = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
        vals = sorted({c[axis] for c in cs})
        gaps = [(vals[k + 1] - vals[k], vals[k]) for k in range(len(vals) - 1)]
        gap, at = max(gaps)
        if gap <= 1:                     # contiguous span, sparse inside: median cut
            at = vals[(len(vals) - 1) // 2]
        lo = [c for c in cs if c[axis] <= at]
        hi = [c for c in cs if c[axis] > at]
        if not lo or not hi:             # cannot split further
            out.append(sorted(cs))
            continue
        stack += [hi, lo]
    out.sort()
    return out
