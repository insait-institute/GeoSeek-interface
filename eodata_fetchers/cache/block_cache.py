"""Native-grid block cache — the core compute/resampling/requests tradeoff.

Raw source pixels are cached in the *asset's own CRS*, quantized into fixed
square cells aligned to the asset pixel grid at a chosen overview level. A read
for an arbitrary pixel window:

1. computes the set of cells covering the window,
2. issues **one** batched rectangular read spanning all *missing* cells,
3. splits that read into cells and stores them,
4. assembles the requested window from cells (cached + freshly fetched).

Warping to the target grid happens downstream (serve time) and is deliberately
not cached, so a request costs exactly one resampling and nearby/overlapping
AOIs at the same overview reuse cells.

**Gaps are filled with the band's nodata, not zero.** A window may legitimately
extend past the asset (AOI padding, or an AOI straddling the scene edge). Cells
outside the asset are never fetched, and cells clipped by ``asset_size`` are
stored short, so ``_assemble`` has to synthesize those pixels. Filling them with
``0`` would make them indistinguishable from real data to the caller's
``arr != nodata`` validity test, so callers pass ``fill=<band nodata>``.

**Concurrent reads of one cell are fetched once** (per process). A read claims
the missing cells nobody else is fetching, fetches those in its one batched
read, then waits for the cells another thread was already fetching and takes
them from the store. Waiting only after its own fetch means no thread waits
while holding an unfinished claim, so no thread can deadlock. If the other
thread fails, its waiters claim those cells again, so one of them refetches.
Waits are bounded (``BlockCachePolicy.inflight_wait_s``, and the much shorter
``background_wait_s`` for a foreground read on a background claim): past
that, the waiter reads the cell itself, so prefetch never stalls the foreground.
"""
from __future__ import annotations

import io as _io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Mapping, Optional, Tuple

import numpy as np
from loguru import logger

from ..core.errors import Misconfigured
from ..core.threads import pool
from ..core.types import provider_of
from ..io.net import is_background
from .store import CacheStore

# A pixel window: (col_off, row_off, width, height) in overview pixel space.
Window = Tuple[int, int, int, int]
# A reader fetches a window and returns an array shaped (height, width) or
# (bands, height, width); the cache treats the leading dims opaquely.
FetchFn = Callable[[Window], np.ndarray]

# A cell whose fetch keeps failing in other threads is fetched by us after this
# many rounds of claiming and waiting.
_MAX_CLAIM_ROUNDS = 3


@dataclass(frozen=True)
class BlockCachePolicy:
    cell_px: int = 2048
    align: str = "fixed_cell_grid"   # cells aligned to asset pixel (0,0)
    # Per-source cell sizes, tried most specific first:
    # "<source_id>@<overview>", "<source_id>", "<provider>@<overview>", "<provider>"
    # (the asset's provider; by default its source id's prefix),
    # e.g. {"pc": 1024, "pc.sentinel-2-l2a@1": 512}. Cell keys carry the size,
    # so changing it starts fresh cells and never mixes sizes.
    overrides: Mapping[str, int] = field(default_factory=dict)
    # How long a read waits for a cell another thread is fetching before it
    # reads the cell itself. A foreground read gives a background prefetch
    # only a moment: that thread may be queued behind the background rate.
    background_wait_s: float = 5.0
    inflight_wait_s: float = 120.0

    def cell_px_for(self, source_id: str = "", overview: int = 1,
                    provider: Optional[str] = None) -> int:
        if not self.overrides or not source_id:
            return self.cell_px
        provider = provider or provider_of(source_id)
        for key in (f"{source_id}@{overview}", source_id,
                    f"{provider}@{overview}", provider):
            if key in self.overrides:
                return int(self.overrides[key])
        return self.cell_px


def cells_for_window(win: Window, cell: int) -> List[Tuple[int, int]]:
    col_off, row_off, width, height = win
    cx0 = col_off // cell
    cy0 = row_off // cell
    cx1 = (col_off + width - 1) // cell
    cy1 = (row_off + height - 1) // cell
    return [(cx, cy) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1)]


def batch_window(cells, cell: int, asset_size=None) -> Window:
    """The one read that fetches ``cells``: their bounding box, clipped to the asset.

    The planner's byte estimate and the trace replay use this too, so their
    numbers match what the cache downloads. ``asset_size`` is ``(width,
    height)``; ``None`` (or a ``None`` side) means unclipped.
    """
    cx0 = min(c[0] for c in cells)
    cy0 = min(c[1] for c in cells)
    col, row = cx0 * cell, cy0 * cell
    width = (max(c[0] for c in cells) - cx0 + 1) * cell
    height = (max(c[1] for c in cells) - cy0 + 1) * cell
    aw, ah = asset_size if asset_size is not None else (None, None)
    if aw is not None:
        width = min(width, max(0, aw - col))
    if ah is not None:
        height = min(height, max(0, ah - row))
    return col, row, width, height


def _fill_value(dtype: np.dtype, fill: Optional[float]):
    """Coerce ``fill`` into something storable in ``dtype``; ``0`` if it isn't.

    A float sentinel (``nan``, ``-32768.0``) is used as-is for float bands. For
    integer bands it is only used when it round-trips exactly and fits the
    range, so a mismatched sentinel can never silently wrap into a plausible
    pixel value.
    """
    if fill is None:
        return 0
    if np.issubdtype(dtype, np.floating):
        return fill
    if not np.isfinite(fill) or not np.issubdtype(dtype, np.integer):
        return 0
    info = np.iinfo(dtype)
    if fill != int(fill) or not (info.min <= fill <= info.max):
        return 0
    return int(fill)


# Cells are stored as an ``.npy`` payload compressed with Blosc (zstd, byte
# shuffle), behind an 8-byte magic. Measured on 960 cells that are largely
# nodata: 4.9x smaller than raw ``.npy`` at ~580 MiB/s per core -- shuffle lines
# up the high bytes of 12-bit reflectance. On 250 cells of mostly valid pixels
# it is 2.2x (uint16 2.7x, uint8 1.7x, float32 1.4x), decoding at ~1 GiB/s per
# core. Lossless. A blob without the magic is raw ``.npy`` and is
# read as such.
# The store wraps either payload in its own header (``store._MAGIC``).
_BLOSC_MAGIC = b"EOBLZ1\n\x00"
# Blosc cannot take a buffer of 2 GiB or more; such a cell stays raw ``.npy``.
_BLOSC_MAX_BYTES = 2**31 - 2**20


_CODEC = None


def _blosc():
    global _CODEC
    if _CODEC is None:
        try:
            from numcodecs import Blosc
        except ImportError as exc:  # pragma: no cover - environment problem
            raise ImportError(
                "eodata_fetchers' block cache needs numcodecs (pip install numcodecs)"
            ) from exc
        _CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)
    return _CODEC


def compress_npy(npy: bytes) -> bytes:
    """Compress a serialized ``.npy`` payload; returns it unchanged if it can't be."""
    if len(npy) >= _BLOSC_MAX_BYTES:
        return npy
    # Shuffle needs the element width. The .npy header is padded to a multiple
    # of 64 bytes, so the whole payload divides by any itemsize up to 8.
    itemsize = _npy_itemsize(npy)
    typesize = itemsize if itemsize in (1, 2, 4, 8) and len(npy) % itemsize == 0 else 1
    return _BLOSC_MAGIC + _blosc().encode(np.frombuffer(npy, dtype=f"u{typesize}"))


def _npy_itemsize(npy: bytes) -> int:
    buf = _io.BytesIO(npy)
    major, _minor = np.lib.format.read_magic(buf)
    read_header = (np.lib.format.read_array_header_1_0 if major == 1
                   else np.lib.format.read_array_header_2_0)
    _shape, _fortran, dtype = read_header(buf)
    return dtype.itemsize


def decompress_npy(data: bytes) -> bytes:
    """The raw ``.npy`` payload of a blob in either format."""
    if data[:len(_BLOSC_MAGIC)] == _BLOSC_MAGIC:
        return bytes(_blosc().decode(data[len(_BLOSC_MAGIC):]))
    return data


def is_compressed(data: bytes) -> bool:
    return data[:len(_BLOSC_MAGIC)] == _BLOSC_MAGIC


def _serialize(arr: np.ndarray) -> bytes:
    buf = _io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return compress_npy(buf.getvalue())


def _deserialize(data: bytes) -> np.ndarray:
    """A cell's array. A Blosc cell is decoded straight into one buffer the
    array then views, rather than into bytes that ``np.load`` copies again."""
    if not is_compressed(data):
        return np.load(_io.BytesIO(data), allow_pickle=False)
    from numcodecs.blosc import cbuffer_sizes

    payload = memoryview(data)[len(_BLOSC_MAGIC):]
    raw = np.empty(cbuffer_sizes(payload)[0], dtype=np.uint8)
    _blosc().decode(payload, out=raw)
    return _npy_view(raw)


def _npy_view(raw: np.ndarray) -> np.ndarray:
    """The array a ``.npy`` payload in ``raw`` holds, as a view of ``raw``."""
    major = int(raw[6])
    # Header length: 2 bytes little-endian in format 1.x, 4 in 2.x and 3.x.
    start = 10 if major == 1 else 12
    hlen = int.from_bytes(raw[8:start].tobytes(), "little")
    head = _io.BytesIO(raw[:start + hlen].tobytes())
    np.lib.format.read_magic(head)
    read_header = (np.lib.format.read_array_header_1_0 if major == 1
                   else np.lib.format.read_array_header_2_0)
    shape, fortran, dtype = read_header(head)
    if dtype.hasobject:
        raise ValueError("object arrays are not cache cells")
    count = int(np.prod(shape, dtype=np.int64))
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=start + hlen)
    return arr.reshape(shape, order="F" if fortran else "C")


@dataclass(frozen=True)
class _Scope:
    """One (asset, band, overview) and the cell size used for it."""
    asset_id: str
    band: str
    overview: int
    cell: int

    def key(self, cx: int, cy: int) -> str:
        return f"{self.asset_id}|{self.band}|ov{self.overview}|{cx}|{cy}|c{self.cell}"


class BlockCache:
    def __init__(self, store: CacheStore, policy: BlockCachePolicy = BlockCachePolicy(),
                 trace_path: Optional[os.PathLike | str] = None):
        self.store = store
        self.policy = policy
        # cell key -> Event set when the thread fetching that cell is done.
        self._inflight: dict = {}
        self._inflight_lock = threading.Lock()
        # Opt-in access trace (JSONL, one line per read_window).
        trace = trace_path or os.environ.get("EODATA_TRACE")
        self._trace = _Trace(trace) if trace else None

    def _scope(self, asset_id: str, band: str, overview: int, source_id: str = "",
               provider: Optional[str] = None) -> _Scope:
        return _Scope(asset_id, band, overview, self.policy.cell_px_for(source_id, overview, provider))

    def cell_px_for(self, source_id: str = "", overview: int = 1,
                    provider: Optional[str] = None) -> int:
        return self.policy.cell_px_for(source_id, overview, provider)

    def read_window(
        self,
        asset_id: str,
        band: str,
        overview: int,
        window: Window,
        fetch_fn: FetchFn,
        asset_size: Optional[Tuple[int, int]] = None,
        stats: Optional[dict] = None,
        fill: Optional[float] = None,
        source_id: str = "",
        provider: Optional[str] = None,
    ) -> np.ndarray:
        """Return pixels for ``window``, using and populating the cache.

        ``asset_size`` (width, height) at this overview, if given, clamps cells
        at the asset's edge so partial edge cells are handled correctly.
        ``fill`` is the value for pixels the asset does not cover (pass the
        band's nodata; ``None`` means zero-fill). ``stats`` (optional dict) is
        updated with ``hits``/``misses``/``bytes_fetched`` counters for
        provenance. ``source_id`` / ``provider`` select the cell size
        (``policy.overrides``).
        """
        if window[2] <= 0 or window[3] <= 0:
            raise Misconfigured(f"degenerate read window {window!r}")
        sc = self._scope(asset_id, band, overview, source_id, provider)
        cells = cells_for_window(window, sc.cell)

        def load(c):
            data = self.store.get("block", sc.key(*c))
            return None if data is None else _deserialize(data)

        # Cached cells load in parallel: reading and decompressing release the
        # GIL, and on a shared (network) blob root each cell is a file read.
        loaded = (pool("cells").map(load, cells) if len(cells) > 1 else map(load, cells))
        cached: dict = {}
        missing: List[Tuple[int, int]] = []
        for c, arr in zip(cells, loaded):
            if arr is None:
                missing.append(c)
            else:
                cached[c] = arr

        st: dict = {}
        self._obtain(sc, missing, fetch_fn, asset_size, cached, st,
                     already_hit=len(cells) - len(missing))
        out = self._assemble(window, cells, cached, sc.cell, fill)
        if stats is not None:
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
        if self._trace is not None:
            self._trace.write(source_id=source_id, provider=provider or provider_of(source_id),
                              asset_id=asset_id, band=band,
                              overview=overview, window=list(window),
                              asset_size=list(asset_size) if asset_size else None,
                              cell_px=sc.cell,
                              px_bytes=int(out.dtype.itemsize * np.prod(out.shape[:-2], dtype=int)),
                              **{k: st.get(k, 0) for k in ("hits", "misses", "bytes_fetched")})
        return out

    def _obtain(self, sc: _Scope, missing, fetch_fn, asset_size, cached, stats,
                already_hit=0) -> None:
        """Get ``missing`` cells into ``cached`` (and the store), fetching each once."""
        fg = not is_background()
        hit = fetched = deduped = 0
        pending = list(missing)
        for round_ in range(_MAX_CLAIM_ROUNDS):
            mine, theirs = self._claim(sc, pending)
            pending = []

            # One batched read over the bounding box of the cells we claimed.
            # Re-check the store first: the last holder may have finished a cell
            # between our first look and the claim.
            if mine:
                try:
                    todo = []
                    for c in mine:
                        data = self.store.get("block", sc.key(*c))
                        if data is None:
                            todo.append(c)
                        else:
                            cached[c] = _deserialize(data)
                            hit += 1
                    if todo:
                        self._fetch_and_store_cells(sc, todo, fetch_fn, asset_size,
                                                    cached, stats)
                        fetched += len(todo)
                finally:
                    self._release(sc, mine)

            # Cells another thread is fetching: wait, then read them from the store.
            # A foreground read waits only briefly on a background claim: that
            # thread may be queued behind the background rate limit.
            overdue: List[Tuple[int, int]] = []
            for c, (ev, their_bg) in theirs:
                limit = (self.policy.background_wait_s if fg and their_bg
                         else self.policy.inflight_wait_s)
                if not ev.wait(limit):
                    overdue.append(c)
                    continue
                data = self.store.get("block", sc.key(*c))
                if data is None:
                    pending.append(c)    # that fetch failed: claim it again
                else:
                    cached[c] = _deserialize(data)
                    deduped += 1
            if round_ == _MAX_CLAIM_ROUNDS - 1:
                overdue += pending
                pending = []
            # Still in someone else's hands: read them ourselves, unclaimed.
            if overdue:
                self._fetch_and_store_cells(sc, overdue, fetch_fn, asset_size, cached, stats)
                fetched += len(overdue)
            if not pending:
                break

        if stats is not None:
            stats["hits"] = stats.get("hits", 0) + already_hit + hit + deduped
            stats["misses"] = stats.get("misses", 0) + fetched
            if deduped:
                stats["deduped"] = stats.get("deduped", 0) + deduped

    def _claim(self, sc: _Scope, cells):
        """Split ``cells`` into those we now fetch and ``(cell, (event, bg))`` in flight."""
        mine: List[Tuple[int, int]] = []
        theirs: list = []
        bg = is_background()
        with self._inflight_lock:
            for c in cells:
                key = sc.key(*c)
                held = self._inflight.get(key)
                if held is None:
                    self._inflight[key] = (threading.Event(), bg)
                    mine.append(c)
                else:
                    theirs.append((c, held))
        return mine, theirs

    def _release(self, sc: _Scope, cells) -> None:
        with self._inflight_lock:
            held = [self._inflight.pop(sc.key(*c), None) for c in cells]
        for h in held:
            if h is not None:
                h[0].set()

    def missing_cells(self, asset_id: str, band: str, overview: int, cells,
                      source_id: str = "", provider: Optional[str] = None) -> List[Tuple[int, int]]:
        """The ``cells`` not in the store (no payload is read)."""
        sc = self._scope(asset_id, band, overview, source_id, provider)
        return [c for c in cells if not self.store.contains("block", sc.key(*c))]

    def warm_cells(self, asset_id: str, band: str, overview: int, cells, fetch_fn: FetchFn,
                   asset_size: Optional[Tuple[int, int]] = None,
                   stats: Optional[dict] = None, source_id: str = "",
                   provider: Optional[str] = None) -> None:
        """Fetch the missing ones of ``cells`` in one batched read; assemble nothing.

        For the batch planner: same claims as :meth:`read_window`, so a warm
        and a concurrent foreground read never fetch the same cell twice.
        """
        cells = list(cells)
        missing = self.missing_cells(asset_id, band, overview, cells, source_id, provider)
        self._obtain(self._scope(asset_id, band, overview, source_id, provider), missing,
                     fetch_fn, asset_size, {}, stats, already_hit=len(cells) - len(missing))

    # -- internals --------------------------------------------------------- #
    def _fetch_and_store_cells(self, sc: _Scope, missing, fetch_fn, asset_size,
                               cached, stats) -> None:
        cell = sc.cell
        win = batch_window(missing, cell, asset_size)
        cx_min, cy_min = win[0] // cell, win[1] // cell

        block = fetch_fn(win)
        if stats is not None:
            stats["bytes_fetched"] = stats.get("bytes_fetched", 0) + int(block.nbytes)

        # Split the batched read into individual cells and store each.
        for (cx, cy) in missing:
            local_c = (cx - cx_min) * cell
            local_r = (cy - cy_min) * cell
            sub = block[..., local_r: local_r + cell, local_c: local_c + cell]
            cached[(cx, cy)] = sub
            self.store.put(
                "block", sc.key(cx, cy), _serialize(np.ascontiguousarray(sub)),
                meta={
                    "asset_id": sc.asset_id, "band": sc.band, "overview": sc.overview,
                    "cx": cx, "cy": cy, "cell_px": cell,
                },
            )

    def _assemble(self, window, cells, cached, cell, fill=None) -> np.ndarray:
        col_off, row_off, width, height = window
        sample = next(iter(cached.values()))
        lead = sample.shape[:-2]
        # Pre-fill: anything a cell does not cover is outside the asset.
        out = np.full(
            lead + (height, width), _fill_value(sample.dtype, fill),
            dtype=sample.dtype,
        )

        for (cx, cy) in cells:
            sub = cached.get((cx, cy))
            if sub is None:
                continue
            cell_col = cx * cell
            cell_row = cy * cell
            ch, cw = sub.shape[-2], sub.shape[-1]
            # intersection of this cell with the requested window
            src_c0 = max(col_off, cell_col)
            src_r0 = max(row_off, cell_row)
            src_c1 = min(col_off + width, cell_col + cw)
            src_r1 = min(row_off + height, cell_row + ch)
            if src_c1 <= src_c0 or src_r1 <= src_r0:
                continue
            out[
                ...,
                src_r0 - row_off: src_r1 - row_off,
                src_c0 - col_off: src_c1 - col_off,
            ] = sub[
                ...,
                src_r0 - cell_row: src_r1 - cell_row,
                src_c0 - cell_col: src_c1 - cell_col,
            ]
        return out


class _Trace:
    """Append-only JSONL access trace; one line per ``read_window``. Thread-safe."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._f = None                # opened on first write, kept open

    def write(self, **rec) -> None:
        rec["t"] = time.time()
        line = json.dumps(rec) + "\n"
        try:
            with self._lock:
                if self._f is None:
                    self._f = open(self.path, "a", buffering=1)   # line-buffered
                self._f.write(line)
        except OSError as e:          # tracing must never break a read
            logger.debug(f"block-cache trace write failed: {e!r}")
