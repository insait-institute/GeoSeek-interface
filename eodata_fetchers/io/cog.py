"""Windowed COG reader with block-cache integration.

Reads AOI pixels for a set of *homogeneous-resolution* bands (RGB, VV/VH, ...)
from cloud-optimized GeoTIFFs. Two properties matter:

* **Overview at native resolution.** We open each COG at a discrete overview
  level (``OVERVIEW_LEVEL``) whose resolution is the coarsest that is still
  <= the target GSD, and read exact precomputed pixels — *zero* read-time
  resampling. The single reproject to the target grid is the Warp transform's
  job (and is skipped entirely when the grids already align).
* **Block cache.** Each windowed read is serviced through the native-grid block
  cache, so overlapping/nearby AOIs at the same overview reuse cells and a batch
  of missing cells becomes one padded read.

* **Multi-band files read once.** When several bands map onto one multi-band
  file (``props["band_index"]``, e.g. a single-file RGB COG), the
  file is opened and read once for all of them: one header, one
  ``ds.read([1, 2, 3])`` and one cell holding every band, under the block-cache
  band key ``"@R+G+B"`` (keyed by asset id, not href: PC re-signs hrefs).
  Separate files (STAC assets) keep one cell per band.

GDAL/rasterio performs the actual HTTP range reads (via ``/vsicurl/``); we set
retry/timeout env so those stay polite. Given a :class:`NetClient`, every header
open and every batched block-cache read also passes through
:meth:`NetClient.gate` under the host key ``"<provider>:cog"`` (see
:func:`cog_host_key`). That charges the provider's pixel budget, caps concurrent
reads and feeds its circuit breaker. The range requests inside one read are
still GDAL's, so this counts reads, not HTTP requests.
"""
from __future__ import annotations

import dataclasses
import json
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from loguru import logger
from affine import Affine
from rasterio.windows import Window

from ..cache.block_cache import BlockCache, cells_for_window
from ..core.errors import AuthError, Misconfigured, NoCoverage, TransientNetwork
from ..core.geometry import (
    crs_of,
    grid_center_lat,
    ground_gsd,
    snap_grid_to_asset,
    to_ground_gsd,
    transformer,
)
from ..core.threads import pool
from ..core.types import AssetRef, TargetGrid
from ..transforms.base import RasterStack
from .base import Reader, ReadGroup
from .net import bind_context


def _map_rio_error(exc: Exception, href: str) -> Exception:
    """Map a RasterioIOError onto our taxonomy using the HTTP status GDAL embeds.

    GDAL reports the real cause in the message ("...403", "404", "Access
    Denied"), which the rest of the codebase relies on: a stale signed URL (403)
    should read as auth, a genuinely missing asset (404) as no-coverage, so
    provenance ``reasons`` stay diagnostic instead of a pile of "transient".
    """
    msg = str(exc)
    # 401 only as GDAL phrases it: hrefs (in the message) are full of digit runs.
    if any(s in msg for s in ("response code: 401", "Unauthorized", "403", "Access Denied", "Forbidden")):
        return AuthError(f"COG {href[:80]}: {exc}")
    if "404" in msg or "Not Found" in msg or "does not exist" in msg:
        return NoCoverage(f"COG {href[:80]}: {exc}")
    return TransientNetwork(f"COG {href[:80]}: {exc}")

_DEFAULT_GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.TIF,.jp2",
    GDAL_HTTP_MAX_RETRY="3",
    GDAL_HTTP_RETRY_DELAY="1",
    VSI_CACHE="TRUE",
    GDAL_HTTP_MULTIPLEX="YES",
)


def cog_host_key(provider: str) -> str:
    """Politeness key for a provider's pixel reads: ``"pc"`` -> ``"pc:cog"``.

    Kept apart from the provider's search key (``"pc"``) because blob storage
    and the STAC API are different services: pixel traffic must not use up
    the budget discovery needs.
    """
    return f"{provider}:cog"


def gdal_env_with_auth(gdal_env: dict, auth) -> dict:
    """``gdal_env`` plus ``Authorization: Bearer`` from token provider ``auth`` (None: unchanged).

    Per read rather than once per reader: the provider caches its token and
    refreshes it near expiry, so a long run never sends a stale one."""
    if auth is None:
        return gdal_env
    return {**gdal_env, "GDAL_HTTP_HEADERS": f"Authorization: Bearer {auth.token()}"}


def gate_for(net, provider: str):
    """``net.gate`` for a provider's pixel reads, or a no-op without a client."""
    return nullcontext() if net is None else net.gate(cog_host_key(provider))


def valid_mask(arr: np.ndarray, nodata) -> np.ndarray:
    """Boolean validity mask (True = real data) for ``arr`` given ``nodata``.

    ``arr != nodata`` is wrong when the sentinel is NaN — ``nan != nan`` is True,
    so every pixel, nodata included, would come back valid. Float bands also
    treat a stray NaN as invalid regardless of the declared sentinel.
    """
    if nodata is None:
        return np.ones(arr.shape, dtype=bool)
    is_float_band = np.issubdtype(arr.dtype, np.floating)
    if isinstance(nodata, float) and math.isnan(nodata):
        return ~np.isnan(arr) if is_float_band else np.ones(arr.shape, dtype=bool)
    valid = arr != nodata
    if is_float_band:
        valid &= ~np.isnan(arr)
    return valid


@dataclass
class _Header:
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    width: int
    height: int
    overviews: List[int]
    nodata: Optional[float]
    dtype: str


@dataclass
class _ReadPlan:
    """Result of :meth:`CogWindowReader._plan_read`: the window, overview and grid."""
    headers: Dict[str, _Header]
    native_crs: str
    decim: int
    ov_idx: Optional[int]
    eff_ground: float                # ground metres per pixel at this overview
    win: Tuple[int, int, int, int]   # overview pixel window (may run past the edges)
    out_transform: tuple            # (a, b, c, d, e, f)
    snapped: bool
    ov_size: Tuple[int, int]         # (width, height) of the overview


class CogWindowReader(Reader):
    plannable = True

    def __init__(
        self,
        block_cache: BlockCache,
        *,
        gdal_env: Optional[dict] = None,
        pad_px: int = 8,
        header_cache_size: int = 512,
        net=None,
        auth=None,
    ):
        self.block_cache = block_cache
        self.net = net                     # NetClient, optional (tests run without)
        self.gdal_env = {**_DEFAULT_GDAL_ENV, **(gdal_env or {})}
        self.auth = auth                   # token provider for a bearer header, optional
        self.pad_px = pad_px
        self.header_cache_size = header_cache_size
        self._header_lock = threading.Lock()
        self._headers: Dict[str, _Header] = {}

    # -- header ------------------------------------------------------------ #
    def _header(self, href: str, cache_key: Optional[str] = None,
                provider: str = "", signer=None) -> _Header:
        """Open the COG and remember its header.

        ``cache_key`` must be *stable*: keying on the href never hits, because
        PC re-signs every asset URL on each discovery call, so every fetch would
        re-read the header over the network and the dict would grow without
        bound. ``(asset id, band)`` identifies the same bytes across signings.

        With a ``cache_key`` the header is also kept in the cache store, for as
        long as the asset's block cells (forever): a new process whose cells are
        all cached then reads no header over the network either. ``href`` is
        unsigned; ``signer`` (the asset's) signs it only for an open.
        """
        key = cache_key or href
        with self._header_lock:
            h = self._headers.get(key)
        if h is not None:
            return h
        h = self._stored_header(f"{provider}|{key}") if cache_key else None
        if h is None:
            h = self._load_header(href if signer is None else signer.sign(href), provider)
            if cache_key:
                self._store_header(f"{provider}|{key}", h)
        with self._header_lock:
            if len(self._headers) >= self.header_cache_size:
                # Plain FIFO trim: headers are tiny and access is bursty per
                # scene, so an exact LRU buys nothing here.
                for stale in list(self._headers)[: len(self._headers) // 2 or 1]:
                    self._headers.pop(stale, None)
            self._headers[key] = h
        return h

    def _header_store(self):
        return getattr(self.block_cache, "store", None)

    def _stored_header(self, key: str) -> Optional[_Header]:
        store = self._header_store()
        data = store.get("cog-header", key) if store is not None else None
        if data is None:
            return None
        try:
            d = json.loads(data)
            return _Header(**{**d, "transform": tuple(d["transform"])})
        except (ValueError, TypeError, KeyError):
            return None                    # unreadable (an older layout): reopen

    def _store_header(self, key: str, h: _Header) -> None:
        store = self._header_store()
        if store is None:
            return
        try:
            store.put("cog-header", key, json.dumps(dataclasses.asdict(h)).encode())
        except OSError as e:               # a full or read-only cache costs a reopen, not the read
            logger.debug(f"COG header for {key} not cached: {e}")

    def _load_header(self, href: str, provider: str) -> _Header:
        """Open ``href`` and read its header (a network read for a remote COG)."""
        env = self._env()
        # Map the error inside the gate: it must see NoCoverage for a 404, not a
        # raw RasterioIOError, or a missing asset counts against the breaker.
        with gate_for(self.net, provider), rasterio.Env(**env):
            try:
                with rasterio.open(href) as ds:
                    h = _Header(
                        crs=f"EPSG:{ds.crs.to_epsg()}" if ds.crs.to_epsg() else ds.crs.to_wkt(),
                        transform=tuple(ds.transform)[:6],
                        width=ds.width,
                        height=ds.height,
                        overviews=list(ds.overviews(1)),
                        nodata=ds.nodata,
                        dtype=ds.dtypes[0],
                    )
            except rasterio.errors.RasterioIOError as e:
                raise _map_rio_error(e, href) from e
        return h

    def _env(self) -> dict:
        """The GDAL env of one network read: ``gdal_env``, plus a fresh bearer header
        when the reader has ``auth``. Called *before* the gate, so missing
        credentials (``AuthError``) never count against the host's breaker."""
        return gdal_env_with_auth(self.gdal_env, self.auth)

    def _headers_of(self, asset: AssetRef, bands: List[str]) -> Dict[str, "_Header"]:
        """Each band's header; bands sharing one file share its header (one open)."""
        return {b: self._header(asset.assets[b], cache_key=f"{asset.id}|{self._cache_band(asset, b)}",
                                provider=asset.provider, signer=asset.signer)
                for b in bands}

    # -- multi-band files -------------------------------------------------- #
    @staticmethod
    def _cache_band(asset: AssetRef, band: str) -> str:
        """Block-cache band key of ``band``: the band itself, or for bands mapped
        onto one multi-band file (``props["band_index"]``) the file's key,
        ``"@"`` + its bands in file order, so one read and one cell serve them all."""
        idx = asset.props.get("band_index") or {}
        if band not in idx:
            return band
        href = asset.assets[band]
        members = sorted((b for b in idx if asset.assets.get(b) == href), key=lambda b: (int(idx[b]), b))
        return band if len(members) < 2 else "@" + "+".join(members)

    @staticmethod
    def _members(cache_band: str) -> List[str]:
        """The bands a block-cache band key holds, in cell order."""
        return cache_band[1:].split("+") if cache_band.startswith("@") else [cache_band]

    # -- band homogeneity -------------------------------------------------- #
    @staticmethod
    def _require_homogeneous(bands: List[str], headers: Dict[str, "_Header"]) -> None:
        """This reader assembles one grid, so all bands must share it.

        Requires identical CRS, native GSD, tile origin, and overview list across
        the requested bands. Mixed-resolution bands (e.g. S2 10 m RGB + 20 m SCL)
        must be read separately, not in one ``read`` call — otherwise the shared
        window would index the wrong pixels of the coarser band.
        """
        ref = headers[bands[0]]
        ref_gsd = abs(ref.transform[0])
        ref_origin = (ref.transform[2], ref.transform[5])
        for b in bands[1:]:
            h = headers[b]
            if h.crs != ref.crs:
                raise Misconfigured(
                    f"band '{b}' CRS {h.crs} != '{bands[0]}' CRS {ref.crs}"
                )
            if abs(abs(h.transform[0]) - ref_gsd) > 1e-6 * ref_gsd:
                raise Misconfigured(
                    f"band '{b}' native GSD {abs(h.transform[0])} != {ref_gsd}; "
                    "CogWindowReader requires homogeneous-resolution bands"
                )
            # Tolerance, like the GSD check above: independently-encoded GeoTIFF
            # tags for genuinely co-registered bands can differ by float ULPs.
            if (abs(h.transform[2] - ref_origin[0]) > 1e-6 * ref_gsd or
                    abs(h.transform[5] - ref_origin[1]) > 1e-6 * ref_gsd):
                raise Misconfigured(
                    f"band '{b}' origin != '{bands[0]}' origin (grids not aligned)"
                )
            if h.overviews != ref.overviews:
                raise Misconfigured(
                    f"band '{b}' overview levels {h.overviews} != {ref.overviews}"
                )

    # -- overview selection ------------------------------------------------ #
    @staticmethod
    def _pick_overview(native_gsd: float, overviews: List[int], target_gsd: float):
        """Return (decimation, overview_level_index_or_None, effective_gsd).

        Both GSDs must be in the **same** units — callers pass ground metres.
        """
        decims = [1] + list(overviews)
        ok = [d for d in decims if native_gsd * d <= target_gsd * (1 + 1e-6)]
        d = max(ok) if ok else 1
        idx = None if d == 1 else overviews.index(d)
        return d, idx, native_gsd * d

    # -- geometry helpers -------------------------------------------------- #
    @staticmethod
    def _on_lattice(snapped: TargetGrid, grid: TargetGrid, gsd: float) -> bool:
        """Whether snapping ``grid`` onto the asset moved it by nothing (to 1e-4 px)
        and its pixel size is the asset's (to 1e-7), i.e. it already is the lattice."""
        _, _, sx, _, _, sy = snapped.transform
        _, _, ox, _, _, oy = grid.transform
        return (abs(sx - ox) <= 1e-4 * gsd and abs(sy - oy) <= 1e-4 * gsd
                and abs(grid.gsd_x - gsd) <= 1e-7 * gsd and abs(grid.gsd_y - gsd) <= 1e-7 * gsd)

    @staticmethod
    def _native_bbox(target_grid: TargetGrid, native_crs: str):
        minx, miny, maxx, maxy = target_grid.bounds()
        tr = transformer(target_grid.crs, native_crs)
        xs, ys = [], []
        for x, y in [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]:
            u, v = tr.transform(x, y)
            xs.append(u)
            ys.append(v)
        return (min(xs), min(ys), max(xs), max(ys))

    # -- main -------------------------------------------------------------- #
    def _plan_read(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid,
                   *, exact_grid: bool = False) -> "_ReadPlan":
        """Where a read of ``bands`` onto ``target_grid`` lands in the asset.

        Needs only the headers (cached after the first open), no pixels, so the
        batch planner uses it to count cells before anything is downloaded.
        Raises ``NoCoverage`` if the window misses the asset.
        """
        if not bands:
            raise Misconfigured("no bands requested")
        for b in bands:
            if b not in asset.assets:
                raise Misconfigured(f"band '{b}' not in asset {asset.id}")

        headers = self._headers_of(asset, bands)
        rh = headers[bands[0]]
        self._require_homogeneous(bands, headers)
        native_crs = rh.crs
        native_gsd = abs(rh.transform[0])

        # Two resolutions in play, and they are not interchangeable:
        #   * ``eff_gsd``    - asset CRS units, used for all window/origin
        #                      arithmetic below (and for the snap, which only
        #                      runs when the CRSs already match);
        #   * ``eff_ground`` - ground metres, the only basis on which an asset's
        #                      resolution may be compared with the target's or
        #                      reported in provenance.
        # They differ for a WebMercator-native asset, where a stored 44.3 is
        # 30 ground metres at lat 47. Comparing them raw picks an overview a
        # level too fine (4x the bytes) and misreports source_gsd.
        lat = grid_center_lat(target_grid)
        target_gsd = ground_gsd(target_grid)
        native_ground = to_ground_gsd(native_crs, native_gsd, lat)
        decim, ov_idx, eff_ground = self._pick_overview(
            native_ground, rh.overviews, target_gsd
        )
        eff_gsd = native_gsd * decim
        _, _, oc, _, _, of = rh.transform      # tile origin (shared across overviews)

        # Attempt zero-resample snap: same CRS and matching resolution. The
        # comparison is ground-to-ground; ``snap_grid_to_asset`` then works in
        # the asset's own units, which is valid because it requires CRS equality.
        snapped = None
        if abs(eff_ground - target_gsd) / target_gsd < 1e-3:
            snapped = snap_grid_to_asset(
                target_grid, native_crs, (oc, of), eff_gsd
            )
            if snapped is not None and exact_grid:
                # ``exact_grid`` forbids moving the grid, but one already on the
                # asset's pixel lattice needs no move: a composite's next scene
                # on the first one's lattice (S2/Landsat tiles of one zone) is read as exact pixels, not padded and warped.
                snapped = target_grid if self._on_lattice(snapped, target_grid, eff_gsd) else None

        if snapped is not None:
            _, _, sx, _, _, sy = snapped.transform
            col_off = round((sx - oc) / eff_gsd)
            row_off = round((of - sy) / eff_gsd)
            win = (col_off, row_off, snapped.width, snapped.height)
            out_transform = snapped.transform
        else:
            nb = self._native_bbox(target_grid, native_crs)
            col0 = math.floor((nb[0] - oc) / eff_gsd) - self.pad_px
            col1 = math.ceil((nb[2] - oc) / eff_gsd) + self.pad_px
            row0 = math.floor((of - nb[3]) / eff_gsd) - self.pad_px
            row1 = math.ceil((of - nb[1]) / eff_gsd) + self.pad_px
            col_off, row_off = col0, row0
            win = (col0, row0, col1 - col0, row1 - row0)
            out_transform = (
                eff_gsd, 0.0, oc + col0 * eff_gsd,
                0.0, -eff_gsd, of - row0 * eff_gsd,
            )

        ov_w = int(math.ceil(rh.width / decim))
        ov_h = int(math.ceil(rh.height / decim))
        # reject if the window lies entirely outside the asset
        if win[0] + win[2] <= 0 or win[1] + win[3] <= 0 or win[0] >= ov_w or win[1] >= ov_h:
            raise NoCoverage(f"asset {asset.id} does not cover AOI")
        return _ReadPlan(headers=headers, native_crs=native_crs, decim=decim,
                         ov_idx=ov_idx, eff_ground=eff_ground, win=win,
                         out_transform=out_transform, snapped=snapped is not None,
                         ov_size=(ov_w, ov_h))

    def read(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid,
             provenance, *, exact_grid: bool = False) -> RasterStack:
        plan = self._plan_read(asset, bands, target_grid, exact_grid=exact_grid)
        headers, native_crs = plan.headers, plan.native_crs
        decim, ov_idx, win = plan.decim, plan.ov_idx, plan.win
        out_transform = plan.out_transform
        ov_w, ov_h = plan.ov_size
        # The resolution actually available upstream, for provenance: if the
        # coarsest usable overview is still coarser than the target, the output
        # is upsampled and actual_gsd alone would overstate the real detail.
        provenance.source_gsd = plan.eff_ground
        if plan.snapped:
            # Snapping is the *absence* of resampling: exact native pixels, and
            # Warp will be an identity. Record it, but do not count it.
            provenance.cache["snapped"] = True

        stats: dict = {}
        out_bands: Dict[str, np.ndarray] = {}
        nodata_map: Dict[str, float] = {}
        cache_bands = list(dict.fromkeys(self._cache_band(asset, b) for b in bands))

        def read_one(cb):
            st: dict = {}               # per band: merged below, never += across threads
            first = next(b for b in bands if self._cache_band(asset, b) == cb)
            return self._read_band(asset, cb, headers[first], decim, ov_idx, win, st), st

        # Bands (separate files) in parallel: their cached cells load and decode
        # at once, and missing ones download concurrently, within the host gate.
        # bind_context keeps a prefetch's background priority in the pool.
        reads = (pool("bands").map(bind_context(read_one), cache_bands) if len(cache_bands) > 1
                 else map(read_one, cache_bands))
        for cb, (arr, st) in zip(cache_bands, reads):
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
            members = self._members(cb)
            for b in bands:
                if self._cache_band(asset, b) == cb:
                    out_bands[b] = arr[members.index(b)] if len(members) > 1 else arr
        masks = self._valid_masks(asset, bands, out_bands, headers, ov_idx, win)
        for b in bands:
            hb = headers[b]
            if hb.nodata is not None:
                nodata_map[b] = float(hb.nodata)
        # Pixels of the window that lie OUTSIDE the asset's raster extent were synthesised by the
        # boundless read (fill value); they are not data, whatever the nodata tag says. Without this an
        # untagged raster (Sentinel-2 L2A COGs declare no nodata) reports its fill as valid pixels, and a
        # frame wider than the tile can never be composited from its neighbours.
        c0, r0, ww, hh = win
        cols = np.arange(c0, c0 + ww); rows = np.arange(r0, r0 + hh)
        inside = ((rows[:, None] >= 0) & (rows[:, None] < ov_h) & (cols[None, :] >= 0) & (cols[None, :] < ov_w))
        for b in bands:
            if masks[b].shape == inside.shape:
                masks[b] &= inside

        # Accumulate rather than overwrite: MultiResCogReader calls this once
        # per resolution group and the counters must span the whole read.
        for k, v in stats.items():
            provenance.cache[k] = provenance.cache.get(k, 0) + v
        logger.debug(
            f"[{asset.source_id}] read {asset.id} bands={bands} decim={decim} "
            f"win={win} hits={stats.get('hits')} misses={stats.get('misses')}"
        )
        return RasterStack(
            bands=out_bands, crs=native_crs, transform=out_transform,
            masks=masks, nodata=nodata_map,
        )

    def _valid_masks(self, asset, bands, out_bands, headers, ov_idx, win) -> Dict[str, np.ndarray]:
        """Per-band validity of the read window from the pixels and nodata tags.

        :meth:`read` then also masks what lies outside the raster extent.
        """
        masks = {b: valid_mask(out_bands[b], headers[b].nodata) for b in bands}
        # An untagged INTEGER raster whose requested bands are all zero at a pixel is showing fill, not a
        # measurement (a zero in every band of a reflectance product is the convention for no data).
        if all(headers[b].nodata is None for b in bands) and all(
                np.issubdtype(out_bands[b].dtype, np.integer) for b in bands):
            zero = None
            for b in bands:
                z = out_bands[b] == 0
                zero = z if zero is None else (zero & z)
            for b in bands:
                masks[b] &= ~zero
        return masks

    @staticmethod
    def _band_index(asset: AssetRef, band: str) -> int:
        """1-based band of the file to read for ``band``: 1 unless the asset maps
        several bands onto one multi-band file (``props["band_index"]``, e.g. an
        RGB COG: ``{"R": 1, "G": 2, "B": 3}``)."""
        return int((asset.props.get("band_index") or {}).get(band, 1))

    def _read_band(self, asset, band, header, decim, ov_idx, win, stats) -> np.ndarray:
        """Read one block-cache band's window through the block cache (exact
        overview pixels): ``(h, w)``, or ``(n, h, w)`` for a multi-band file key.

        ``decim`` / ``ov_idx`` are computed once in ``read`` from the (verified
        homogeneous) band grid, so every band shares the same overview level and
        the window ``win`` is valid in each band's overview pixel space.
        """
        ov_w = int(math.ceil(header.width / decim))
        ov_h = int(math.ceil(header.height / decim))
        fetch = self._fetch_fn(asset, band, header, ov_idx)

        # ``fill`` matters at the right/bottom edge: there the batched read is
        # clipped to the asset, so rasterio's boundless fill never covers those
        # pixels and the cache has to synthesize them.
        return self.block_cache.read_window(
            asset.id, band, decim, win, fetch, asset_size=(ov_w, ov_h),
            stats=stats, fill=header.nodata, source_id=asset.source_id, provider=asset.provider,
        )

    def _fetch_fn(self, asset, band, header, ov_idx):
        """The block cache's ``fetch_fn``: one gated, boundless windowed read of
        block-cache band ``band`` (every band of a multi-band file key at once)."""
        members = self._members(band)
        href = asset.assets[members[0]]
        indexes = [self._band_index(asset, b) for b in members]

        def fetch(w):
            c, r, ww, hh = w
            env = self._env()
            url = asset.href(members[0])       # signed now, at download; also before the gate
            with gate_for(self.net, asset.provider), rasterio.Env(**env):
                open_kw = {} if ov_idx is None else {"OVERVIEW_LEVEL": ov_idx}
                try:
                    with rasterio.open(url, **open_kw) as ds:
                        return ds.read(
                            indexes if len(indexes) > 1 else indexes[0],
                            window=Window(c, r, ww, hh),
                            boundless=True,
                            fill_value=(0 if header.nodata is None else header.nodata),
                        )
                except rasterio.errors.RasterioIOError as e:
                    raise _map_rio_error(e, href) from e

        return fetch


    # -- batch planning (core.planner) ------------------------------------- #
    def plan_cells(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid, *,
                   exact_grid: bool = False) -> List[ReadGroup]:
        rp = self._plan_read(asset, bands, target_grid, exact_grid=exact_grid)
        cell_px = self.block_cache.cell_px_for(asset.source_id, rp.decim, asset.provider)
        cells = cells_for_window(rp.win, cell_px)
        out = []
        for cb in dict.fromkeys(self._cache_band(asset, b) for b in bands):
            h = rp.headers[next(b for b in bands if self._cache_band(asset, b) == cb)]
            out.append(ReadGroup(asset=asset, band=cb, decim=rp.decim, ov_size=rp.ov_size,
                                 dtype=h.dtype, count=len(self._members(cb)), cell_px=cell_px,
                                 cells=cells, fetch=self._fetch_fn(asset, cb, h, rp.ov_idx)))
        return out

    def missing(self, group: ReadGroup, cells) -> List[Tuple[int, int]]:
        return self.block_cache.missing_cells(group.asset.id, group.band, group.decim, cells,
                                              group.asset.source_id, group.asset.provider)

    def warm(self, group: ReadGroup, cells, stats: Optional[dict] = None) -> None:
        self.block_cache.warm_cells(group.asset.id, group.band, group.decim, cells, group.fetch,
                                    asset_size=group.ov_size, stats=stats,
                                    source_id=group.asset.source_id, provider=group.asset.provider)


class MultiResCogReader(CogWindowReader):
    """Reads bands that live on *different* grids within one asset.

    :class:`CogWindowReader` requires homogeneous bands because it computes one
    window in one pixel space — correct, and the reason it stays the hot path.
    But the bands worth masking with are deliberately coarser than the imagery:
    S2 ``SCL`` is 20 m against 10 m RGB.

    Strategy: split the requested bands into homogeneous groups, read each group
    through the parent (so overview selection, snapping and the block cache all
    behave exactly as before), then bring the non-reference groups onto the
    reference group's grid.

    The extra resample lands on the *auxiliary* band only — image bands still
    cost one — and each one is named in ``resampling_log`` so the count stays
    readable.

    ``aux_resampling`` defaults to nearest because the motivating bands are
    categorical class codes and bitmasks, where interpolating between two class
    numbers invents a third. Override per band via ``band_resampling`` for a
    continuous auxiliary layer.

    **Not** the mechanism for terrain correction: a DEM is a separate asset from
    a separate collection, on its own CRS, and needs a halo beyond the AOI. That
    wants auxiliary-*asset* support on ``SourcePlan``, which does not exist yet.
    """

    def __init__(self, block_cache: BlockCache, *,
                 reference_band: Optional[str] = None,
                 aux_resampling: str = "nearest",
                 band_resampling: Optional[Dict[str, str]] = None,
                 **kwargs):
        super().__init__(block_cache, **kwargs)
        self.reference_band = reference_band
        self.aux_resampling = aux_resampling
        self.band_resampling = dict(band_resampling or {})

    @staticmethod
    def _grid_key(h: "_Header"):
        return (h.crs, abs(h.transform[0]), h.transform[2], h.transform[5],
                tuple(h.overviews))

    def _groups(self, asset: AssetRef, bands: List[str]):
        """Bands bucketed by grid, reference group first (order preserved)."""
        headers = self._headers_of(asset, bands)
        buckets: Dict[tuple, List[str]] = {}
        for b in bands:
            buckets.setdefault(self._grid_key(headers[b]), []).append(b)

        ref = self.reference_band if self.reference_band in bands else bands[0]
        ref_key = self._grid_key(headers[ref])
        ordered = [buckets.pop(ref_key)] + list(buckets.values())
        return ordered, headers

    def plan_cells(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid, *,
                   exact_grid: bool = False) -> List[ReadGroup]:
        groups, _ = self._groups(asset, bands)
        return [rg for g in groups
                for rg in super().plan_cells(asset, g, target_grid, exact_grid=exact_grid)]

    def read(self, asset: AssetRef, bands: List[str], target_grid: TargetGrid,
             provenance, *, exact_grid: bool = False) -> RasterStack:
        if not bands:
            raise Misconfigured("no bands requested")
        for b in bands:
            if b not in asset.assets:
                raise Misconfigured(f"band '{b}' not in asset {asset.id}")

        groups, headers = self._groups(asset, bands)
        parent = super()
        ref_stack = parent.read(asset, groups[0], target_grid, provenance,
                                exact_grid=exact_grid)
        if len(groups) == 1:
            return ref_stack

        # source_gsd/snapped describe the imagery, so keep the reference group's
        # values and don't let an auxiliary group's read overwrite them.
        ref_source_gsd = provenance.source_gsd
        # `snapped` is only ever set True, never False, so its *absence* means
        # "the image band did not snap". Capture that as a bool now and restore
        # it unconditionally below, or an auxiliary band that happens to snap
        # would leave a stray True claiming the imagery was snap-read.
        ref_snapped = bool(provenance.cache.get("snapped"))

        out_bands = dict(ref_stack.bands)
        out_masks = dict(ref_stack.masks)
        out_nodata = dict(ref_stack.nodata)
        ref_h, ref_w = ref_stack.shape

        for group in groups[1:]:
            sub = parent.read(asset, group, target_grid, provenance,
                              exact_grid=exact_grid)
            for name in group:
                method = self.band_resampling.get(name, self.aux_resampling)
                out_bands[name] = self._to_reference(
                    sub.bands[name], sub, ref_stack, method,
                    nodata=sub.nodata.get(name),
                )
                if name in sub.masks:
                    out_masks[name] = self._to_reference(
                        sub.masks[name].astype(np.uint8), sub, ref_stack,
                        "nearest", nodata=None,
                    ).astype(bool)
                if name in sub.nodata:
                    out_nodata[name] = sub.nodata[name]
                provenance.note_resample(
                    f"aux band '{name}': {abs(sub.transform[0]):.4g} -> "
                    f"{abs(ref_stack.transform[0]):.4g} ({method})"
                )

        provenance.source_gsd = ref_source_gsd
        if ref_snapped:
            provenance.cache["snapped"] = True
        else:
            provenance.cache.pop("snapped", None)
        logger.debug(
            f"[{asset.source_id}] multi-res read {asset.id}: "
            f"{len(groups)} grid(s), reference {groups[0]} at {ref_w}x{ref_h}"
        )
        return RasterStack(
            bands=out_bands, crs=ref_stack.crs, transform=ref_stack.transform,
            masks=out_masks, nodata=out_nodata,
        )

    @staticmethod
    def _to_reference(arr, src: RasterStack, ref: RasterStack, method: str,
                      nodata) -> np.ndarray:
        """Put ``arr`` (on ``src``'s grid) onto ``ref``'s grid."""
        from rasterio.enums import Resampling as _R
        from rasterio.warp import reproject as _reproject

        h, w = ref.shape
        dst = np.full((h, w), nodata if nodata is not None else 0, dtype=arr.dtype)
        _reproject(
            source=np.ascontiguousarray(arr), destination=dst,
            src_transform=Affine(*src.transform),
            src_crs=crs_of(src.crs),
            dst_transform=Affine(*ref.transform),
            dst_crs=crs_of(ref.crs),
            resampling=getattr(_R, method),
            src_nodata=nodata, dst_nodata=nodata,
        )
        return dst
