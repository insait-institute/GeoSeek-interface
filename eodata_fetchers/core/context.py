"""Shared runtime resources and the public entry point.

A :class:`FetcherContext` owns the cache store (and its block/tile/meta
views) and the :class:`NetClient` politeness layer, and lazily builds modality
specs from the registry. Public callables in the package top-level use a default
context (cache root from ``$EODATA_CACHE`` or ``~/.cache/eodata_fetchers``).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from loguru import logger

from ..cache.block_cache import BlockCache, BlockCachePolicy
from ..cache.simple_caches import MetaCache, TileCache
from ..cache.store import CacheStore
from ..io.net import HostPolicy, NetClient
from .pipeline import fetch as _fetch
from .registry import MODALITIES_REGISTRY
from .prefetch import PrefetchConfig, Prefetcher
from .spec import ModalitySpec
from .types import FetchResult, ImageRequest


def default_host_policies() -> Dict[str, HostPolicy]:
    """Polite per-host defaults, as the source modules declare them
    (``HOST_POLICIES``; see :func:`eodata_fetchers.sources.host_policies`)."""
    from ..sources import host_policies
    return host_policies()


def default_cache_root() -> Path:
    env = os.environ.get("EODATA_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "eodata_fetchers"


def default_shared_blob_root() -> Optional[Path]:
    """Opt-in only -- unset by default (a private,
    fully-isolated cache). Set EODATA_SHARED_BLOB_ROOT to point
    multiple processes' blob storage (not their SQLite index -- see
    cache/store.py's module docstring for why those must stay separate) at one
    shared directory, so a scene/tile one process already downloaded is reused
    by another instead of being re-fetched from the remote host."""
    env = os.environ.get("EODATA_SHARED_BLOB_ROOT")
    return Path(env) if env else None


def default_shared_max_bytes() -> Optional[int]:
    """Size budget for the shared blob dir, from ``EODATA_SHARED_MAX_BYTES``.

    Set it in exactly one process (the owner): that process alone sweeps the
    shared directory (see :func:`~eodata_fetchers.cache.store.gc_shared`).
    """
    env = os.environ.get("EODATA_SHARED_MAX_BYTES")
    return int(float(env)) if env else None


class FetcherContext:
    def __init__(
        self,
        cache_root: Optional[os.PathLike | str] = None,
        max_cache_bytes: Optional[int] = None,
        net_client: Optional[NetClient] = None,
        block_policy: BlockCachePolicy = BlockCachePolicy(),
        prefetch: "PrefetchConfig | bool | None" = None,
        blob_root: Optional[os.PathLike | str] = None,
        attribution: bool = False,
        shared_cache_max_bytes: Optional[int] = None,
    ):
        root = Path(cache_root) if cache_root else default_cache_root()
        shared_blobs = Path(blob_root) if blob_root else default_shared_blob_root()
        # With a shared blob root, ``max_cache_bytes`` only trims this process's
        # index; the shared directory is bounded by the one owner process that
        # sets ``shared_cache_max_bytes`` (or $EODATA_SHARED_MAX_BYTES).
        shared_max = None
        if shared_blobs is not None:
            shared_max = (shared_cache_max_bytes if shared_cache_max_bytes is not None
                          else default_shared_max_bytes())
        elif shared_cache_max_bytes is not None:
            logger.warning("shared_cache_max_bytes ignored: no shared blob root")
        self.store = CacheStore(root, max_bytes=max_cache_bytes, blob_root=shared_blobs,
                                shared_max_bytes=shared_max)
        self.block_cache = BlockCache(self.store, block_policy)
        self.tile_cache = TileCache(self.store)
        self.meta_cache = MetaCache(self.store)
        # Default for the modality callables' ``attribution=``: draw the credit
        # line on returned images. Off, so model inputs stay clean; a demo/video
        # harness turns it on once. Never affects what is fetched or cached.
        self.attribution = attribution
        self._specs: Dict[str, ModalitySpec] = {}
        self._cog_readers: Dict[tuple, object] = {}
        self._gcp_readers: Dict[tuple, object] = {}
        self._shared: Dict[tuple, object] = {}
        self._shared_lock = threading.Lock()

        # Automatic temporal fan-out is **opt-in**. It is speculative traffic --
        # up to max_scenes extra scenes over a radius_factor-inflated area after
        # *every* foreground fetch -- bounded per session by PrefetchConfig's
        # max_bytes/max_requests and run at background priority. The explicit
        # prefetch()/prefetch_event() API works regardless of this.
        #   None  -> off (default)      True -> on with defaults
        #   False -> off                a PrefetchConfig -> exactly that
        if prefetch is True:
            cfg = PrefetchConfig()
        elif prefetch is False or prefetch is None:
            cfg = PrefetchConfig(enabled=False)
        else:
            cfg = prefetch
        # Prefetch's background share is a property of the client; a caller's
        # own NetClient keeps whatever share it was built with.
        self.net = net_client or NetClient(
            policies=default_host_policies(), bg_share=cfg.net_share,
            bg_reserve=cfg.bg_concurrency_reserve)
        self.prefetcher = Prefetcher(self, cfg)

    # -- lifecycle --------------------------------------------------------- #
    def close(self) -> None:
        """Release background resources. Idempotent; also runs at interpreter exit."""
        self.prefetcher.shutdown()

    def __enter__(self) -> "FetcherContext":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- shared readers ---------------------------------------------------- #
    def shared(self, key: tuple, factory: Callable[[], object]) -> object:
        """The object ``factory()`` built for ``key`` in this context, built once.

        For pieces several sources should share rather than each build: e.g. a
        STAC discovery two plans both use, whose
        in-memory window cache is only shared if the discovery is.
        """
        with self._shared_lock:
            obj = self._shared.get(key)
            if obj is None:
                obj = self._shared[key] = factory()
            return obj

    def cog_reader(self, gdal_env: Optional[dict] = None, *,
                   multi_res: bool = False, auth=None, **kwargs):
        """A COG reader shared by every source with the same configuration.

        One reader per source would defeat the reader's
        header cache: the two Sentinel-1 variants read the same COGs, and through
        separate readers each would pay its own header round-trip. Keyed on the
        env because credentials/region change what a read even resolves to.

        ``multi_res=True`` returns a :class:`MultiResCogReader`, for sources that
        request bands on different grids (e.g. S2 RGB at 10 m plus SCL at 20 m).

        ``auth`` (a token provider) sends a bearer token
        with every read; readers are keyed on its identity.
        """
        from ..io.cog import CogWindowReader, MultiResCogReader

        key = (multi_res, tuple(sorted((gdal_env or {}).items())), auth,
               tuple(sorted((k, str(v)) for k, v in kwargs.items())))
        reader = self._cog_readers.get(key)
        if reader is None:
            cls = MultiResCogReader if multi_res else CogWindowReader
            reader = cls(self.block_cache, gdal_env=gdal_env, net=self.net, auth=auth, **kwargs)
            self._cog_readers[key] = reader
        return reader

    def gcp_reader(self, gdal_env: Optional[dict] = None, *, auth=None):
        """Reader for GCP-georeferenced rasters (Sentinel-1 GRD), shared per env.

        Separate from :meth:`cog_reader` because it holds no block cache -- see
        :mod:`eodata_fetchers.io.gcp_warp` for why a GCP raster has no stable native grid to
        key one on.
        """
        from ..io.gcp_warp import GcpWarpReader

        key = (tuple(sorted((gdal_env or {}).items())), auth)
        reader = self._gcp_readers.get(key)
        if reader is None:
            reader = GcpWarpReader(gdal_env=gdal_env, net=self.net, auth=auth)
            self._gcp_readers[key] = reader
        return reader

    # -- modality resolution (cached per context) ------------------------- #
    def get_modality(self, name: str) -> ModalitySpec:
        if name not in self._specs:
            entry = MODALITIES_REGISTRY.get(name)
            if entry is None or entry.kind != "raster":
                raise KeyError(
                    f"unknown raster modality '{name}'; "
                    f"available: {[n for n, e in MODALITIES_REGISTRY.items() if e.kind == 'raster']}"
                )
            self._specs[name] = entry.builder(self)
        return self._specs[name]

    def fetch(
        self, modality: str, req: ImageRequest, variant: Optional[str] = None
    ) -> FetchResult:
        spec = self.get_modality(modality)
        result = _fetch(spec, req, variant=variant)
        # Async temporal fan-out: warm nearby scenes for later revisits. The
        # foreground result has already been produced; this never blocks it.
        effective = variant or spec.default_variant
        served = result.provenance.asset_ids[0] if result.provenance.asset_ids else None
        self.prefetcher.fan_out(spec, req, effective, served, result.provenance.source_id)
        return result

    def prefetch(self, modality: str, requests, variant: Optional[str] = None,
                 *, background: bool = True, radius_factor: Optional[float] = None, strict: bool = False):
        """Warm the cache for an explicit batch of requests (see :meth:`Prefetcher.prefetch`)."""
        return self.prefetcher.prefetch(modality, requests, variant, background=background,
                                        radius_factor=radius_factor, strict=strict)

    def plan(self, modality: str, requests, variant: Optional[str] = None):
        """Dry-run a batch: which assets/cells it needs, what is cached, bytes to fetch.

        Returns a :class:`~.planner.DownloadPlan`; call ``.summary()`` to read
        it and ``.execute()`` to download the missing cells in merged reads.
        """
        from .planner import plan as _plan
        return _plan(self, modality, requests, variant)

    def prefetch_event(self, lat, lon, radius_m, *, modalities, time_window=None,
                       max_scenes_per_modality=3, radius_factor=None, gsd=None,
                       background=True):
        """Warm an area x time-window x modalities neighborhood around an event."""
        return self.prefetcher.prefetch_event(
            lat, lon, radius_m, time_window=time_window, modalities=modalities,
            max_scenes_per_modality=max_scenes_per_modality,
            radius_factor=radius_factor, gsd=gsd, background=background,
        )

_DEFAULT: Optional[FetcherContext] = None


def default_context() -> FetcherContext:
    """The context the public calls use: a fetch server's client when ``EODATA_SERVER`` is set
    (:class:`~.remote.RemoteContext`, see :mod:`.server`), else a local :class:`FetcherContext`."""
    global _DEFAULT
    if _DEFAULT is None:
        if os.environ.get("EODATA_SERVER"):
            from .remote import RemoteContext
            _DEFAULT = RemoteContext.from_env()
        else:
            _DEFAULT = FetcherContext()
    return _DEFAULT


def remote_default():
    """The default context if it is a fetch server's client, else None. Never builds a local context, so a call
    that needs no context of its own (``cloud_over_bbox``) can ask without opening a cache."""
    if _DEFAULT is None and os.environ.get("EODATA_SERVER"):
        return default_context()
    return _DEFAULT if getattr(_DEFAULT, "remote", False) else None


def set_default_context(ctx: FetcherContext) -> None:
    global _DEFAULT
    _DEFAULT = ctx
