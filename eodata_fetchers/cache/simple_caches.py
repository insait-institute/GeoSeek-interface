"""Ready-image and metadata caches.

For WMTS tiles the delivered bytes *are* the native product, so
caching the finished request is lossless and correct. Discovery results are
cached with a TTL so repeated STAC searches don't burn quota.
Throughout, ``ttl=None`` means "never expires" (see :mod:`.ttl`).
"""
from __future__ import annotations

import json
from typing import Any, Callable, List, Optional, Tuple

from .store import CacheStore

_DEFAULT = object()     # MetaCache.put: "use default_ttl" (``None`` = never expires)


class TileCache:
    """Cache for ready WMTS/XYZ tile bytes, keyed by (layer, z, x, y, time)."""

    def __init__(self, store: CacheStore):
        self.store = store

    @staticmethod
    def _key(layer: str, z: int, x: int, y: int, time: str = "") -> str:
        return f"{layer}|{z}|{x}|{y}|{time}"

    def get(self, layer, z, x, y, time="") -> Optional[bytes]:
        return self.store.get("tile", self._key(layer, z, x, y, time))

    def put(self, layer, z, x, y, data: bytes, time="", ttl=None) -> None:
        self.store.put("tile", self._key(layer, z, x, y, time), data, ttl=ttl)


class MetaCache:
    """Cache for discovery results (lists of AssetRef-like dicts), TTL'd."""

    def __init__(self, store: CacheStore, default_ttl: float = 6 * 3600):
        self.store = store
        self.default_ttl = default_ttl

    def get(self, key: str) -> Optional[List[dict]]:
        data = self.store.get("meta", key)
        if data is None:
            return None
        return json.loads(data.decode())

    def get_with_expiry(self, key: str) -> Optional[Tuple[List[dict], Optional[float]]]:
        """``(records, expires)``: when the entry lapses (epoch seconds, ``None`` = never)."""
        hit = self.store.get_with_expiry("meta", key)
        if hit is None:
            return None
        return json.loads(hit[0].decode()), hit[1]

    def get_or_fetch(self, key: str, fn: Callable[[], Any], *, ttl=_DEFAULT, net=None,
                     encode: Optional[Callable[[Any], Any]] = None,
                     decode: Optional[Callable[[Any], Any]] = None) -> Tuple[Any, bool]:
        """``(value, from_cache)``: the cached entry, else ``fn()`` stored under ``key``.

        ``ttl`` is a lifetime (``None`` = never expires) or a callable of the
        fetched value; a resolved ttl ``<= 0`` skips the put. ``encode`` turns
        the value into JSON records for the cache and ``decode`` turns cached
        records back (both identity by default). With ``net`` (a NetClient),
        concurrent callers of one key share a single ``fn()`` -- a fetch of
        several requests (a paged query) is deduped as
        a whole, which per-URL deduplication cannot do.
        """
        cached = self.get(key)
        if cached is not None:
            return (decode(cached) if decode else cached), True

        def load():
            again = self.get(key)          # a flight that just finished cached it
            if again is not None:
                return (decode(again) if decode else again), True
            value = fn()
            life = self.default_ttl if ttl is _DEFAULT else (ttl(value) if callable(ttl) else ttl)
            if life is None or life > 0:
                self.put(key, encode(value) if encode else value, ttl=life)
            return value, False

        flight = getattr(net, "single_flight", None)     # absent on test doubles
        return load() if flight is None else flight(f"meta|{key}", load)

    def delete(self, key: str) -> None:
        self.store.delete("meta", key)

    def put(self, key: str, records: List[dict], ttl=_DEFAULT) -> None:
        payload = json.dumps(records).encode()
        self.store.put("meta", key, payload, ttl=self.default_ttl if ttl is _DEFAULT else ttl)
