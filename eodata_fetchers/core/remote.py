"""The client of a fetch server (:mod:`.server`): a context whose calls run in the server process.

With ``EODATA_SERVER`` set, :func:`~.context.default_context` returns a :class:`RemoteContext`, so the public calls
need no change: ``eo.sentinel2_rgb(...)``, ``eo.inventory(...)``,
``eo.cloud_over_bbox(...)``, ``eo.prefetch(...)`` and ``eo.prefetch_event(...)`` all run on the server, under its
budget and its cache. ``EODATA_SERVER`` is ``host:port`` (or ``http://host:port``), or the path of the file the
server writes its address to; the file is read again whenever the server cannot be reached, so a server restarted
on another node is found. The token is ``EODATA_SERVER_TOKEN``, or the file ``EODATA_SERVER_TOKEN_FILE`` names
(default ``~/.config/eodata_fetchers/server_token``).

What only a local context has (``get_modality``, ``plan``, the caches, ``net``) is not served: build a local
:class:`~.context.FetcherContext` for that, or put the setting in the server's ``--context`` factory.
"""
from __future__ import annotations

import os
import pickle
import threading
import time
from pathlib import Path
from typing import Optional

import requests

from .errors import AuthError, TransientNetwork
from .types import ImageRequest

CONNECT_TIMEOUT_S = 10.0
WAIT_CHUNK_S = 300.0           # a long wait is several requests of at most this long


def _read_address(spec: str) -> str:
    """``spec`` as a base URL: an address as given, or the address in the file ``spec`` names."""
    s = spec.strip()
    if s.startswith(("/", "~", ".")):
        try:
            s = Path(s).expanduser().read_text().strip()
        except FileNotFoundError:
            raise TransientNetwork(f"fetch server address file {spec} not found: is the server running?") from None
    return s if s.startswith(("http://", "https://")) else f"http://{s}"


class RemotePrefetchHandle:
    """A server-side prefetch job, with :class:`~.prefetch.PrefetchHandle`'s ``wait`` / ``cancel`` / ``done``."""

    def __init__(self, ctx: "RemoteContext", gid: str):
        self._ctx = ctx
        self.id = gid
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True
        self._ctx._call("cancel", self.id)

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def wait(self, timeout: Optional[float] = None) -> None:
        """Until done or ``timeout``; a strict prefetch's failure is raised here."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            chunk = WAIT_CHUNK_S if deadline is None else min(WAIT_CHUNK_S, max(0.0, deadline - time.monotonic()))
            if self._ctx._call("wait", self.id, chunk) or (deadline is not None and time.monotonic() >= deadline):
                return

    def done(self) -> bool:
        return self._ctx._call("done", self.id)


class RemoteContext:
    """Stands in for a :class:`~.context.FetcherContext`; every call is one request to the fetch server."""

    remote = True

    def __init__(self, address: str, token: Optional[str] = None, *, attribution: bool = False,
                 timeout_s: Optional[float] = None):
        """``address``: ``host:port``, a URL, or an address file (see the module doc). ``timeout_s`` bounds one
        call, queueing on the server included (default ``EODATA_SERVER_TIMEOUT_S``, else 1 h)."""
        from .server import read_token
        self._address = address
        self._url = _read_address(address)
        self._token = token or read_token()
        if not self._token:
            raise AuthError("no fetch-server token: set EODATA_SERVER_TOKEN or EODATA_SERVER_TOKEN_FILE")
        self.attribution = attribution
        env_timeout = os.environ.get("EODATA_SERVER_TIMEOUT_S")
        self.timeout_s = timeout_s if timeout_s is not None else float(env_timeout or 3600.0)
        self._local = threading.local()          # one requests.Session per thread

    @classmethod
    def from_env(cls) -> "RemoteContext":
        return cls(os.environ["EODATA_SERVER"])

    # -- transport --------------------------------------------------------- #
    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
        return s

    def _post(self, body: bytes) -> requests.Response:
        return self._session().post(self._url, data=body, timeout=(CONNECT_TIMEOUT_S, self.timeout_s),
                                    headers={"Authorization": f"Bearer {self._token}",
                                             "Content-Type": "application/octet-stream"})

    def _drop_session(self) -> None:
        """Close this thread's connection: after a call that did not complete (timeout, interruption, error) the
        socket may still carry the server's late answer, and a request sent on it would queue behind that call."""
        s = getattr(self._local, "session", None)
        self._local.session = None
        if s is not None:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def _call(self, op: str, *args, **kwargs):
        body = pickle.dumps((op, args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
        try:
            status, value = self._call_once(body)
        except BaseException:                    # the call did not complete: never reuse its connection
            self._drop_session()
            raise
        if status == "err":                      # an answer from the server (the connection is healthy)
            raise value
        return value

    def _call_once(self, body: bytes):
        try:
            try:
                resp = self._post(body)
            except requests.ConnectionError:
                url = _read_address(self._address)
                if url == self._url:
                    raise
                self._url = url                  # the server moved (a restart on another node): try it there
                resp = self._post(body)
        except requests.RequestException as exc:
            raise TransientNetwork(f"fetch server {self._url}: {exc}") from exc
        if resp.status_code == 403:
            raise AuthError(f"fetch server {self._url} refused the token")
        if resp.status_code != 200:
            raise TransientNetwork(f"fetch server {self._url}: HTTP {resp.status_code}")
        return pickle.loads(resp.content)

    # -- the calls --------------------------------------------------------- #
    def fetch(self, modality: str, req: ImageRequest, variant: Optional[str] = None):
        return self._call("fetch", modality, req, variant)

    def inventory(self, lat: float, lon: float, radius_m: float, **kw):
        return self._call("inventory", lat, lon, radius_m, **kw)

    def cloud_over_bbox(self, asset, bbox, **kw):
        return self._call("cloud_over_bbox", asset, bbox, **kw)

    def prefetch(self, modality: str, requests, variant: Optional[str] = None,
                 *, background: bool = True, radius_factor: Optional[float] = None,
                 strict: bool = False) -> RemotePrefetchHandle:
        """Queue a batch on the server at background priority; ``background=False`` also waits for it (and, when
        ``strict``, raises its failure)."""
        h = RemotePrefetchHandle(self, self._call("prefetch", modality, list(requests), variant,
                                                  radius_factor=radius_factor, strict=strict))
        if not background:
            h.wait()
        return h

    def prefetch_event(self, lat, lon, radius_m, *, modalities, time_window=None,
                       max_scenes_per_modality=3, radius_factor=None, gsd=None,
                       background=True) -> RemotePrefetchHandle:
        h = RemotePrefetchHandle(self, self._call(
            "prefetch_event", lat, lon, radius_m, modalities=list(modalities), time_window=time_window,
            max_scenes_per_modality=max_scenes_per_modality, radius_factor=radius_factor, gsd=gsd))
        if not background:
            h.wait()
        return h

    def server_stats(self) -> dict:
        """The server's queues and workers (``queued_fetch``, ``running_prefetch``, ...)."""
        return self._call("stats")

    def ping(self) -> bool:
        return self._call("ping") == "pong"

    # -- lifecycle --------------------------------------------------------- #
    def close(self) -> None:
        s = getattr(self._local, "session", None)
        if s is not None:
            s.close()

    def __enter__(self) -> "RemoteContext":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"RemoteContext({self._url})"
