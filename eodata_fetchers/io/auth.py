"""Credential / token providers, with caching until near-expiry.

Requesting a fresh token per call can itself trip rate limits, so every
provider caches its token and only refreshes when close to expiry. Credentials
are read from the environment (or a ``.env`` already loaded by the app); nothing
here prompts or stores secrets to disk.

Implemented here: Planetary Computer asset signing.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

from loguru import logger

from ..core.errors import AuthError, EODataError, TransientNetwork

_now = time.time


@dataclass
class _Cached:
    value: str
    expires_at: float


class _CredsMissing(AuthError):
    """Credentials absent from the environment: cheap to re-check, so never remembered."""


class TokenProvider:
    """Base: caches a token and refreshes near expiry.

    A failed fetch is remembered too (``AuthError`` for ``auth_backoff_s``, anything
    else for ``transient_backoff_s``) and re-raised without a request, so a wrong
    secret or an identity-service outage costs one token request, not one per block
    read. Missing credentials are not remembered: the environment may change.
    """

    auth_backoff_s = 300.0
    transient_backoff_s = 30.0

    def __init__(self, refresh_margin_s: float = 60.0):
        self._cache: Optional[_Cached] = None
        self._failed: Optional[tuple] = None          # (exception, until)
        self._lock = threading.Lock()
        self._margin = refresh_margin_s

    def _fetch(self) -> _Cached:  # pragma: no cover - overridden
        raise NotImplementedError

    def token(self) -> str:
        with self._lock:
            if self._cache is None or _now() >= self._cache.expires_at - self._margin:
                if self._failed is not None:
                    exc, until = self._failed
                    if _now() < until:
                        raise type(exc)(f"{exc} (cached, retry in {until - _now():.0f} s)")
                    self._failed = None
                try:
                    self._cache = self._fetch()
                except _CredsMissing:
                    raise
                except EODataError as e:
                    hold = self.auth_backoff_s if isinstance(e, AuthError) else self.transient_backoff_s
                    self._failed = (e, _now() + hold)
                    raise
            return self._cache.value


# --------------------------------------------------------------------------- #
# Planetary Computer — asset URL signing (not a bearer token)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Planetary Computer SAS tokens, shared across processes
# --------------------------------------------------------------------------- #
# A PC blob read needs a SAS token for its storage container (about an hour valid). The planetary_computer SDK caches
# tokens per PROCESS and requests them with up to 10 retries honouring Retry-After and no network timeout. Anonymous
# token requests are rate-limited (HTTP 429 "Try again in 44 seconds" after ~10 quick requests),
# so a fetch server with many worker processes exhausts the quota and single reads wait out minutes of retries.
# Here every process of a host (or of the cluster: EODATA_PC_TOKEN_DIR on a shared filesystem)
# shares ONE token per container through a small JSON file under a POSIX lock; the request itself has a deadline and
# a capped Retry-After.
PC_TOKEN_TIMEOUT_S = (10.0, 30.0)          # connect, read
PC_TOKEN_ATTEMPTS = 4
PC_TOKEN_MAX_WAIT_S = 60.0                 # longest Retry-After / backoff honoured per attempt
PC_TOKEN_MIN_TTL_S = 300.0                 # refresh a shared token this long before it expires


def _pc_token_dir():
    import tempfile
    from pathlib import Path
    d = Path(os.environ.get("EODATA_PC_TOKEN_DIR") or (Path(tempfile.gettempdir()) / f"eodata_pc_tokens_{os.getuid()}"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _install_shared_pc_tokens(pc) -> None:
    """Replace planetary_computer.sas.get_token (what pc.sign uses) with the shared, bounded version."""
    import fcntl
    import json
    import requests
    sas = pc.sas
    if getattr(sas.get_token, "_eodata_shared", False):
        return

    def _load(path):
        try:
            tok = sas.SASToken(**json.loads(path.read_text()))
            return tok if tok.ttl() > PC_TOKEN_MIN_TTL_S else None
        except Exception:  # noqa: BLE001 - missing, partial or expired
            return None

    def _request(url, headers):
        last = None
        for attempt in range(PC_TOKEN_ATTEMPTS):
            try:
                r = requests.get(url, headers=headers, timeout=PC_TOKEN_TIMEOUT_S)
            except requests.RequestException as e:
                last = e; wait = min(PC_TOKEN_MAX_WAIT_S, 2.0 ** attempt)
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                last = RuntimeError(f"PC token {r.status_code}: {r.text[:200]}")
                try:
                    wait = float(r.headers.get("Retry-After"))
                except (TypeError, ValueError):
                    wait = 2.0 ** attempt
                wait = min(PC_TOKEN_MAX_WAIT_S, wait)
            logger.warning(f"PC SAS token request {url} failed ({last}); attempt {attempt + 1}/{PC_TOKEN_ATTEMPTS}, waiting {wait:.0f} s")
            if attempt + 1 < PC_TOKEN_ATTEMPTS:
                time.sleep(wait)
        raise TransientNetwork(f"PC SAS token for {url} not obtained after {PC_TOKEN_ATTEMPTS} attempts: {last}")

    def get_token(account_name, container_name, retry_total=None, retry_backoff_factor=None):
        settings = sas.Settings.get()
        url = f"{settings.sas_url}/{account_name}/{container_name}"
        tok = sas.TOKEN_CACHE.get(url)
        if tok is not None and tok.ttl() > PC_TOKEN_MIN_TTL_S:
            return tok
        path = _pc_token_dir() / f"{account_name}__{container_name}.json"
        tok = _load(path)
        if tok is None:
            with open(path.with_suffix(".lock"), "a+") as lk:
                fcntl.lockf(lk, fcntl.LOCK_EX)          # one requester per container; the others read its result
                try:
                    tok = _load(path)
                    if tok is None:
                        headers = {"Ocp-Apim-Subscription-Key": settings.subscription_key} if settings.subscription_key else None
                        data = _request(url, headers)
                        tok = sas.SASToken(**data)
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_text(json.dumps(data)); os.replace(tmp, path)
                        logger.info(f"PC SAS token for {account_name}/{container_name} obtained (valid {tok.ttl() / 60:.0f} min), shared in {path}")
                finally:
                    fcntl.lockf(lk, fcntl.LOCK_UN)
        sas.TOKEN_CACHE[url] = tok
        return tok

    get_token._eodata_shared = True
    sas.get_token = get_token


class PCSigner:
    """Signs Planetary Computer asset hrefs.

    Uses the ``planetary-computer`` package. An optional subscription key
    (``PC_SDK_SUBSCRIPTION_KEY``) raises the signing rate limit.

    Construction is deliberately inert: the import is deferred to first use so
    that a missing optional dependency surfaces as a fail-over at *this* source
    rather than an exception while the modality is still being assembled.
    """

    def __init__(self):
        self._pc = None
        self._key = os.environ.get("PC_SDK_SUBSCRIPTION_KEY")
        self._lock = threading.Lock()
        # The package keeps its tokens in a plain dict: threads signing their
        # first href at once would each request a token for the same container.
        self._sign_lock = threading.Lock()

    def __getstate__(self):
        # AssetRefs carry their signer, and refs get pickled (DataLoader
        # workers). Nothing to send: not the locks or the module, and not the
        # subscription key (a pickle may land on disk); the copy reads the env.
        return {}

    def __setstate__(self, state):
        self.__init__()

    def _module(self):
        with self._lock:
            if self._pc is None:
                try:
                    import planetary_computer
                except ImportError as e:
                    raise AuthError(
                        "planetary-computer package not installed"
                    ) from e
                if self._key:
                    try:
                        planetary_computer.set_subscription_key(self._key)
                    except Exception as e:  # pragma: no cover
                        logger.warning(f"PC subscription key rejected: {e}")
                _install_shared_pc_tokens(planetary_computer)
                self._pc = planetary_computer
            return self._pc

    def sign(self, href: str) -> str:
        pc = self._module()
        try:
            with self._sign_lock:          # microseconds once the container's token is held
                return pc.sign(href)
        except Exception as e:  # pragma: no cover
            raise AuthError(f"PC signing failed: {e}") from e

    def sign_item(self, item):
        return self._module().sign(item)
