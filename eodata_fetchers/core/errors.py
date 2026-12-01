"""Error taxonomy for eodata_fetchers.

The distinction that matters is *fail-over* vs. *terminal*:

* A ``FailOverError`` means "this source cannot serve this request right now" —
  the pipeline should advance to the next ``SourcePlan`` in priority order.
* A ``TerminalError`` means the whole request is doomed regardless of source
  (bad AOI, contradictory grid spec) and should be raised to the caller.

``NoDataAvailable`` is the terminal error raised once every source has been
tried and each failed with its own (recorded) reason.
"""
from __future__ import annotations

from typing import Optional


class EODataError(Exception):
    """Base class for every error raised by this package."""


# --------------------------------------------------------------------------- #
# Fail-over errors: recoverable by trying the next source.
# --------------------------------------------------------------------------- #
class FailOverError(EODataError):
    """Base for conditions that should trigger fail-over to the next source."""


class NoCoverage(FailOverError):
    """The source's assets do not cover the requested AOI."""


class NoScenesInWindow(FailOverError):
    """No scenes/granules exist in the requested time window."""


class TooCloudy(FailOverError):
    """Candidate scenes exceed the cloud-cover threshold."""


class RateLimited(FailOverError):
    """The source rate-limited us (HTTP 429 or provider-specific signal).

    ``retry_after`` is seconds to wait before retrying, when the provider
    supplies it (from a ``Retry-After`` header or documented backoff).
    """

    def __init__(self, message: str = "", retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after

    def __reduce__(self):                  # keeps retry_after across a pickle (the fetch server)
        return type(self), (str(self), self.retry_after)


class AuthError(FailOverError):
    """Authentication/authorization failed or credentials are missing.

    Recoverable at the pipeline level (skip this source) but the source is
    typically disabled for the rest of the session and logged loudly.
    """


class Misconfigured(FailOverError):
    """The source is misconfigured (bad endpoint, missing collection, etc.)."""


class TransientNetwork(FailOverError):
    """A transient network failure (timeout, connection reset, 5xx)."""


class RequestTooLarge(FailOverError):
    """Serving this AOI from this source would need an impolite number of requests.

    Fail-over rather than terminal: the request may be perfectly reasonable for a
    different source in the chain (a 40 km AOI is thousands of WMTS tiles but one
    windowed COG read), so the next source still gets a turn.
    """


# --------------------------------------------------------------------------- #
# Terminal errors: the request cannot be satisfied by any source.
# --------------------------------------------------------------------------- #
class TerminalError(EODataError):
    """Base for conditions that doom the request regardless of source."""


class InvalidRequest(TerminalError):
    """The request itself is invalid (bad AOI, contradictory size/gsd, ...)."""


class NoDataAvailable(TerminalError):
    """Every source was tried and each failed.

    ``reasons`` maps ``source_id`` -> the exception that source raised, so the
    caller can see exactly why the whole priority chain came up empty.
    """

    def __init__(self, message: str, reasons: Optional[dict] = None):
        self.reasons = reasons or {}
        self._message = message
        detail = "; ".join(f"{sid}: {exc!r}" for sid, exc in self.reasons.items())
        super().__init__(f"{message} [{detail}]" if detail else message)

    def __reduce__(self):                  # keeps reasons across a pickle (the fetch server)
        return type(self), (self._message, self.reasons)
