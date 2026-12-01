"""One interpretation of ``TimeSpec``, shared by every discovery backend.

A bare ``datetime`` could be read as a window around it or as "everything up to
this instant". This module is the single rule:

* ``None``              -> no constraint (the source decides; ranking picks)
* ``datetime``          -> a +/-``INSTANT_HALF_WINDOW`` window around it, because
                           no sensor acquires at an exact second
* ``(start, end)``      -> exactly that closed interval
"""
from __future__ import annotations

import datetime as _dt
from typing import Optional, Tuple

from .types import TimeSpec

# Half-width applied to a single instant. Use an explicit (start, end) tuple for
# finer control.
INSTANT_HALF_WINDOW = _dt.timedelta(days=1)

TimeBounds = Optional[Tuple[_dt.datetime, _dt.datetime]]


def normalize_timespec(time: TimeSpec) -> TimeBounds:
    """Resolve a :data:`TimeSpec` to a closed ``(start, end)`` interval, or None."""
    if time is None:
        return None
    if isinstance(time, tuple):
        start, end = time
        return (start, end)
    if isinstance(time, _dt.datetime):
        return (time - INSTANT_HALF_WINDOW, time + INSTANT_HALF_WINDOW)
    raise TypeError(f"unsupported time spec: {time!r}")


def parse_iso(s: str) -> _dt.datetime:
    """``datetime.fromisoformat`` that also takes a trailing ``Z`` (Python 3.10's rejects it). Raises ``ValueError``."""
    return _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def naive_utc(d: _dt.datetime) -> _dt.datetime:
    """``d`` as a naive UTC datetime (an aware one is converted; a naive one is taken as UTC already)."""
    if d.tzinfo is not None:
        return d.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    return d


def normalize_timespec_naive_utc(time: TimeSpec) -> TimeBounds:
    """:func:`normalize_timespec` with both bounds as naive UTC, for comparing against naive catalogue dates."""
    bounds = normalize_timespec(time)
    return None if bounds is None else (naive_utc(bounds[0]), naive_utc(bounds[1]))
