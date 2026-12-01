"""Cache lifetimes that follow how long the cached data can still change.

Most of what this package caches describes a *past* moment: a scene's pixels, a
day's tiles, a search over a window that ended months ago. Once the
provider has finished publishing a period (late ingestion, near-real-time
products replaced by science quality) its data
is settled, and a TTL tuned for live data only forces needless re-fetches.

:func:`settled_ttl` picks the lifetime from the age of the data's end date:
``fresh`` while the period may still change, ``settled`` once it ended more than
``settle_days`` ago. ``FOREVER`` (``None``) means no expiry; size-based LRU GC
still bounds the store.
"""
from __future__ import annotations

import datetime as _dt
from typing import Optional, Union

from ..core.timespec import parse_iso

DAY = 24 * 3600.0
FOREVER: Optional[float] = None

When = Union[_dt.datetime, _dt.date, str, None]


def _as_utc(when: When) -> Optional[_dt.datetime]:
    if when is None or when == "":
        return None
    if isinstance(when, str):
        try:
            when = parse_iso(when)
        except ValueError:
            return None
    if not isinstance(when, _dt.datetime):          # a date
        when = _dt.datetime(when.year, when.month, when.day)
    if when.tzinfo is None:
        return when.replace(tzinfo=_dt.timezone.utc)
    return when.astimezone(_dt.timezone.utc)


def settled_ttl(end: When, *, fresh: Optional[float], settle_days: float,
                settled: Optional[float] = FOREVER,
                now: Optional[_dt.datetime] = None) -> Optional[float]:
    """TTL for an entry describing data up to ``end``.

    ``end=None`` (an open or "latest" query) or an unparseable value counts as
    live and gets ``fresh``.
    """
    end_utc = _as_utc(end)
    if end_utc is None:
        return fresh
    now = now or _dt.datetime.now(_dt.timezone.utc)
    if now - end_utc > _dt.timedelta(days=settle_days):
        return settled
    return fresh
