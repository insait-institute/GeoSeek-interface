"""Scene selection: which scene a request actually gets, and why.

``time=None`` and an explicit ``time`` are different questions — "the current
picture" vs "the best scene in this window" — and ranking them the same way
would make ``time=None`` return whichever scene happened to be clearest, however old.
"""
from __future__ import annotations

import datetime as _dt

import pytest
from shapely.geometry import box

from eodata_fetchers.core.timespec import normalize_timespec
from eodata_fetchers.core.types import AssetRef, StorageKind
from eodata_fetchers.discovery.base import (
    LATEST,
    LEAST_CLOUD,
    rank_best_scene,
    strategy_for,
)


def _scene(name, day, cloud):
    return AssetRef(name, "src", _dt.datetime(2024, 6, day), box(0, 0, 1, 1),
                    "EPSG:32632", 10.0, {"gray": "x"}, StorageKind.HTTP,
                    props={"eo:cloud_cover": float(cloud)})


# old-and-clear vs new-and-cloudy: the case where the strategies disagree
OLD_CLEAR = _scene("old-clear", 1, 0.0)
NEW_CLOUDY = _scene("new-cloudy", 20, 40.0)
SCENES = [OLD_CLEAR, NEW_CLOUDY]


def test_least_cloud_prefers_the_clearest_scene():
    assert rank_best_scene(SCENES, strategy=LEAST_CLOUD)[0].id == "old-clear"


def test_latest_prefers_the_most_recent_scene():
    assert rank_best_scene(SCENES, strategy=LATEST)[0].id == "new-cloudy"


def test_latest_breaks_ties_on_cloud():
    same_day = [_scene("cloudy", 5, 60.0), _scene("clear", 5, 1.0)]
    assert rank_best_scene(same_day, strategy=LATEST)[0].id == "clear"


def test_cloud_filter_applies_under_both_strategies():
    for strategy in (LEAST_CLOUD, LATEST):
        kept = rank_best_scene(SCENES, max_cloud=10.0, strategy=strategy)
        assert [a.id for a in kept] == ["old-clear"]


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        rank_best_scene(SCENES, strategy="whatever")


def test_strategy_follows_the_request_time():
    assert strategy_for(None) == LATEST
    assert strategy_for(_dt.datetime(2024, 6, 1)) == LEAST_CLOUD
    assert strategy_for((_dt.datetime(2024, 6, 1), _dt.datetime(2024, 6, 30))) == LEAST_CLOUD


# --------------------------------------------------------------------------- #
# Shared time semantics
# --------------------------------------------------------------------------- #
def test_timespec_none():
    assert normalize_timespec(None) is None


def test_timespec_range_passes_through():
    rng = (_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31))
    assert normalize_timespec(rng) == rng


def test_timespec_instant_becomes_a_symmetric_window():
    lo, hi = normalize_timespec(_dt.datetime(2024, 7, 15, 12))
    assert lo == _dt.datetime(2024, 7, 14, 12)
    assert hi == _dt.datetime(2024, 7, 16, 12)


