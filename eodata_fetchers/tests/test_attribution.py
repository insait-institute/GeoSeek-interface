"""On-image attribution: off by default, a stamped *copy* on opt-in. No network."""
from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest
from PIL import Image

from eodata_fetchers.core.attribution import provenance_text, stamp
from eodata_fetchers.core.context import FetcherContext
from eodata_fetchers.core.registry import MODALITIES_REGISTRY, raster_modality
from eodata_fetchers.core.spec import SourcePlan
from eodata_fetchers.core.types import FetchResult, Provenance
from tests.test_pipeline import FakeColorize, FakeDiscovery, FakeReader


def _gray(w=512, h=256, v=128):
    return Image.new("RGB", (w, h), (v, v, v))


# --------------------------------------------------------------------------- #
# stamp / text
# --------------------------------------------------------------------------- #
def test_stamp_returns_a_modified_copy_and_leaves_the_input_alone():
    img = _gray()
    before = np.asarray(img).copy()
    out = stamp(img, "© Somebody, CC BY 4.0")
    assert out is not img and out.size == img.size and out.mode == "RGB"
    assert np.array_equal(np.asarray(img), before)          # input untouched
    diff = np.any(np.asarray(out) != before, axis=-1)
    assert diff.any()
    rows, cols = np.nonzero(diff)
    # bottom-right by default: the strip sits in the lower-right corner only
    assert rows.min() > img.height // 2 and cols.min() > 0
    assert rows.max() == img.height - 1 or rows.max() >= img.height - 3


@pytest.mark.parametrize("position", ["top-left", "top-right", "bottom-left"])
def test_stamp_positions(position):
    out = np.asarray(stamp(_gray(), "credit", position=position))
    rows, cols = np.nonzero(np.any(out != 128, axis=-1))
    assert (rows.max() < 128) == position.startswith("top")
    assert (cols.min() == 0) == position.endswith("left")


def test_stamp_empty_text_is_an_unmodified_copy():
    img = _gray()
    out = stamp(img, "")
    assert out is not img and np.array_equal(np.asarray(out), np.asarray(img))


def test_long_text_still_fits_on_a_small_image():
    out = stamp(_gray(128, 128), "A long credit line naming several providers and a user community · 2024-05-01")
    assert out.size == (128, 128)


def test_stamp_rejects_unknown_position():
    with pytest.raises(ValueError):
        stamp(_gray(), "x", position="middle")


def test_provenance_text_adds_dates():
    p = Provenance("s", "t", attribution="© NASA",
                   datetimes=[_dt.datetime(2023, 10, 7), _dt.datetime(2020, 7, 29),
                              _dt.datetime(2023, 10, 7, 12)])
    assert provenance_text(p) == "© NASA · 2020-07-29, 2023-10-07"
    many = [_dt.datetime(2024, 1, d) for d in range(1, 6)]
    assert provenance_text(Provenance("s", "t", datetimes=many)) == "2024-01-01 – 2024-01-05"
    assert provenance_text(Provenance("s", "t")) == ""


def test_result_attributed_never_touches_image():
    res = FetchResult(image=_gray(), grid=None,
                      provenance=Provenance("s", "t", attribution="© test"))
    before = np.asarray(res.image).copy()
    stamped = res.attributed()
    assert not np.array_equal(np.asarray(stamped), before)
    assert np.array_equal(np.asarray(res.image), before)


# --------------------------------------------------------------------------- #
# toggles on the public callable
# --------------------------------------------------------------------------- #
def _fake_source(ctx):
    return SourcePlan(id="fake", quality="test", discovery=FakeDiscovery("fake"),
                      reader=FakeReader(128), transforms=[FakeColorize()],
                      bands=["gray"], attribution="© fake provider")


@pytest.fixture
def fake_modality():
    call = raster_modality("_attr_fake", default_gsd=10.0, sources=[_fake_source])
    try:
        yield call
    finally:
        MODALITIES_REGISTRY.pop("_attr_fake", None)


def _stamped(img) -> bool:
    return bool(np.any(np.asarray(img) != 128))


def test_default_is_clean(fake_modality, tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    assert not _stamped(fake_modality(46.0, 8.0, 500.0, size=256, ctx=ctx))


def test_call_kwarg_stamps(fake_modality, tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False)
    assert _stamped(fake_modality(46.0, 8.0, 500.0, size=256, ctx=ctx, attribution=True))


def test_context_default_and_call_override(fake_modality, tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False, attribution=True)
    assert _stamped(fake_modality(46.0, 8.0, 500.0, size=256, ctx=ctx))
    assert not _stamped(fake_modality(46.0, 8.0, 500.0, size=256, ctx=ctx, attribution=False))


def test_result_true_keeps_image_clean_even_when_on(fake_modality, tmp_path):
    ctx = FetcherContext(cache_root=tmp_path / "c", prefetch=False, attribution=True)
    res = fake_modality(46.0, 8.0, 500.0, size=256, ctx=ctx, result=True)
    assert not _stamped(res.image) and _stamped(res.attributed())
