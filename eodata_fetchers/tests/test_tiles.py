"""Offline tests for WMTS discovery + TileReader (fake tile server)."""
from __future__ import annotations

import datetime as _dt
import io as _io

import numpy as np

import pytest
from PIL import Image

from eodata_fetchers.cache.simple_caches import TileCache
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.core.geometry import resolve_target_grid
from eodata_fetchers.core.types import ImageRequest, Provenance
from eodata_fetchers.discovery.base import DiscoveryQuery
from eodata_fetchers.discovery.wmts import WmtsDiscovery, resolve_date
from eodata_fetchers.io.tiles import TileReader


# --------------------------------------------------------------------------- #
# resolve_date
# --------------------------------------------------------------------------- #
def test_resolve_date_instant():
    assert resolve_date(_dt.datetime(2024, 7, 15, 10)) == "2024-07-15"


def test_resolve_date_range_uses_end():
    assert resolve_date((_dt.datetime(2024, 7, 1), _dt.datetime(2024, 7, 31))) == "2024-07-31"


def test_resolve_date_none_is_recent():
    d = resolve_date(None, fallback_lag_days=2)
    assert len(d) == 10 and d.count("-") == 2


# --------------------------------------------------------------------------- #
# WmtsDiscovery
# --------------------------------------------------------------------------- #
def test_wmts_discovery_fills_time():
    disc = WmtsDiscovery(
        "gibs.test", "https://x/{time}/{z}/{y}/{x}.jpg", max_zoom=9,
    )
    refs = disc.discover(DiscoveryQuery(
        bbox=(7.9, 47.3, 8.0, 47.4), time=_dt.datetime(2024, 7, 15)))
    assert len(refs) == 1
    r = refs[0]
    assert r.assets["tile"] == "https://x/2024-07-15/{z}/{y}/{x}.jpg"
    assert r.props["max_zoom"] == 9
    assert r.crs == "EPSG:3857"


def test_wmts_discovery_no_time():
    disc = WmtsDiscovery("a", "https://x/{z}/{x}/{y}.png", has_time=False)
    r = disc.discover(DiscoveryQuery(bbox=(7.9, 47.3, 8.0, 47.4)))[0]
    assert r.assets["tile"] == "https://x/{z}/{x}/{y}.png"
    assert r.datetime is None


# --------------------------------------------------------------------------- #
# TileReader with a fake NetClient
# --------------------------------------------------------------------------- #
class FakeNet:
    """Returns a solid-color tile whose hue encodes (x,y) so mosaicking is checkable."""

    def __init__(self):
        self.calls = 0

    def get_bytes(self, url, *, host_key, flight_key=None, **kw):
        self.calls += 1
        # encode tile x into R, y into G from the URL path .../z/x/y.png-ish
        parts = url.rstrip(".png").rstrip(".jpg").split("/")
        x, y = int(parts[-2]), int(parts[-1])
        im = Image.new("RGB", (256, 256), (x % 256, y % 256, 100))
        buf = _io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()


def _reader(tmp_path):
    store = CacheStore(tmp_path / "c")
    return TileReader(FakeNet(), TileCache(store), host_key="test"), store


def test_tile_reader_produces_target_grid(tmp_path):
    reader, _ = _reader(tmp_path)
    disc = WmtsDiscovery("test", "https://x/{time}/{z}/{x}/{y}.png", max_zoom=12,
                         has_time=False)
    # NB template order: our reader formats {z}/{x}/{y}; fake parses last two as x,y
    disc = WmtsDiscovery("test", "https://x/{z}/{x}/{y}.png", max_zoom=12, has_time=False)
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=1000.0, gsd=30.0, crs="webmercator")
    grid = resolve_target_grid(req)
    ref = disc.discover(DiscoveryQuery(bbox=(8.53, 47.36, 8.56, 47.39)))[0]
    prov = Provenance("test", "test")
    stack = reader.read(ref, ["R", "G", "B"], grid, prov)
    assert stack.crs == "EPSG:3857"
    assert set(stack.bands) == {"R", "G", "B"}
    assert prov.cache["misses"] > 0


def test_tile_reader_uses_cache_on_second_read(tmp_path):
    reader, _ = _reader(tmp_path)
    disc = WmtsDiscovery("test", "https://x/{z}/{x}/{y}.png", max_zoom=12, has_time=False)
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=1000.0, gsd=30.0, crs="webmercator")
    grid = resolve_target_grid(req)
    ref = disc.discover(DiscoveryQuery(bbox=(8.53, 47.36, 8.56, 47.39)))[0]

    p1 = Provenance("t", "t")
    reader.read(ref, ["R", "G", "B"], grid, p1)
    n1 = reader.net.calls
    p2 = Provenance("t", "t")
    reader.read(ref, ["R", "G", "B"], grid, p2)
    assert reader.net.calls == n1              # no new network calls
    assert p2.cache["hits"] > 0 and p2.cache["misses"] == 0


def test_tile_reader_zoom_respects_max(tmp_path):
    reader, _ = _reader(tmp_path)
    disc = WmtsDiscovery("test", "https://x/{z}/{x}/{y}.png", max_zoom=3, has_time=False)
    # demand very fine gsd -> would want high zoom, but max_zoom caps it
    req = ImageRequest(lat=0.0, lon=0.0, radius_m=100.0, gsd=1.0, crs="webmercator")
    grid = resolve_target_grid(req)
    ref = disc.discover(DiscoveryQuery(bbox=(-0.01, -0.01, 0.01, 0.01)))[0]
    prov = Provenance("t", "t")
    stack = reader.read(ref, ["R", "G", "B"], grid, prov)
    # at z<=3 near equator the whole AOI fits in one tile
    assert reader.net.calls <= 4
    assert stack.crs == "EPSG:3857"


# --------------------------------------------------------------------------- #
# Missing tiles: one 404 must not sink the mosaic, but an all-404 layer/date
# must fail over rather than returning a black image.
# --------------------------------------------------------------------------- #
class Missing404Net(FakeNet):
    """Like FakeNet, but 404s on the tiles whose (x, y) is in ``missing``."""

    def __init__(self, missing="some"):
        super().__init__()
        self.missing = missing
        self.served = 0

    def get_bytes(self, url, *, host_key, flight_key=None, **kw):
        from eodata_fetchers.core.errors import NoCoverage

        self.calls += 1
        parts = url.rstrip(".png").rstrip(".jpg").split("/")
        x, y = int(parts[-2]), int(parts[-1])
        if self.missing == "all" or (x + y) % 2 == 0:
            raise NoCoverage(f"{url}: HTTP 404")
        self.served += 1
        return super().get_bytes(url, host_key=host_key, flight_key=flight_key, **kw)


def _reader_with(net, tmp_path):
    return TileReader(net, TileCache(CacheStore(tmp_path / "c")), host_key="test")


def _grid_and_ref(max_zoom=12, radius_m=20000.0, gsd=100.0):
    """A multi-tile AOI by default, so partial-coverage cases are reachable."""
    disc = WmtsDiscovery("test", "https://x/{z}/{x}/{y}.png", max_zoom=max_zoom,
                         has_time=False)
    req = ImageRequest(lat=47.376, lon=8.548, radius_m=radius_m, gsd=gsd,
                       crs="webmercator")
    ref = disc.discover(DiscoveryQuery(bbox=(8.53, 47.36, 8.56, 47.39)))[0]
    return resolve_target_grid(req), ref


def test_tile_reader_tolerates_some_missing_tiles(tmp_path):
    net = Missing404Net("some")
    reader = _reader_with(net, tmp_path)
    grid, ref = _grid_and_ref()
    prov = Provenance("t", "t")

    stack = reader.read(ref, ["R", "G", "B"], grid, prov)

    assert net.calls > 1, "test needs a multi-tile mosaic to be meaningful"
    assert 0 < net.served < net.calls                   # partial coverage
    assert set(stack.bands) == {"R", "G", "B"}
    assert prov.cache["missing_tiles"] > 0
    assert any("unavailable" in w for w in prov.warnings)


def test_tile_reader_all_tiles_missing_fails_over(tmp_path):
    from eodata_fetchers.core.errors import NoCoverage

    reader = _reader_with(Missing404Net("all"), tmp_path)
    grid, ref = _grid_and_ref()
    with pytest.raises(NoCoverage):
        reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))


def test_tile_reader_clean_read_records_no_missing(tmp_path):
    reader, _ = _reader(tmp_path)
    grid, ref = _grid_and_ref()
    prov = Provenance("t", "t")
    reader.read(ref, ["R", "G", "B"], grid, prov)
    assert "missing_tiles" not in prov.cache
    assert prov.warnings == []


# --------------------------------------------------------------------------- #
# Tile-count ceiling: tile count grows with the square of the AOI side, so a
# plausible radius_m can silently become thousands of requests.
# --------------------------------------------------------------------------- #
class RefusingNet(FakeNet):
    def get_bytes(self, *a, **kw):
        raise AssertionError("no request should be issued past the tile limit")


def test_tile_reader_refuses_oversized_request_before_any_call(tmp_path):
    from eodata_fetchers.core.errors import RequestTooLarge

    reader = TileReader(RefusingNet(), TileCache(CacheStore(tmp_path / "c")),
                        host_key="test", max_tiles=4)
    grid, ref = _grid_and_ref(max_zoom=18, radius_m=20000.0, gsd=10.0)
    with pytest.raises(RequestTooLarge, match="tile limit"):
        reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))


def test_tile_limit_is_failover_not_terminal(tmp_path):
    """A tile source giving up must leave the next source a turn."""
    from eodata_fetchers.core.errors import FailOverError, RequestTooLarge, TerminalError

    assert issubclass(RequestTooLarge, FailOverError)
    assert not issubclass(RequestTooLarge, TerminalError)


def test_tile_reader_allows_request_at_the_limit(tmp_path):
    net = FakeNet()
    reader = TileReader(net, TileCache(CacheStore(tmp_path / "c")),
                        host_key="test", max_tiles=256)
    grid, ref = _grid_and_ref()
    reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))
    assert 0 < net.calls <= 256


# --------------------------------------------------------------------------- #
# Provenance honesty for tile sources: max_zoom often caps below the request
# (GIBS true-color stops around 250 m), and the result must say so rather than
# claiming the gsd it upsampled to.
# --------------------------------------------------------------------------- #
def test_tile_reader_records_the_true_source_resolution(tmp_path):
    from eodata_fetchers.core.geometry import (
        ground_gsd,
        select_webmercator_zoom,
        webmercator_resolution,
    )

    reader, _ = _reader(tmp_path)
    grid, ref = _grid_and_ref(max_zoom=12)
    prov = Provenance("t", "t")
    reader.read(ref, ["R", "G", "B"], grid, prov)
    # max_zoom is a ceiling, not the choice -- derive the zoom the reader used.
    zoom = min(12, select_webmercator_zoom(47.376, ground_gsd(grid), 256))
    assert prov.source_gsd == pytest.approx(
        webmercator_resolution(47.376, zoom, 256), rel=0.05
    )


def test_capped_zoom_reports_coarse_source_gsd(tmp_path):
    """A fine request against a coarse layer must not claim fine data."""
    reader, _ = _reader(tmp_path)
    grid, ref = _grid_and_ref(max_zoom=6, radius_m=20000.0, gsd=10.0)
    prov = Provenance("t", "t")
    reader.read(ref, ["R", "G", "B"], grid, prov)
    assert prov.source_gsd > 1000.0          # z6 is kilometres per pixel


def test_missing_tiles_produce_a_validity_mask(tmp_path):
    """A missing tile must be distinguishable from real black: masked invalid,
    and the bands become float so Warp drops the gap instead of bleeding it."""
    import numpy as np
    net = Missing404Net("some")
    reader = _reader_with(net, tmp_path)
    grid, ref = _grid_and_ref()
    stack = reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))
    assert stack.masks and "R" in stack.masks         # mask carried
    m = stack.masks["R"]
    assert m.dtype == bool and (~m).any() and m.any()  # some invalid, some valid
    assert np.issubdtype(stack.bands["R"].dtype, np.floating)  # NaN-able for Warp
    assert np.isnan(stack.bands["R"][~m]).all()        # gaps are NaN, not 0


def test_full_coverage_stays_uint8_and_unmasked(tmp_path):
    net = FakeNet()
    reader = _reader_with(net, tmp_path)
    grid, ref = _grid_and_ref()
    stack = reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))
    assert stack.masks == {}                            # nothing missing -> no mask
    assert stack.bands["R"].dtype == __import__("numpy").uint8


def test_tiles_are_fetched_concurrently_and_mosaic_is_unchanged(tmp_path):
    """A frame's tiles are latency-bound round-trips, so the reader fetches them in
    parallel; the mosaic must not depend on the number of workers."""
    import threading
    import time as _time

    class SlowNet(FakeNet):
        def __init__(self):
            super().__init__()
            self.in_flight = 0
            self.peak = 0
            self._lock = threading.Lock()

        def get_bytes(self, url, *, host_key, flight_key=None, **kw):
            with self._lock:
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                _time.sleep(0.02)
                return super().get_bytes(url, host_key=host_key, flight_key=flight_key, **kw)
            finally:
                with self._lock:
                    self.in_flight -= 1

    grid, ref = _grid_and_ref()
    serial_net = SlowNet()
    serial = TileReader(serial_net, TileCache(CacheStore(tmp_path / "a")), host_key="test", tile_workers=1)
    prov1 = Provenance("test", "test")
    s1 = serial.read(ref, ["R", "G", "B"], grid, prov1)
    par_net = SlowNet()
    par = TileReader(par_net, TileCache(CacheStore(tmp_path / "b")), host_key="test", tile_workers=8)
    prov2 = Provenance("test", "test")
    s2 = par.read(ref, ["R", "G", "B"], grid, prov2)
    assert serial_net.calls == par_net.calls > 1
    assert serial_net.peak == 1 and par_net.peak > 1
    assert prov1.cache["misses"] == prov2.cache["misses"] == par_net.calls
    for b in ("R", "G", "B"):
        assert np.array_equal(s1.bands[b], s2.bands[b])


# --------------------------------------------------------------------------- #
# Blank tiles: some servers say "no data here" with a 200 and a solid fill
# (pure white, say). Opt-in per reader.
# --------------------------------------------------------------------------- #
class BlankNet(FakeNet):
    """Serves a pure-white tile where (x + y) is even (or everywhere)."""

    def __init__(self, blank="some"):
        super().__init__()
        self.blank = blank

    def get_bytes(self, url, *, host_key, flight_key=None, **kw):
        parts = url.rstrip(".png").rstrip(".jpg").split("/")
        x, y = int(parts[-2]), int(parts[-1])
        if self.blank == "all" or (x + y) % 2 == 0:
            self.calls += 1
            buf = _io.BytesIO()
            Image.new("RGB", (256, 256), (255, 255, 255)).save(buf, format="PNG")
            return buf.getvalue()
        return super().get_bytes(url, host_key=host_key, flight_key=flight_key, **kw)


def _blank_reader(net, tmp_path, blank_rgb=(255, 255, 255)):
    return TileReader(net, TileCache(CacheStore(tmp_path / "c")), host_key="test",
                      blank_rgb=blank_rgb)


def test_blank_tiles_are_masked_like_missing_ones(tmp_path):
    reader = _blank_reader(BlankNet("some"), tmp_path)
    grid, ref = _grid_and_ref()
    prov = Provenance("t", "t")
    stack = reader.read(ref, ["R", "G", "B"], grid, prov)
    m = stack.masks["R"]
    assert (~m).any() and m.any()
    assert prov.cache["missing_tiles"] > 0
    # the masked pixels are exactly the white ones
    assert np.isnan(stack.bands["R"][~m]).all()
    assert (stack.bands["R"][m] < 255).all()


def test_all_blank_mosaic_is_no_coverage(tmp_path):
    from eodata_fetchers.core.errors import NoCoverage

    reader = _blank_reader(BlankNet("all"), tmp_path)
    grid, ref = _grid_and_ref()
    with pytest.raises(NoCoverage, match="blank"):
        reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))


def test_blank_tile_is_cached_and_still_masked_on_a_hit(tmp_path):
    net = BlankNet("some")
    reader = _blank_reader(net, tmp_path)
    grid, ref = _grid_and_ref()
    reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))
    n = net.calls
    prov = Provenance("t", "t")
    stack = reader.read(ref, ["R", "G", "B"], grid, prov)
    assert net.calls == n                      # no refetch of blank tiles
    assert prov.cache["missing_tiles"] > 0 and (~stack.masks["R"]).any()


def test_white_tiles_are_data_without_blank_rgb(tmp_path):
    """By default a white tile is real data (snow, cloud)."""
    reader = _blank_reader(BlankNet("all"), tmp_path, blank_rgb=None)
    grid, ref = _grid_and_ref()
    stack = reader.read(ref, ["R", "G", "B"], grid, Provenance("t", "t"))
    assert stack.masks == {} and (stack.bands["R"] == 255).all()


def test_tile_reader_leaves_scene_dates_to_the_pipeline(tmp_path):
    """The pipeline records each served scene's date; a reader overwriting the
    list would duplicate the date of a single read and lose all but the last scene
    of a composite."""
    reader, _ = _reader(tmp_path)
    grid, ref = _grid_and_ref()
    prov = Provenance("t", "t", datetimes=[_dt.datetime(2020, 1, 1)])
    reader.read(ref, ["R", "G", "B"], grid, prov)
    assert prov.datetimes == [_dt.datetime(2020, 1, 1)]


def test_one_pixel_blank_edge_line_is_repaired():
    """Tiles sometimes carry a 1-px white column on one edge (a seam)."""
    arr = np.full((3, 8, 8), 60, dtype=np.uint8)
    arr[:, :, 0] = 255                                   # left column white
    arr[:, -1, :] = 255                                  # bottom row white
    blank = (arr == 255).all(axis=0)
    out = TileReader._repair_blank_edges(arr, blank)
    assert (out == 60).all()
    assert (arr[:, :, 0] == 255).all()                   # input not mutated


def test_deep_blank_region_is_not_repaired():
    """A coverage edge runs deeper than one pixel: leave it to the mask."""
    arr = np.full((3, 8, 8), 60, dtype=np.uint8)
    arr[:, :, :3] = 255
    blank = (arr == 255).all(axis=0)
    out = TileReader._repair_blank_edges(arr, blank)
    assert (out[:, :, :3] == 255).all()


def _dist_white(arr):
    return np.abs(arr.astype(np.int16) - 255).max(axis=0)


def test_partial_tile_fill_is_masked_per_pixel():
    """A coverage boundary through a tile: the outside (border-touching, uniform
    white) is fill, plus a few px of JPEG ringing; the imagery is kept."""
    arr = np.full((3, 64, 64), 90, dtype=np.uint8)
    arr[:, :40, :] = 255                                  # top 40 rows: outside
    arr[:, 40:42, :] = 200                                # ringing at the edge
    fill = TileReader._blank_fill(_dist_white(arr), 4)
    assert fill is not None
    assert fill[:42].all() and not fill[45:].any()


def test_small_or_interior_white_is_not_fill():
    arr = np.full((3, 64, 64), 90, dtype=np.uint8)
    arr[:, 20:40, 20:40] = 255                            # white roof, interior
    arr[:, 0:6, 0:6] = 255                                # small, at the corner
    assert TileReader._blank_fill(_dist_white(arr), 4) is None


def test_partial_tiles_are_masked_in_the_mosaic(tmp_path):
    class HalfNet(FakeNet):
        def get_bytes(self, url, *, host_key, flight_key=None, **kw):
            self.calls += 1
            a = np.full((256, 256, 3), 70, dtype=np.uint8)
            a[:100] = 255
            buf = _io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            return buf.getvalue()

    reader = _blank_reader(HalfNet(), tmp_path)
    grid, ref = _grid_and_ref()
    prov = Provenance("t", "t")
    stack = reader.read(ref, ["R", "G", "B"], grid, prov)
    m = stack.masks["R"]
    assert prov.cache["partial_tiles"] > 0 and "missing_tiles" not in prov.cache
    assert 0.3 < (~m).mean() < 0.5                       # ~100/256 of each tile
    assert (stack.bands["R"][m] == 70).all()
