"""COG pixel reads go through NetClient.gate under '<provider>:cog'. No network."""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager

import pytest
from pyproj import Transformer

from eodata_fetchers.cache.block_cache import BlockCache, BlockCachePolicy
from eodata_fetchers.cache.store import CacheStore
from eodata_fetchers.core.errors import AuthError, NoCoverage, RateLimited, TransientNetwork
from eodata_fetchers.core.geometry import resolve_target_grid
from eodata_fetchers.core.types import ImageRequest, Provenance
from eodata_fetchers.io.cog import CogWindowReader, MultiResCogReader, cog_host_key
from eodata_fetchers.io.net import HostPolicy, NetClient

from .test_cog_reader import CRS, GSD, H, ORIGIN_X, ORIGIN_Y, W, _asset, cog  # noqa: F401


class RecordingNet:
    def __init__(self):
        self.keys = []

    @contextmanager
    def gate(self, host_key, cost=1.0):
        self.keys.append(host_key)
        yield


def _grid(radius=500.0, gsd=10.0):
    inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(ORIGIN_X + W * GSD / 2, ORIGIN_Y - H * GSD / 2)
    return resolve_target_grid(ImageRequest(lat=lat, lon=lon, radius_m=radius, gsd=gsd))


def _asset_from(path, source_id="pc.sentinel-2-l2a"):
    # provider="" re-derives it from the new source id (replace copies the old one)
    return dataclasses.replace(_asset(path), source_id=source_id, provider="")


def test_host_key_is_the_provider_prefix():
    assert cog_host_key("pc") == "pc:cog"
    assert _asset_from("x.tif").provider == "pc"
    assert _asset_from("x.tif", "a.landsat-c2-l2").provider == "a"
    assert _asset_from("x.tif", "test").provider == "test"


def test_a_declared_provider_keys_the_gate_not_the_id_prefix(cog, tmp_path):
    path, _ = cog
    net = RecordingNet()
    reader = CogWindowReader(BlockCache(CacheStore(tmp_path / "c")), net=net)
    asset = dataclasses.replace(_asset(path), source_id="mirror.sentinel-2-l2a", provider="pc")
    reader.read(asset, ["gray"], _grid(), Provenance("t", "t"))
    assert set(net.keys) == {"pc:cog"}


def test_header_and_each_batched_read_are_gated(cog, tmp_path):
    path, _ = cog
    net = RecordingNet()
    reader = CogWindowReader(BlockCache(CacheStore(tmp_path / "c"), BlockCachePolicy(cell_px=256)),
                             net=net)
    asset = _asset_from(path)
    reader.read(asset, ["gray"], _grid(), Provenance("t", "t"))
    assert net.keys == ["pc:cog", "pc:cog"]          # header open + one batched read
    reader.read(asset, ["gray"], _grid(), Provenance("t", "t"))
    assert len(net.keys) == 2                          # header + cells cached: no traffic


def test_multires_groups_gate_their_headers(cog, tmp_path):
    path, _ = cog
    net = RecordingNet()
    reader = MultiResCogReader(BlockCache(CacheStore(tmp_path / "c")), net=net)
    reader.read(_asset_from(path, "b.imagery"), ["gray"], _grid(), Provenance("t", "t"))
    assert set(net.keys) == {"b:cog"} and len(net.keys) >= 2


def test_reader_without_net_still_works(cog, tmp_path):
    path, _ = cog
    reader = CogWindowReader(BlockCache(CacheStore(tmp_path / "c")))
    stack = reader.read(_asset_from(path), ["gray"], _grid(), Provenance("t", "t"))
    assert stack.shape == (100, 100)


def test_open_breaker_fails_the_read_fast(cog, tmp_path):
    path, _ = cog
    client = NetClient(policies={"pc:cog": HostPolicy(breaker_threshold=1)})
    client._state("pc:cog").breaker.record_failure(cool_s=60)
    reader = CogWindowReader(BlockCache(CacheStore(tmp_path / "c")), net=client)
    with pytest.raises(RateLimited):
        reader.read(_asset_from(path), ["gray"], _grid(), Provenance("t", "t"))


def test_auth_errors_open_the_breaker_but_no_coverage_does_not():
    client = NetClient(default_policy=HostPolicy(rpm=6000, breaker_threshold=2))
    for _ in range(3):
        with pytest.raises(NoCoverage):
            with client.gate("pc:cog"):
                raise NoCoverage("404")
    assert not client._state("pc:cog").breaker.is_open()
    for _ in range(2):
        with pytest.raises(AuthError):
            with client.gate("pc:cog"):
                raise AuthError("403")
    assert client._state("pc:cog").breaker.is_open()


def test_gate_honours_auth_trips_breaker():
    client = NetClient(policies={"cdn": HostPolicy(rpm=6000, breaker_threshold=1,
                                                   auth_trips_breaker=False)})
    for _ in range(3):
        with pytest.raises(AuthError):
            with client.gate("cdn"):
                raise AuthError("403")
    assert not client._state("cdn").breaker.is_open()


def test_one_blip_across_concurrent_cog_reads_leaves_the_breaker_closed():
    from eodata_fetchers.core.context import default_host_policies

    pols = default_host_policies()
    for key, pol in pols.items():
        if key.endswith(":cog"):
            assert pol.breaker_threshold >= pol.max_concurrency, key
    client = NetClient(policies=pols)
    for _ in range(pols["pc:cog"].max_concurrency - 1):
        with pytest.raises(TransientNetwork):
            with client.gate("pc:cog"):
                raise TransientNetwork("connection reset")
    assert not client._state("pc:cog").breaker.is_open()


def test_context_readers_share_its_net_client(tmp_path):
    from eodata_fetchers.core.context import FetcherContext

    with FetcherContext(cache_root=tmp_path / "c") as ctx:
        assert ctx.cog_reader().net is ctx.net
        assert ctx.cog_reader(multi_res=True).net is ctx.net
        assert ctx.gcp_reader().net is ctx.net


def test_missing_cog_header_is_no_coverage_and_spares_the_breaker(cog, tmp_path, monkeypatch):
    # The header open maps its error inside the gate: otherwise the gate
    # would see a raw RasterioIOError and four 404s would open the breaker.
    import rasterio

    from eodata_fetchers.io import cog as cog_mod

    def gone_open(href, *a, **k):
        raise rasterio.errors.RasterioIOError(f"{href}: HTTP response code: 404")

    monkeypatch.setattr(cog_mod.rasterio, "open", gone_open)
    path, _ = cog
    client = NetClient(policies={"pc:cog": HostPolicy(rpm=6000, breaker_threshold=2)})
    reader = CogWindowReader(BlockCache(CacheStore(tmp_path / "c")), net=client)
    gone = _asset_from(path)
    for _ in range(3):
        with pytest.raises(NoCoverage):
            reader.read(gone, ["gray"], _grid(), Provenance("t", "t"))
    assert not client._state("pc:cog").breaker.is_open()


def test_expired_pc_signatures_leave_the_pixel_breaker_closed():
    from eodata_fetchers.sources.pc import HOST_POLICIES

    pol = HOST_POLICIES["pc:cog"]
    client = NetClient(policies={"pc:cog": pol})
    for _ in range(pol.breaker_threshold + 1):          # a late plan: every signed href has expired
        with pytest.raises(AuthError):
            with client.gate("pc:cog"):
                raise AuthError("403")
    assert not client._state("pc:cog").breaker.is_open()
