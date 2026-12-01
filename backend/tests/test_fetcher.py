"""Live provider: needs the network and eodata_fetchers; run with GEOSEEK_LIVE=1."""

import os

import pytest

from geoseek_ui.config import load_config
from geoseek_ui.data import load_dataset
from geoseek_ui.providers.base import FetchResult, ImageRequest
from geoseek_ui.providers.fetcher import FetcherProvider

pytestmark = pytest.mark.skipif(not os.environ.get("GEOSEEK_LIVE"), reason="set GEOSEEK_LIVE=1 for live fetches")


def test_live_modis_request(tmp_path):
    cfg = load_config()
    cfg.cache_dir = tmp_path
    prov = FetcherProvider(cfg, load_dataset(cfg))
    res = prov.fetch(ImageRequest("modis", 39.81, -111.66, 50000, "2018-09-10"))
    assert isinstance(res, FetchResult), getattr(res, "reason", res)
    assert res.day == "2018-09-10" and res.grid["width"] == 400 and res.scene_ids == ["gibs.modis-terra@2018-09-10"]
    assert len(res.corners()) == 4 and res.path.exists()
