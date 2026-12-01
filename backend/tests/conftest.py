import datetime as dt
import os
import warnings
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pyproj import Transformer

import geoseek_ui.app as backend_app
from geoseek_ui.config import NATIVE_GSD_M, load_config
from geoseek_ui.providers import FetchResult, NoData
from geoseek_ui.providers.base import days_from_record

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[2]


class FakeProvider:
    """No network: a request returns a picture in UTM at the sensor's resolution covering the requested square;
    Landsat has no data."""

    name = "fake"

    def __init__(self, tmp: Path):
        self.tmp = tmp

    def list_days(self, record, side, period_idx, modality):
        return days_from_record(record, side, period_idx, modality)

    def availability(self, modality, lat, lon, radius_m, t0, t1):
        d, out = dt.date.fromisoformat(t0), {}
        while d.isoformat() <= t1:
            out[d.isoformat()] = {"n_scenes": 1, "cloud": 10.0}
            d += dt.timedelta(days=1)
        return out

    def fetch(self, req):
        if req.modality == "landsat_rgb":
            return NoData("NoDataAvailable: nothing that day")
        gsd = NATIVE_GSD_M[req.modality]
        zone = int((req.lon + 180) // 6) + 1
        crs = f"EPSG:{32600 + zone if req.lat >= 0 else 32700 + zone}"
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(req.lon, req.lat)
        r, n = req.radius_m, max(1, round(2 * req.radius_m / gsd))
        p = self.tmp / f"{req.modality}_{req.lat:.5f}_{req.lon:.5f}_{req.radius_m:.0f}_{req.time}.png"
        Image.new("RGB", (n, n), (200, 30, 30)).save(p)
        grid = {"crs": crs, "transform": [gsd, 0, x - r, 0, -gsd, y + r], "width": n, "height": n}
        return FetchResult(path=p, grid=grid, modality=req.modality, day=req.time, gsd_m=gsd)


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    c = load_config(ROOT / "config.example.toml")
    default = f"{ROOT / 'data' / 'train.jsonl.gz'},{ROOT / 'data' / 'test.jsonl.gz'}"
    c.splits = [Path(os.path.expanduser(x)) for x in os.environ.get("TEST_SPLITS", default).split(",")]
    missing = [str(x) for x in c.splits if not x.exists()]
    if missing:
        pytest.skip(f"the test suites need the splits; missing: {missing} (set TEST_SPLITS)", allow_module_level=True)
    c.log_dir = tmp_path_factory.mktemp("logs")
    c.cache_dir = tmp_path_factory.mktemp("cache")
    c.votes_dir = tmp_path_factory.mktemp("votes")
    return c


@pytest.fixture(scope="session")
def client(cfg, tmp_path_factory):
    fake = FakeProvider(tmp_path_factory.mktemp("img"))
    orig = backend_app.make_provider
    backend_app.make_provider = lambda c, ds: fake
    try:
        return TestClient(backend_app.create_app(cfg))
    finally:
        backend_app.make_provider = orig


@pytest.fixture(scope="session")
def ds(client):
    return client.app.state.ds


@pytest.fixture
def session_id(client):
    sid = client.post("/api/session").json()["session_id"]
    client.post(f"/api/session/{sid}/name", json={"name": "Tester"})  # playing needs a name
    return sid
