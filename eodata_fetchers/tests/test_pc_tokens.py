"""Planetary Computer SAS tokens shared across processes (io/auth._install_shared_pc_tokens): one token request per
container for all processes, a refresh before expiry, and a bounded request. No real network: the SDK and the token
endpoint are fakes."""
from __future__ import annotations

import time
import types

import pytest

from eodata_fetchers.core.errors import TransientNetwork
from eodata_fetchers.io import auth


class _SASToken:
    def __init__(self, token, exp):
        self.token, self.exp = token, exp

    def ttl(self):
        return self.exp - time.time()


class _Resp:
    def __init__(self, status, data=None, retry_after=None):
        self.status_code, self._data = status, data
        self.headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
        self.text = "" if data else f"status {status}"

    def json(self):
        return self._data

    def raise_for_status(self):
        raise RuntimeError(f"HTTP {self.status_code}")


def _fake_pc():
    settings = types.SimpleNamespace(sas_url="https://sas.example/token", subscription_key=None)
    sas = types.SimpleNamespace(SASToken=_SASToken, TOKEN_CACHE={}, get_token=None,
                                Settings=types.SimpleNamespace(get=lambda: settings))
    pc = types.SimpleNamespace(sas=sas)
    auth._install_shared_pc_tokens(pc)
    return pc


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    """The token endpoint: answers from a list (the last answer repeats); records the URLs asked."""
    monkeypatch.setenv("EODATA_PC_TOKEN_DIR", str(tmp_path))
    state = {"answers": [], "urls": [], "sleeps": []}

    def get(url, headers=None, timeout=None):
        assert timeout is not None                       # the SDK's own request has none: ours must
        state["urls"].append(url)
        a = state["answers"]
        return a.pop(0) if len(a) > 1 else a[0]
    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr(auth.time, "sleep", state["sleeps"].append)
    return state


def test_processes_share_one_token_per_container(endpoint):
    endpoint["answers"] = [_Resp(200, {"token": "tok1", "exp": time.time() + 3600})]
    pc = _fake_pc()
    assert pc.sas.get_token("acct", "cont").token == "tok1"
    pc.sas.TOKEN_CACHE.clear()                           # another process: empty in-memory cache, same token dir
    assert pc.sas.get_token("acct", "cont").token == "tok1"
    assert len(endpoint["urls"]) == 1                    # the second process read the shared file
    pc.sas.get_token("acct", "other")
    assert endpoint["urls"][-1].endswith("/acct/other") and len(endpoint["urls"]) == 2


def test_a_token_close_to_expiry_is_refreshed(endpoint):
    endpoint["answers"] = [_Resp(200, {"token": "old", "exp": time.time() + 100}),      # under the 5-min margin
                           _Resp(200, {"token": "new", "exp": time.time() + 3600})]
    pc = _fake_pc()
    pc.sas.get_token("acct", "cont")
    pc.sas.TOKEN_CACHE.clear()
    assert pc.sas.get_token("acct", "cont").token == "new"
    assert len(endpoint["urls"]) == 2


def test_rate_limited_request_waits_a_capped_retry_after(endpoint):
    endpoint["answers"] = [_Resp(429, retry_after=999), _Resp(200, {"token": "tok", "exp": time.time() + 3600})]
    assert _fake_pc().sas.get_token("acct", "cont").token == "tok"
    assert endpoint["sleeps"] == [auth.PC_TOKEN_MAX_WAIT_S]


def test_a_token_that_never_comes_raises_transient_network(endpoint):
    endpoint["answers"] = [_Resp(503)]
    with pytest.raises(TransientNetwork):
        _fake_pc().sas.get_token("acct", "cont")
    assert len(endpoint["urls"]) == auth.PC_TOKEN_ATTEMPTS
    assert len(endpoint["sleeps"]) == auth.PC_TOKEN_ATTEMPTS - 1
