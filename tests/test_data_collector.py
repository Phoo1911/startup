"""수집기가 인증키를 로그에 남기지 않고, 확인서 데이터를 기본 제외하는지 검사한다."""

from types import SimpleNamespace
from urllib.parse import quote

import pytest
import requests

from config.settings import Config
from legacy_agents import data_collector
from legacy_agents.data_collector import DataCollectionAgent
from models.enums import APIEndpoint

KEY = "FAKE+KEY/123=="
CERT = [APIEndpoint.CERT_PRODUCT, APIEndpoint.CERT_CORPORATE]


@pytest.fixture
def agent():
    return DataCollectionAgent(service_key=KEY)


def test_exception_does_not_log_key(agent, monkeypatch, capsys):
    def fail(url, **_):
        raise requests.ConnectionError(f"{url}?serviceKey={quote(KEY, safe='')}")

    monkeypatch.setattr(data_collector.requests, "get", fail)
    assert agent._fetch_endpoint(APIEndpoint.ANNOUNCEMENT, 1) == []
    out = capsys.readouterr().out
    assert "ConnectionError" in out
    assert KEY not in out and quote(KEY, safe="") not in out


@pytest.mark.parametrize("form", [KEY, quote(KEY), quote(KEY, safe="")])
def test_error_body_does_not_log_key(agent, monkeypatch, capsys, form):
    response = SimpleNamespace(status_code=500, text=f"bad key {form}")
    monkeypatch.setattr(data_collector.requests, "get", lambda *_, **__: response)
    agent._fetch_endpoint(APIEndpoint.ANNOUNCEMENT, 1)
    out = capsys.readouterr().out
    assert "bad key ***" in out and form not in out


@pytest.mark.parametrize("endpoint", CERT)
@pytest.mark.parametrize("enabled", [False, True])
def test_certificate_data_is_opt_in(agent, monkeypatch, endpoint, enabled):
    urls = []

    def get(url, **_):
        urls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {"data": []})

    monkeypatch.setattr(data_collector.requests, "get", get)
    monkeypatch.setattr(Config, "INCLUDE_CERT_DATA", enabled)
    assert agent._fetch_endpoint(endpoint, 1) == []
    assert bool(urls) is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_personal_fields_removed_by_default(agent, monkeypatch, enabled):
    row = {"inst_nm": "기관", "repr_nm": "홍길동", "brno": "1", "crno": "2", "unin_repr_nm": "김철수"}
    response = SimpleNamespace(status_code=200, json=lambda: {"data": [dict(row)], "totalCount": 1})
    monkeypatch.setattr(data_collector.requests, "get", lambda *_, **__: response)
    monkeypatch.setattr(Config, "INCLUDE_CERT_DATA", enabled)
    item = agent._fetch_endpoint(APIEndpoint.INSTITUTION, 1)[0]
    assert item["inst_nm"] == "기관"
    assert ("repr_nm" in item) is enabled
    assert ("brno" in item) is enabled
