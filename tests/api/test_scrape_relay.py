from io import BytesIO

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from requests.adapters import HTTPAdapter
from urllib3.response import HTTPResponse

from app.api.routers import scrape_relay
from app.core.config import settings
from app.data.datasources import kitapyurdu_relay as relay

START_URL = "https://www.dr.com.tr/kitap"


@pytest.fixture
def transport(monkeypatch):
    """Replaces the network below requests, so its real URL and redirect handling still runs."""
    replies: dict[str, tuple[int, dict[str, str]]] = {}
    sent: list[requests.PreparedRequest] = []

    def send(adapter, request, **_):
        sent.append(request)
        status, headers = replies.get(request.url, (200, {}))
        body = b"" if status == 304 else b"page"  # a 304 may not carry a body
        raw = HTTPResponse(body=BytesIO(body), headers=headers, status=status, preload_content=False)
        return adapter.build_response(request, raw)

    monkeypatch.setattr(HTTPAdapter, "send", send)
    return replies, sent


@pytest.mark.parametrize(
    "url",
    [
        START_URL,
        "https://dr.com.tr/kitap",
        "https://www.kitapyurdu.com/kitap/1.html",
        "https://www.dr.com.tr:443/kitap",
        "https://www.dr.com.tr/kategori/kitap/edebiyat/roman/grupno=00211?SortType=0&SortOrder=1",
    ],
)
def test_allowlisted_urls_are_fetched(transport, url):
    assert relay.fetch(url) == (200, "page")


@pytest.mark.parametrize(
    "url",
    [
        "http://www.dr.com.tr/kitap",
        "https://example.com/kitap",
        "https://www.dr.com.tr.example.com/kitap",
        "https://www.dr.com.tr:8443/kitap",
        "https://user@www.dr.com.tr/kitap",
        "https://www.dr.com.tr:abc/kitap",
        "https://[::1/kitap",
        "not a url",
    ],
)
def test_other_targets_are_rejected_before_any_request(transport, url):
    _, sent = transport

    with pytest.raises(relay.DisallowedHostError):
        relay.fetch(url)
    assert sent == []


@pytest.mark.parametrize(
    "location",
    [
        "https://example.com/elsewhere",
        "//example.com/elsewhere",
        "http://www.dr.com.tr/kitap",
        "https://www.dr.com.tr:8443/kitap",
        "https://[broken/kitap",
    ],
)
def test_redirect_outside_the_allowlist_is_not_requested(transport, location):
    replies, sent = transport
    replies[START_URL] = (302, {"Location": location})

    with pytest.raises(relay.DisallowedHostError):
        relay.fetch(START_URL)
    assert [request.url for request in sent] == [START_URL]


def test_redirects_inside_the_allowlist_are_followed(transport):
    replies, sent = transport
    replies["https://dr.com.tr/kitap"] = (301, {"Location": START_URL})
    replies[START_URL] = (302, {"Location": "/kitap/yeni"})

    assert relay.fetch("https://dr.com.tr/kitap") == (200, "page")
    assert [request.url for request in sent] == [
        "https://dr.com.tr/kitap",
        START_URL,
        "https://www.dr.com.tr/kitap/yeni",
    ]
    assert sent[-1].headers["Referer"] == "https://www.dr.com.tr/"


def test_redirect_loop_stops_at_the_hop_limit(transport):
    replies, sent = transport
    replies[START_URL] = (302, {"Location": START_URL})

    with pytest.raises(requests.TooManyRedirects):
        relay.fetch(START_URL)
    assert len(sent) == relay.MAX_REDIRECTS + 1


@pytest.mark.parametrize("status", [304, 403, 404, 500])
def test_upstream_status_is_passed_through(transport, status):
    replies, _ = transport
    replies[START_URL] = (status, {})

    assert relay.fetch(START_URL)[0] == status


def test_endpoint_answers_400_without_echoing_a_rejected_redirect(transport, monkeypatch):
    replies, _ = transport
    replies[START_URL] = (302, {"Location": "https://example.com/private-path"})
    monkeypatch.setattr(settings, "api_key", "")
    app = FastAPI()
    app.include_router(scrape_relay.router)

    response = TestClient(app).get("/api/v1/scrape-relay/fetch", params={"url": START_URL})

    assert response.status_code == 400
    assert "private-path" not in response.text
