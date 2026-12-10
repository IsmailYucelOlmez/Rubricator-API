"""App-wide guarantees: authentication on every route, CORS, production defaults."""

import hmac
import importlib
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, settings

API_KEY = "test-api-key"
PUBLIC_PATHS = {"/", "/api/v1/health"}
DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"
APP_MODULES = (
    "app.main",
    "app.api.routers.semantic",
    "app.api.routers.sessions",
    "app.api.routers.trbooks",
)


@pytest.fixture
def app(monkeypatch):
    with (
        patch("app.domain.search_service.SemanticSearchService"),
        patch("app.data.repositories.search_log_repository.SearchLogRepository"),
        patch("app.domain.document_chat_service.DocumentChatService"),
        patch("app.domain.description_generator.TrbookDescriptionGenerator"),
    ):
        for name in APP_MODULES:
            sys.modules.pop(name, None)
        module = importlib.import_module("app.main")
    monkeypatch.setattr(settings, "api_key", API_KEY)
    yield module.app
    for name in APP_MODULES:
        sys.modules.pop(name, None)


def _protected_operations(app) -> list[tuple[str, str]]:
    return [
        (method, re.sub(r"\{[^}]+\}", "some-id", path))
        for path, operations in app.openapi()["paths"].items()
        if path not in PUBLIC_PATHS
        for method in operations
    ]


@pytest.mark.parametrize(
    "authorization",
    [None, b"Bearer wrong", b"Bearer test-api-ke", b"Basic test-api-key", b"Bearer \xe9\xe8"],
    ids=["missing", "wrong", "prefix", "wrong-scheme", "non-ascii"],
)
def test_every_protected_route_rejects_bad_credentials(app, authorization):
    client = TestClient(app)
    headers = {"Authorization": authorization} if authorization else {}
    operations = _protected_operations(app)

    assert len(operations) >= 7
    for method, path in operations:
        response = client.request(method, path, headers=headers)
        assert response.status_code == 401, f"{method} {path}"


def test_every_protected_route_compares_the_key_in_constant_time(app, monkeypatch):
    compared = []
    original = hmac.compare_digest

    def recording_compare(left, right):
        compared.append(True)
        return original(left, right)

    monkeypatch.setattr(hmac, "compare_digest", recording_compare)
    client = TestClient(app)

    for method, path in _protected_operations(app):
        compared.clear()
        client.request(method, path, headers={"Authorization": "Bearer wrong"})
        assert compared, f"{method} {path}"


def test_correct_key_is_accepted(app):
    response = TestClient(app).get(
        "/api/v1/scrape-relay/fetch",
        params={"url": "https://example.com/"},
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    assert response.status_code == 400  # got past auth, stopped by the allowlist


def test_cors_does_not_allow_credentials(app):
    response = TestClient(app).get(
        "/api/v1/health",
        headers={"Origin": "https://site.example", "Cookie": "session=abc"},
    )

    assert "access-control-allow-credentials" not in response.headers


def test_cors_preflight_still_allows_the_authorization_header(app):
    response = TestClient(app).options(
        "/api/v1/semantic/search",
        headers={
            "Origin": "https://site.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in response.headers


def test_docker_image_refuses_to_start_without_an_api_key():
    image_env = dict(re.findall(r"^ENV\s+(\w+)=(\S+)", DOCKERFILE.read_text(encoding="utf-8"), re.M))
    environment = image_env.get("ENVIRONMENT", "development")

    with pytest.raises(RuntimeError, match="API_KEY must be set"):
        Settings(_env_file=None, environment=environment, api_key="").ensure_production_ready()
