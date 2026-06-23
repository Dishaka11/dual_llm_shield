import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import require_gateway_auth


def build_app() -> FastAPI:
    app = FastAPI()

    @app.get("/protected")
    async def protected_route(_auth: None = Depends(require_gateway_auth)):
        return {"ok": True}

    return app


def test_auth_allows_when_key_not_configured(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "SHIELD_API_KEY", "", raising=False)
    client = TestClient(build_app())
    response = client.get("/protected")
    assert response.status_code == 200


def test_auth_rejects_missing_key(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "SHIELD_API_KEY", "secret-key", raising=False)
    client = TestClient(build_app())
    response = client.get("/protected")
    assert response.status_code == 401


def test_auth_accepts_header_key(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "SHIELD_API_KEY", "secret-key", raising=False)
    client = TestClient(build_app())
    response = client.get("/protected", headers={"X-Shield-Api-Key": "secret-key"})
    assert response.status_code == 200


def test_auth_accepts_bearer_key(monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "SHIELD_API_KEY", "secret-key", raising=False)
    client = TestClient(build_app())
    response = client.get("/protected", headers={"Authorization": "Bearer secret-key"})
    assert response.status_code == 200
