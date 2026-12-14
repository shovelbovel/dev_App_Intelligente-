"""Tests de sécurité : clé d'API, limite de débit, démarrage refusé, CORS, journaux."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from delaywatch.api import security
from delaywatch.api.main import create_app
from delaywatch.api.schemas import PREDICT_EXAMPLE
from delaywatch.config import Settings
from tests.conftest import TEST_API_KEY

HEADERS = {"X-API-Key": TEST_API_KEY}
PROTECTED = [
    ("post", "/v1/predict"),
    ("get", "/v1/predictions"),
    ("get", "/v1/model-info"),
    ("get", "/stats"),
    ("post", "/v1/decisions"),
]


@pytest.mark.parametrize("method, path", PROTECTED)
def test_missing_or_wrong_key_is_401(api_client: TestClient, method: str, path: str) -> None:
    body = PREDICT_EXAMPLE if path == "/v1/predict" else None
    call = getattr(api_client, method)
    kwargs = {"json": body} if method == "post" else {}
    assert call(path, **kwargs).status_code == 401
    assert call(path, headers={"X-API-Key": "mauvaise-cle"}, **kwargs).status_code == 401
    assert call(path, headers={"X-API-Key": ""}, **kwargs).status_code == 401


def test_correct_key_accepted(api_client: TestClient) -> None:
    assert api_client.get("/v1/predictions", headers=HEADERS).status_code == 200


def test_key_compared_in_constant_time(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = security.secrets.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(security.secrets, "compare_digest", spy)
    api_client.get("/v1/predictions", headers={"X-API-Key": "mauvaise-cle"})
    assert calls, "secrets.compare_digest doit être utilisé"


def test_rate_limit_returns_429(make_client) -> None:
    client = make_client(rate_limit="3/minute")
    codes = [client.get("/v1/predictions", headers=HEADERS).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert "Trop de requêtes" in client.get("/v1/predictions", headers=HEADERS).json()["detail"]
    # /health n'est pas limité (supervision)
    assert all(client.get("/health").status_code == 200 for _ in range(5))


@pytest.mark.parametrize("key", [None, "change-me", "", "  change-me  "])
def test_app_refuses_to_start_with_insecure_key(trained_models_dir, tmp_path, key) -> None:
    settings = Settings(
        _env_file=None, env="dev", api_key=key, model_dir=trained_models_dir,
        log_dir=tmp_path / "logs", database_url="sqlite://",
    )
    with pytest.raises(security.InsecureConfigurationError), TestClient(create_app(settings)):
        pass


def test_insecure_key_allowed_only_in_test_env(trained_models_dir, tmp_path) -> None:
    settings = Settings(
        _env_file=None, env="test", api_key="change-me", model_dir=trained_models_dir,
        log_dir=tmp_path / "logs", database_url="sqlite://",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200


def test_cors_only_for_allowed_origin(api_client: TestClient) -> None:
    allowed = api_client.options(
        "/v1/predictions",
        headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"
    other = api_client.options(
        "/v1/predictions",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in other.headers
    simple = api_client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_full_key_never_logged(api_client: TestClient, tmp_path) -> None:
    api_client.post("/v1/predict", json=PREDICT_EXAMPLE, headers=HEADERS)
    api_client.get("/v1/predictions", headers={"X-API-Key": "une-autre-cle-secrete"})
    logs = tmp_path / "logs"
    for name in ("requests.jsonl", "predictions.jsonl"):
        text = (logs / name).read_text("utf-8")
        assert TEST_API_KEY not in text and "une-autre-cle-secrete" not in text
    lines = [json.loads(line) for line in (logs / "requests.jsonl").read_text("utf-8").splitlines()]
    assert {"timestamp", "method", "path", "status", "latency_ms", "key_id"} <= set(lines[0])
    assert lines[0]["key_id"] == security.key_id(TEST_API_KEY)
    assert len(lines[0]["key_id"]) == 12


def test_errors_are_clean_json(make_client, tmp_path) -> None:
    client = make_client(model_dir=tmp_path / "vide")
    response = client.get("/v1/model-info", headers=HEADERS)
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert "Traceback" not in response.text
