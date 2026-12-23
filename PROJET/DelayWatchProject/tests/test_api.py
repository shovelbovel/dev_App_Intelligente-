"""Tests de l'API : santé, prédictions A et B, validation, file, décisions, stats, modèle."""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient

from delaywatch.api.schemas import PREDICT_EXAMPLE
from delaywatch.config import FEATURES_A, FEATURES_B, PROJECT_ROOT
from delaywatch.db.models import Base
from tests.conftest import TEST_API_KEY

HEADERS = {"X-API-Key": TEST_API_KEY}


def payload(**changes: Any) -> dict[str, Any]:
    """Commande valide, éventuellement modifiée."""
    return {**PREDICT_EXAMPLE, **changes}


def predict(client: TestClient, **changes: Any) -> dict[str, Any]:
    response = client.post("/v1/predict", json=payload(**changes), headers=HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def test_health(api_client: TestClient) -> None:
    body = api_client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": body["model_version"],
        "db_reachable": True,
        "assistant_available": False,
    }
    assert body["model_version"]


def test_health_degraded_without_model(make_client, tmp_path) -> None:
    client = make_client(model_dir=tmp_path / "vide")
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["model_loaded"] is False
    response = client.post("/v1/predict", json=payload(), headers=HEADERS)
    assert response.status_code == 503
    assert "Modèle non chargé" in response.json()["detail"]


def test_predict_variant_a(api_client: TestClient) -> None:
    body = predict(api_client)
    assert body["variant"] == "A"
    assert 0.0 <= body["late_probability"] <= 1.0
    assert body["alert"] == (body["late_probability"] >= body["threshold"])
    assert body["priority_score"] == pytest.approx(
        body["late_probability"] * PREDICT_EXAMPLE["order_total"], abs=0.01
    )
    assert body["known_features"] == FEATURES_A
    assert len(body["top_factors"]) == 3
    assert {f["feature"] for f in body["top_factors"]} <= set(FEATURES_A)
    assert isinstance(body["estimated_delay_days"], float)
    assert body["model_version"] and body["computed_at"] and body["computation_ms"] >= 0
    assert body["warning"] is None


def test_predict_variant_b(api_client: TestClient) -> None:
    body = predict(api_client, shipping_date="2018-01-16T09:00:00")
    assert body["variant"] == "B"
    assert body["known_features"] == FEATURES_B
    assert "fuite" in body["warning"].lower()


def test_timezone_aware_dates_accepted(api_client: TestClient) -> None:
    body = predict(
        api_client, order_date="2018-01-14T10:30:00+01:00", shipping_date="2018-01-15T10:30:00Z"
    )
    assert body["variant"] == "B"


@pytest.mark.parametrize(
    "changes",
    [
        {"shipping_mode": "Teleportation"},
        {"market": "Antarctica"},
        {"payment_type": "BITCOIN"},
        {"quantity_total": -1},
        {"quantity_total": 0},
        {"n_items": 0},
        {"order_total": -5.0},
        {"scheduled_days": 11},
        {"order_ref": "x" * 65},
        {"order_date": "pas une date"},
        {"order_date": "2018-01-14T10:30:00", "shipping_date": "2018-01-13T10:30:00"},
    ],
)
def test_invalid_requests_rejected(api_client: TestClient, changes: dict) -> None:
    response = api_client.post("/v1/predict", json=payload(**changes), headers=HEADERS)
    assert response.status_code == 422


def test_missing_field_rejected(api_client: TestClient) -> None:
    body = payload()
    del body["market"]
    assert api_client.post("/v1/predict", json=body, headers=HEADERS).status_code == 422


def test_predictions_sorted_and_filtered(api_client: TestClient) -> None:
    for total in (10.0, 500.0, 120.0):
        predict(api_client, order_total=total, sales=total)
    predict(api_client, market="Europe", order_region="Western Europe", order_country="Francia")
    items = api_client.get("/v1/predictions", headers=HEADERS).json()
    scores = [i["priority_score"] for i in items]
    assert scores == sorted(scores, reverse=True) and len(items) == 4
    europe = api_client.get("/v1/predictions?market=Europe", headers=HEADERS).json()
    assert [i["market"] for i in europe] == ["Europe"]
    limited = api_client.get("/v1/predictions?limit=2", headers=HEADERS).json()
    assert len(limited) == 2
    alerts = api_client.get("/v1/predictions?only_alerts=true", headers=HEADERS).json()
    assert all(i["alert"] for i in alerts)
    assert api_client.get("/v1/predictions?market=Mars", headers=HEADERS).status_code == 422


def test_decision_stored(api_client: TestClient) -> None:
    pid = predict(api_client)["prediction_id"]
    response = api_client.post(
        "/v1/decisions",
        json={"prediction_id": pid, "action": "upgrade_shipping", "decided_by": "resp.logistique",
              "note": "Surclassement"},
        headers=HEADERS,
    )
    assert response.status_code == 201
    assert response.json()["action"] == "upgrade_shipping"
    detail = api_client.get(f"/v1/predictions/{pid}", headers=HEADERS).json()
    assert detail["last_decision"] == "upgrade_shipping"
    assert detail["decisions"][0]["decided_by"] == "resp.logistique"
    assert detail["input"]["market"] == PREDICT_EXAMPLE["market"]


def test_decision_validation(api_client: TestClient) -> None:
    pid = predict(api_client)["prediction_id"]
    bad_action = {"prediction_id": pid, "action": "cancel_order", "decided_by": "x"}
    assert api_client.post("/v1/decisions", json=bad_action, headers=HEADERS).status_code == 422
    unknown = {"prediction_id": "inconnue", "action": "no_action", "decided_by": "x"}
    assert api_client.post("/v1/decisions", json=unknown, headers=HEADERS).status_code == 404
    assert api_client.get("/v1/predictions/inconnue", headers=HEADERS).status_code == 404


def test_stats(api_client: TestClient) -> None:
    empty = api_client.get("/stats", headers=HEADERS).json()
    assert empty["n_predictions"] == 0 and empty["alert_rate"] is None
    predict(api_client)
    predict(api_client, market="Europe", order_region="Western Europe", order_country="Francia",
            shipping_date="2018-01-16T09:00:00")
    body = api_client.get("/stats", headers=HEADERS).json()
    assert {
        "n_predictions", "n_requests_since_start", "alert_rate", "mean_probability",
        "by_market", "by_variant", "latency_ms_p50", "latency_ms_p95", "drift",
    } <= set(body)
    assert body["n_predictions"] == 2
    assert set(body["by_market"]) == {"LATAM", "Europe"}
    assert body["by_variant"] == {"A": 1, "B": 1}
    assert body["latency_ms_p50"] is not None and body["latency_ms_p95"] >= body["latency_ms_p50"]


def test_stats_exposes_latest_drift(api_client: TestClient, tmp_path) -> None:
    (tmp_path / "logs" / "drift_latest.json").write_text('{"status": "DÉRIVE"}', "utf-8")
    assert api_client.get("/stats", headers=HEADERS).json()["drift"] == {"status": "DÉRIVE"}


def test_model_info(api_client: TestClient) -> None:
    body = api_client.get("/v1/model-info", headers=HEADERS).json()
    assert {"version", "trained_at", "data_md5", "variants", "regressor"} <= set(body)
    assert set(body["variants"]) == {"A", "B"}
    assert 0 < body["variants"]["A"]["threshold"] < 1


def test_openapi_documented(api_client: TestClient) -> None:
    spec = api_client.get("/openapi.json").json()
    assert spec["info"]["title"] == "DelayWatch API"
    for path in ("/health", "/v1/predict", "/v1/predictions", "/v1/decisions",
                 "/v1/model-info", "/stats"):
        assert path in spec["paths"]
    assert api_client.get("/docs").status_code == 200


def test_init_sql_matches_orm() -> None:
    """La DDL PostgreSQL et l'ORM déclarent les mêmes tables et colonnes."""
    sql = (PROJECT_ROOT / "delaywatch" / "db" / "init.sql").read_text("utf-8")
    for table in Base.metadata.sorted_tables:
        block = re.search(rf"CREATE TABLE IF NOT EXISTS {table.name} \((.*?)\n\);", sql, re.S)
        assert block, f"table {table.name} absente de init.sql"
        sql_cols = {
            line.split()[0]
            for line in block.group(1).splitlines()
            if line.strip() and not line.strip().startswith(("(", "'"))
            and line.split()[0].islower()
        }
        assert sql_cols == {c.name for c in table.columns}, table.name
