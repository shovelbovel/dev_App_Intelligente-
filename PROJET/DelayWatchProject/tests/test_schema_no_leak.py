"""Tests anti-fuite.

Partie données (phase 1) : aucune colonne post-livraison, personnelle ou exclue parmi les
variables des variantes A et B. La partie API (schéma Pydantic, refus HTTP 422) est ajoutée
en phase 3.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from delaywatch.config import (
    DROPPED_AT_INGESTION,
    EXCLUDED_COLUMNS,
    FEATURES_A,
    FEATURES_B,
    LEAKAGE_COLUMNS,
    ORDER_LEVEL_COLUMNS,
    PERSONAL_COLUMNS,
    PREP_FEATURE,
    TARGET_CLASSIF,
    TARGET_REGRESSION,
)


def _snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


#: Noms interdits (bruts, en snake_case et renommés au niveau commande).
FORBIDDEN = {
    *(_snake(c) for c in LEAKAGE_COLUMNS + DROPPED_AT_INGESTION + EXCLUDED_COLUMNS),
    *(ORDER_LEVEL_COLUMNS[c] for c in LEAKAGE_COLUMNS),
    TARGET_CLASSIF,
    TARGET_REGRESSION,
}


def test_features_contain_no_leakage_or_personal_column() -> None:
    for features in (FEATURES_A, FEATURES_B):
        names = {_snake(f) for f in features}
        assert not names & FORBIDDEN, names & FORBIDDEN
        assert not set(features) & set(LEAKAGE_COLUMNS + PERSONAL_COLUMNS + EXCLUDED_COLUMNS)


def test_variant_a_has_no_prep_days() -> None:
    assert PREP_FEATURE not in FEATURES_A
    assert PREP_FEATURE in FEATURES_B


def test_no_duplicate_features() -> None:
    assert len(FEATURES_B) == len(set(FEATURES_B))


def test_orders_contain_no_personal_column(orders_df: pd.DataFrame) -> None:
    cols = {_snake(c) for c in orders_df.columns}
    assert not cols & {_snake(c) for c in DROPPED_AT_INGESTION}


# ---------------------------------------------------------------------------
# Partie API (phase 3)
# ---------------------------------------------------------------------------

#: Variantes explicites attendues par l'étude, en plus des noms dérivés automatiquement.
EXTRA_FORBIDDEN = {
    "days_for_shipping_real",
    "delivery_status",
    "late_delivery_risk",
    "customer_email",
    "customer_fname",
    "customer_lname",
    "customer_password",
    "customer_street",
    "customer_zipcode",
    "customer_id",
    "latitude",
    "longitude",
    "benefit_per_order",
    "order_profit_per_order",
    "order_status",
}
API_FORBIDDEN = sorted(FORBIDDEN | EXTRA_FORBIDDEN)


def _schema_fields() -> set[str]:
    from delaywatch.api.schemas import PredictRequest

    return set(PredictRequest.model_json_schema()["properties"])


def test_predict_schema_has_no_forbidden_field() -> None:
    fields = {_snake(f) for f in _schema_fields()}
    assert not fields & set(API_FORBIDDEN), fields & set(API_FORBIDDEN)
    # aucune ressemblance partielle non plus (ex. « customer », « real », « delivery »)
    for field in fields:
        assert not re.search(r"customer_(name|email|password|street|zip|id)|real|delivery|risk",
                             field), field


def test_predict_schema_forbids_extra_fields() -> None:
    from delaywatch.api.schemas import PredictRequest

    assert PredictRequest.model_config.get("extra") == "forbid"


@pytest.mark.parametrize("field", API_FORBIDDEN)
def test_request_with_forbidden_field_is_422(api_client, field: str) -> None:
    from delaywatch.api.schemas import PREDICT_EXAMPLE
    from tests.conftest import TEST_API_KEY

    response = api_client.post(
        "/v1/predict",
        json={**PREDICT_EXAMPLE, field: 1},
        headers={"X-API-Key": TEST_API_KEY},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("raw_name", ["Days for shipping (real)", "Late_delivery_risk",
                                      "Customer Email"])
def test_request_with_raw_column_name_is_422(api_client, raw_name: str) -> None:
    from delaywatch.api.schemas import PREDICT_EXAMPLE
    from tests.conftest import TEST_API_KEY

    response = api_client.post(
        "/v1/predict", json={**PREDICT_EXAMPLE, raw_name: 1}, headers={"X-API-Key": TEST_API_KEY}
    )
    assert response.status_code == 422


def test_logged_prediction_contains_only_schema_fields(api_client, tmp_path) -> None:
    import json

    from delaywatch.api.schemas import PREDICT_EXAMPLE
    from tests.conftest import TEST_API_KEY

    api_client.post("/v1/predict", json=PREDICT_EXAMPLE, headers={"X-API-Key": TEST_API_KEY})
    line = json.loads((tmp_path / "logs" / "predictions.jsonl").read_text("utf-8").splitlines()[0])
    assert set(line["input"]) <= _schema_fields()
    assert not {_snake(k) for k in line["input"]} & set(API_FORBIDDEN)
