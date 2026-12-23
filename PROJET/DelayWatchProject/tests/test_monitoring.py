"""Tests de la surveillance (phase 5) : statistiques de référence écrites à l'entraînement,
calcul de la dérive, journaux de l'API, ligne de commande, ``/stats`` et page « Pilotage »,
puis la chaîne complète simulation → API → dérive → ``/stats`` → « Pilotage ».

Données synthétiques uniquement (fixtures ``orders_df``, ``trained_models_dir``…), aucun
réseau, seuils lus dans ``params.yaml`` (section ``drift``).
"""

from __future__ import annotations

import copy
import json
import math
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from delaywatch import drift, simulate
from delaywatch.api.schemas import PREDICT_EXAMPLE, PredictRequest
from delaywatch.client import DelayWatchClient
from delaywatch.config import FORBIDDEN_INPUT_COLUMNS, PROJECT_ROOT, DriftParams, get_params
from delaywatch.data.split import load_split
from delaywatch.labels import field_label
from delaywatch.models import train_classifier
from delaywatch.tracking import CLASSIFIER_INFO_FILE, file_md5
from tests.conftest import TEST_API_KEY

HEADERS = {"X-API-Key": TEST_API_KEY}
MONITORED = [*drift.NUMERIC_FEATURES, *drift.CATEGORICAL_FEATURES, drift.CATEGORY_COLUMN]
START = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"

REFERENCE_KEYS = {
    "created_at",
    "data_md5",
    "n_train",
    "numeric",
    "categorical",
    "known_categories",
    "markets",
    "alert_reference",
}
REPORT_KEYS = {
    "computed_at",
    "status",
    "message",
    "n_predictions",
    "n_skipped_lines",
    "first_timestamp",
    "last_timestamp",
    "min_requests",
    "mean_shift_threshold",
    "new_category_share_max",
    "numeric",
    "categorical",
    "new_categories",
    "markets",
    "drifted",
}
NUMERIC_ROW_KEYS = {"feature", "mean_ref", "std_ref", "mean_recent", "mean_shift", "drift"}
CATEGORICAL_ROW_KEYS = {"feature", "value", "share_ref", "share_recent", "mean_shift", "drift"}
NEW_CATEGORY_KEYS = {"share", "values", "drift"}
MARKET_ROW_KEYS = {
    "market",
    "n_predictions",
    "alert_rate_recent",
    "alert_rate_ref",
    "alert_rate_ref_source",
    "late_rate_train",
    "mean_shift",
    "drift",
}
PREDICTION_LOG_KEYS = {"timestamp", "prediction_id", "variant", "input", "output"}
#: Champs d'une prédiction gardés en mémoire par la surveillance.
KEPT_RECORD_KEYS = {"timestamp", "variant", "input", "output"}
OUTPUT_KEYS = {
    "late_probability",
    "alert",
    "threshold",
    "estimated_delay_days",
    "priority_score",
    "model_version",
}
REQUEST_LOG_KEYS = {"timestamp", "method", "path", "status", "latency_ms", "key_id"}


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


@pytest.fixture()
def params() -> DriftParams:
    """Seuils de surveillance de ``params.yaml``."""
    return get_params().drift


@pytest.fixture(scope="module")
def reference(orders_df: pd.DataFrame) -> dict[str, Any]:
    """Référence de l'échantillon synthétique (alertes de A sur la validation = retards)."""
    return drift.reference_stats(
        orders_df, orders_df, "md5-test", orders_df["late"].to_numpy(bool), 0.5
    )


def as_records(
    frame: pd.DataFrame, alerts: Any = False, variant: str = "A", offset: int = 0
) -> list[dict[str, Any]]:
    """Lignes du journal des prédictions (format de l'API) pour des commandes."""
    inputs = json.loads(frame[MONITORED].to_json(orient="records"))
    flags = np.broadcast_to(np.asarray(alerts, dtype=bool), len(inputs))
    return [
        {
            "timestamp": (START + timedelta(seconds=offset + i)).isoformat(),
            "prediction_id": f"pred-{offset + i}",
            "variant": variant,
            "input": values,
            "output": {"alert": bool(flag)},
        }
        for i, (values, flag) in enumerate(zip(inputs, flags, strict=True))
    ]


def shifted(frame: pd.DataFrame) -> pd.DataFrame:
    """Commandes décalées : montants × 3 et une commande sur deux en Same Day."""
    out = frame.copy()
    out[["order_total", "sales"]] *= 3
    out.loc[out.index[::2], "shipping_mode"] = "Same Day"
    out.loc[out.index[::2], "scheduled_days"] = 0
    return out


def write_log(path: Path, records: list[dict[str, Any]], extra: tuple[str, ...] = ()) -> Path:
    """Journal JSONL des prédictions (lignes supplémentaires éventuelles à la fin)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records] + list(extra)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def write_reference(path: Path, reference: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    return path


def rows_by(items: list[dict[str, Any]], *keys: str) -> dict[Any, dict[str, Any]]:
    """Lignes d'un rapport indexées par une ou plusieurs colonnes."""
    return {tuple(row[k] for k in keys) if len(keys) > 1 else row[keys[0]]: row for row in items}


def all_keys(value: Any) -> set[str]:
    """Toutes les clés d'un JSON imbriqué."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in all_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in all_keys(v)}
    return set()


def strict_json(text: str) -> Any:
    """JSON strict : NaN et infinis refusés, comme dans la réponse JSON de ``/stats``."""

    def reject(constant: str) -> Any:
        raise ValueError(f"nombre non fini dans le rapport : {constant}")

    return json.loads(text, parse_constant=reject)


@pytest.fixture()
def params_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """``params.yaml`` temporaire (écrit par le test) désigné par ``DELAYWATCH_PARAMS`` ;
    cache des paramètres vidé avant et après."""
    path = tmp_path / "params-test.yaml"
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(path))
    get_params.cache_clear()
    yield path
    get_params.cache_clear()


def project_params_yaml(**drift_values: Any) -> bytes:
    """``params.yaml`` du projet avec une section ``drift`` modifiée."""
    params = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text("utf-8"))
    params["drift"].update(drift_values)
    return yaml.safe_dump(params, allow_unicode=True).encode("utf-8")


# ---------------------------------------------------------------------------
# Cas de l'énoncé
# ---------------------------------------------------------------------------


def test_below_min_requests_gives_no_verdict(orders_df, reference, params) -> None:
    n = params.min_requests - 1
    report = drift.compute_drift(as_records(shifted(orders_df).head(n)), reference)
    assert set(report) == REPORT_KEYS
    assert report["status"] == "not_enough_data"
    assert "Pas assez de requêtes" in report["message"] and "pas de verdict" in report["message"]
    assert f"{n} " in report["message"] and str(params.min_requests) in report["message"]
    assert "DÉRIVE" not in report["message"]
    assert report["numeric"] == report["categorical"] == report["markets"] == []
    assert report["drifted"] == [] and report["new_categories"] is None
    assert report["n_predictions"] == n and report["min_requests"] == params.min_requests


def test_identical_distribution_gives_no_drift(orders_df, reference, params) -> None:
    report = drift.compute_drift(as_records(orders_df, orders_df["late"]), reference)
    assert report["status"] == "ok", report["drifted"]
    assert report["drifted"] == [] and "DÉRIVE" not in report["message"]
    assert all(row["mean_shift"] == 0 and row["drift"] is False for row in report["numeric"])
    assert all(row["drift"] is False for row in report["categorical"])
    assert report["new_categories"] == {"share": 0.0, "values": [], "drift": False}
    evaluated = [r for r in report["markets"] if r["n_predictions"] >= params.min_requests]
    assert evaluated and all(r["drift"] is False and r["mean_shift"] == 0 for r in evaluated)
    assert report["mean_shift_threshold"] == params.mean_shift_threshold


def test_shifted_distribution_gives_drift(orders_df, reference) -> None:
    report = drift.compute_drift(as_records(shifted(orders_df), orders_df["late"]), reference)
    assert report["status"] == "drift"
    assert "DÉRIVE" in report["message"]
    assert {"order_total", "sales", "shipping_mode=Same Day"} <= set(report["drifted"])
    numeric = rows_by(report["numeric"], "feature")
    expected = abs(3 * orders_df["order_total"].mean() - orders_df["order_total"].mean())
    assert numeric["order_total"]["mean_shift"] == pytest.approx(
        expected / orders_df["order_total"].std(ddof=0), abs=1e-3
    )


def test_api_writes_request_and_prediction_logs(api_client: TestClient, tmp_path) -> None:
    shipped = {"shipping_date": "2018-01-16T08:00:00"}
    for changes in ({}, shipped):
        response = api_client.post("/v1/predict", json={**PREDICT_EXAMPLE, **changes},
                                   headers=HEADERS)
        assert response.status_code == 200, response.text
    assert api_client.get("/stats").status_code == 401  # requête refusée, journalisée aussi

    log_dir = tmp_path / "logs"
    predictions_text = (log_dir / drift.PREDICTIONS_LOG).read_text("utf-8")
    predictions = [json.loads(line) for line in predictions_text.splitlines()]
    assert [p["variant"] for p in predictions] == ["A", "B"]
    for line in predictions:
        assert set(line) == PREDICTION_LOG_KEYS
        assert set(line["output"]) == OUTPUT_KEYS
        assert set(line["input"]) <= set(PredictRequest.model_fields)
        assert not set(line["input"]) & FORBIDDEN_INPUT_COLUMNS
    records, skipped = drift.read_predictions(log_dir / drift.PREDICTIONS_LOG)
    assert len(records) == 2 and skipped == 0  # format lu par la surveillance
    # Seuls les champs utiles à la dérive restent en mémoire (journal jamais purgé)
    assert all(set(record) == KEPT_RECORD_KEYS for record in records)
    assert all(set(record["input"]) == set(MONITORED) for record in records)
    assert all(set(record["output"]) == {"alert"} for record in records)
    assert [record["timestamp"] for record in records] == [p["timestamp"] for p in predictions]

    requests_text = (log_dir / "requests.jsonl").read_text("utf-8")
    requests = [json.loads(line) for line in requests_text.splitlines()]
    assert all(set(line) == REQUEST_LOG_KEYS for line in requests)
    assert {line["status"] for line in requests} >= {200, 401}
    assert "order_total" not in requests_text  # jamais le corps de la requête
    assert TEST_API_KEY not in predictions_text and TEST_API_KEY not in requests_text


# ---------------------------------------------------------------------------
# Statistiques de référence
# ---------------------------------------------------------------------------


def test_reference_stats_written_at_training(trained_models_dir: Path) -> None:
    text = (trained_models_dir / drift.REFERENCE_FILE).read_text("utf-8")
    ref = json.loads(text)
    info = json.loads((trained_models_dir / CLASSIFIER_INFO_FILE).read_text("utf-8"))
    processed = trained_models_dir.parent / "data" / "processed"
    train = pd.read_parquet(processed / "train.parquet")
    val = pd.read_parquet(processed / "val.parquet")

    assert set(ref) == REFERENCE_KEYS
    assert ref["data_md5"] == info["data_md5"] == file_md5(processed / "train.parquet")
    assert ref["n_train"] == len(train) == sum(m["n_train"] for m in ref["markets"].values())
    assert list(ref["numeric"]) == list(drift.NUMERIC_FEATURES)
    for feature, stats in ref["numeric"].items():
        assert stats["mean"] == pytest.approx(train[feature].mean())
        assert stats["std"] == pytest.approx(train[feature].std(ddof=0))
    for feature in drift.CATEGORICAL_FEATURES:
        assert sum(ref["categorical"][feature].values()) == pytest.approx(1.0)
    known = ref["known_categories"][drift.CATEGORY_COLUMN]
    assert known == sorted(train[drift.CATEGORY_COLUMN].unique())

    # Alertes de A sur la validation, au seuil opérationnel de A
    threshold = info["variants"]["A"]["threshold"]
    alerts = drift.validation_alerts(
        joblib.load(trained_models_dir / "classifier_A.joblib"), val, threshold
    )
    assert ref["alert_reference"] == {
        "variant": "A",
        "split": "val",
        "threshold": threshold,
        "alert_rate_val": pytest.approx(alerts.mean()),
    }
    late = train.groupby("market")["late"].mean()
    for market, entry in ref["markets"].items():
        assert set(entry) == {"late_rate_train", "n_train", "alert_rate_val", "n_val"}
        assert entry["late_rate_train"] == pytest.approx(late[market])
        in_market = (val["market"] == market).to_numpy()
        assert entry["n_val"] == in_market.sum()
        assert entry["alert_rate_val"] == pytest.approx(alerts[in_market].mean())

    # Agrégats seulement : ni colonne interdite, ni identifiant ou date de commande
    assert not all_keys(ref) & FORBIDDEN_INPUT_COLUMNS
    assert "order_id" not in text and "order_date" not in text


def test_reference_without_variant_a_has_no_alert_rates(orders_df) -> None:
    ref = drift.reference_stats(orders_df, orders_df, "md5-test")
    assert ref["alert_reference"] is None
    assert all(m["alert_rate_val"] is None for m in ref["markets"].values())
    assert all(m["n_val"] > 0 for m in ref["markets"].values())


def test_training_b_alone_keeps_alert_reference_of_a(prepared_project) -> None:
    out_dir = prepared_project.root / "models"
    train_classifier.run(["A"], track=False)
    with_a = json.loads((out_dir / drift.REFERENCE_FILE).read_text("utf-8"))
    assert with_a["alert_reference"] is not None

    train_classifier.run(["B"], track=False)  # mêmes données : référence de A conservée
    after_b = json.loads((out_dir / drift.REFERENCE_FILE).read_text("utf-8"))
    assert after_b["data_md5"] == with_a["data_md5"]
    assert after_b["alert_reference"] == with_a["alert_reference"]
    assert after_b["markets"] == with_a["markets"]

    # Données différentes (empreinte changée) : la référence de A ne vaut plus
    path = out_dir / drift.REFERENCE_FILE
    path.write_text(json.dumps({**after_b, "data_md5": "autres-donnees"}), "utf-8")
    train, val = load_split("train"), load_split("val")
    drift.write_reference_stats(out_dir, train, val, after_b["data_md5"])
    stale = json.loads(path.read_text("utf-8"))
    assert stale["alert_reference"] is None
    assert all(m["alert_rate_val"] is None for m in stale["markets"].values())


# ---------------------------------------------------------------------------
# Cas limites du calcul
# ---------------------------------------------------------------------------


def test_zero_std_and_single_category(orders_df) -> None:
    train = orders_df.assign(scheduled_days=2, shipping_mode="Standard Class")
    ref = drift.reference_stats(train, train, "md5-test")  # sans alertes de A
    assert ref["numeric"]["scheduled_days"]["std"] == 0
    assert ref["categorical"]["shipping_mode"] == {"Standard Class": 1.0}

    same = drift.compute_drift(as_records(train), ref)
    assert same["status"] == "ok"
    row = rows_by(same["numeric"], "feature")["scheduled_days"]
    assert row["mean_shift"] is None and row["drift"] is False
    mode = rows_by(same["categorical"], "feature", "value")[("shipping_mode", "Standard Class")]
    assert mode["share_ref"] == 1.0 and mode["mean_shift"] is None and mode["drift"] is False
    # Sans référence de taux d'alerte (A jamais entraînée) : marchés non évalués
    assert all(
        m["alert_rate_ref"] is None and m["alert_rate_ref_source"] is None and m["drift"] is None
        for m in same["markets"]
    )

    changed = train.copy()
    changed.loc[changed.index[:10], ["scheduled_days", "shipping_mode"]] = [0, "Same Day"]
    report = drift.compute_drift(as_records(changed), ref)
    row = rows_by(report["numeric"], "feature")["scheduled_days"]
    assert row["mean_shift"] is None and row["drift"] is True
    modes = rows_by(report["categorical"], "feature", "value")
    assert modes[("shipping_mode", "Same Day")]["share_ref"] == 0.0
    for value in ("Same Day", "Standard Class"):
        assert modes[("shipping_mode", value)]["mean_shift"] is None
        assert modes[("shipping_mode", value)]["drift"] is True
    assert report["status"] == "drift"
    assert {"scheduled_days", "shipping_mode=Same Day"} <= set(report["drifted"])


def test_new_categories(orders_df, reference, params) -> None:
    frame = orders_df.head(100).reset_index(drop=True)
    many = frame.copy()
    many.loc[:24, "category_name"] = [f"Nouveauté {i:02d}" for i in range(25)]
    report = drift.compute_drift(as_records(many), reference)
    new = report["new_categories"]
    assert new["share"] == 0.25
    assert new["values"] == [f"Nouveauté {i:02d}" for i in range(drift.MAX_LISTED_CATEGORIES)]
    assert new["drift"] is (0.25 > params.new_category_share_max)
    assert ("category_name=nouvelles catégories" in report["drifted"]) is new["drift"]

    one = frame.copy()
    one.loc[0, "category_name"] = "Nouveauté"
    new = drift.compute_drift(as_records(one), reference)["new_categories"]
    assert new["share"] == 0.01 and new["values"] == ["Nouveauté"]
    assert new["drift"] is (0.01 > params.new_category_share_max)


def market_record(market: str, alert: bool, variant: str = "A") -> dict[str, Any]:
    return {"variant": variant, "input": {"market": market}, "output": {"alert": alert}}


def test_market_alert_rate_drift(params) -> None:
    m = params.min_requests
    reference = {
        "markets": {
            "Europe": {"late_rate_train": 0.55, "n_train": 500, "alert_rate_val": 0.2, "n_val": m},
            "LATAM": {"late_rate_train": 0.6, "n_train": 500, "alert_rate_val": 0.9,
                      "n_val": m - 1},
            "USCA": {"late_rate_train": 0.5, "n_train": 100, "alert_rate_val": 0.4, "n_val": m},
        },
        "alert_reference": {"variant": "A", "split": "val", "threshold": 0.5,
                            "alert_rate_val": 0.4},
    }
    records = (
        [market_record("Europe", True)] * m  # 100 % d'alertes pour 20 % en validation
        + [market_record("LATAM", i % 5 < 2) for i in range(5 * m)]  # 40 % = taux global
        + [market_record("Africa", True)] * (m - 1)  # trop peu de prédictions A
        + [market_record("Africa", False, "B")] * (3 * m)  # variante B : ignorée
    )
    rows = rows_by(drift.market_drift(records, reference, params), "market")
    assert list(rows) == ["Africa", "Europe", "LATAM", "USCA"]
    assert all(set(row) == MARKET_ROW_KEYS for row in rows.values())

    europe = rows["Europe"]  # référence du marché (n_val ≥ min_requests)
    assert (europe["alert_rate_ref"], europe["alert_rate_ref_source"]) == (0.2, "val_market")
    assert europe["n_predictions"] == m and europe["alert_rate_recent"] == 1.0
    assert europe["mean_shift"] == pytest.approx(0.8 / math.sqrt(0.2 * 0.8), abs=1e-4)
    assert europe["drift"] is True and europe["late_rate_train"] == 0.55

    latam = rows["LATAM"]  # trop peu de commandes de validation : taux global
    assert (latam["alert_rate_ref"], latam["alert_rate_ref_source"]) == (0.4, "val_global")
    assert latam["mean_shift"] == pytest.approx(0.0) and latam["drift"] is False

    africa = rows["Africa"]  # absent de la référence, moins de min_requests prédictions A
    assert africa["n_predictions"] == m - 1 and africa["alert_rate_recent"] == 1.0
    assert africa["alert_rate_ref_source"] == "val_global" and africa["late_rate_train"] is None
    assert africa["mean_shift"] is None and africa["drift"] is None

    usca = rows["USCA"]  # aucune prédiction récente
    assert usca["n_predictions"] == 0 and usca["alert_rate_recent"] is None
    assert usca["drift"] is None and usca["late_rate_train"] == 0.5


def test_market_drift_is_reported(orders_df, reference, params) -> None:
    report = drift.compute_drift(as_records(orders_df, alerts=True), reference)
    evaluated = [r for r in report["markets"] if r["n_predictions"] >= params.min_requests]
    assert evaluated and all(r["alert_rate_ref_source"] == "val_market" for r in evaluated)
    drifted = {f"market={r['market']} (taux d'alerte)" for r in evaluated if r["drift"]}
    assert drifted and drifted <= set(report["drifted"]) and report["status"] == "drift"


def test_malformed_lines_skipped_and_last_n(tmp_path, orders_df) -> None:
    records = as_records(orders_df.head(5))
    valid = records[0]
    bad = (
        "pas du JSON",
        "{}",
        "[1, 2]",
        json.dumps({"input": valid["input"]}),  # sortie absente
        json.dumps({**valid, "output": {}}),  # alerte absente
        json.dumps({**valid, "input": {**valid["input"], "order_total": "cher"}}),
        "",  # ligne vide : ni prédiction ni erreur
    )
    path = write_log(tmp_path / "predictions.jsonl", records, bad)
    with open(path, "ab") as fh:
        fh.write(b"\xff\xfe invalide\n")  # UTF-8 invalide

    kept = [{key: record[key] for key in KEPT_RECORD_KEYS} for record in records]
    found, skipped = drift.read_predictions(path)
    assert found == kept and skipped == 7
    found, skipped = drift.read_predictions(path, last=2)
    assert found == kept[-2:] and skipped == 7


#: Écart normalisé exact (puissances de 2, sans erreur d'arrondi) de chaque indicateur du lot
#: ``exact_shift_case``, et part de ses prédictions de catégorie inconnue.
EXACT_SHIFT = 0.5
EXACT_NEW_SHARE = 0.25
#: Prédictions A par marché dans ``exact_shift_case`` (minimum de requêtes des tests de seuil).
EXACT_PER_MARKET = 16


def exact_shift_case() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Référence et prédictions dont chaque écart vaut exactement ``EXACT_SHIFT`` :
    variables numériques à 11 pour une moyenne de 10 (écart-type 2), Same Day à 75 % pour
    50 %, taux d'alerte en Europe à 75 % pour 50 % ; une catégorie inconnue sur quatre.
    Parts des marchés et taux d'alerte en LATAM : sans écart."""
    reference = {
        "numeric": {name: {"mean": 10.0, "std": 2.0} for name in drift.NUMERIC_FEATURES},
        "categorical": {
            "shipping_mode": {"Same Day": 0.5, "Standard Class": 0.5},
            "market": {"Europe": 0.5, "LATAM": 0.5},
        },
        "known_categories": {"category_name": ["Cleats"]},
        "markets": {
            market: {"late_rate_train": 0.5, "n_train": 100, "alert_rate_val": 0.5, "n_val": 100}
            for market in ("Europe", "LATAM")
        },
        "alert_reference": {"variant": "A", "split": "val", "threshold": 0.5,
                            "alert_rate_val": 0.5},
    }
    records = []
    for i in range(2 * EXACT_PER_MARKET):
        europe = i < EXACT_PER_MARKET
        inputs = {
            **dict.fromkeys(drift.NUMERIC_FEATURES, 11.0),
            "shipping_mode": "Standard Class" if i % 4 == 0 else "Same Day",
            "market": "Europe" if europe else "LATAM",
            "category_name": "Nouveauté" if i % 4 == 0 else "Cleats",
        }
        alert = i % 4 != 0 if europe else i % 2 == 0
        records.append({"timestamp": None, "variant": "A", "input": inputs,
                        "output": {"alert": alert}})
    return records, reference


@pytest.mark.parametrize(
    ("delta", "expected"),
    [(-0.01, True), (0.0, False), (0.01, False)],
    ids=["seuil-sous-l-ecart", "seuil-egal-a-l-ecart", "seuil-au-dessus"],
)
def test_thresholds_come_from_params_and_are_strict(delta, expected) -> None:
    """Seuils lus dans ``DriftParams`` (aucune valeur codée en dur) et comparaison stricte :
    un écart égal au seuil n'est pas une dérive (variables numériques, parts, taux d'alerte
    par marché, nouvelles catégories)."""
    records, reference = exact_shift_case()
    params = DriftParams(
        min_requests=EXACT_PER_MARKET,
        mean_shift_threshold=EXACT_SHIFT + delta,
        new_category_share_max=EXACT_NEW_SHARE + delta,
    )
    report = drift.compute_drift(records, reference, params=params)
    numeric = rows_by(report["numeric"], "feature")
    shares = rows_by(report["categorical"], "feature", "value")
    markets = rows_by(report["markets"], "market")
    shifted_rows = [*numeric.values(), shares[("shipping_mode", "Same Day")], markets["Europe"]]
    assert all(row["mean_shift"] == EXACT_SHIFT for row in shifted_rows)
    assert all(row["drift"] is expected for row in shifted_rows)
    assert report["new_categories"]["share"] == EXACT_NEW_SHARE
    assert report["new_categories"]["drift"] is expected
    assert shares[("market", "Europe")]["drift"] is False and markets["LATAM"]["drift"] is False
    assert report["status"] == ("drift" if expected else "ok")
    assert report["mean_shift_threshold"] == params.mean_shift_threshold
    assert report["new_category_share_max"] == params.new_category_share_max


def test_huge_amounts_give_finite_report(tmp_path, orders_df, reference) -> None:
    """Montants énormes mais finis (acceptés par le schéma de l'API) : pas de dépassement de
    capacité, rapport en JSON strict (sans NaN ni infini), dérive signalée."""
    records = as_records(orders_df, orders_df["late"])
    for record in records[:2]:
        record["input"].update(order_total=1e308, sales=1e308)  # somme : 2e308, hors flottants
    records[0]["timestamp"] = math.nan  # horodatage non textuel : ignoré
    log = write_log(tmp_path / "predictions.jsonl", records)
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, reference)
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_OK

    report = strict_json((tmp_path / drift.DRIFT_FILE).read_text("utf-8"))
    numeric = rows_by(report["numeric"], "feature")
    for feature in ("order_total", "sales"):
        expected = 1e308 / len(records) * 2  # divisé d'abord : pas de dépassement
        assert numeric[feature]["mean_recent"] == pytest.approx(expected, rel=1e-3)
        assert numeric[feature]["drift"] is True
    assert report["first_timestamp"] is None and report["status"] == "drift"


def test_mean_or_shift_beyond_float_range_is_drift(reference) -> None:
    """Moyenne ou écart au-delà du plus grand flottant : ni exception, ni infini ; écart non
    renseigné et dérive signalée."""
    biggest = sys.float_info.max
    inputs = [dict.fromkeys(drift.NUMERIC_FEATURES, biggest)] * 3
    rows = drift.numeric_drift(inputs, reference["numeric"], 0.5)
    assert all(
        row["mean_recent"] is None and row["mean_shift"] is None and row["drift"] is True
        for row in rows
    )
    assert drift.mean_shift(biggest, -biggest, 1.0, 0.5) == (None, True)


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------


def test_cli_writes_report_next_to_log(tmp_path, orders_df, reference, capsys) -> None:
    log = write_log(tmp_path / "logs" / "predictions.jsonl", as_records(shifted(orders_df)),
                    ("ligne abîmée",))
    ref = write_reference(tmp_path / "models" / drift.REFERENCE_FILE, reference)
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_OK

    out = log.parent / drift.DRIFT_FILE
    report = json.loads(out.read_text("utf-8"))
    assert set(report) == REPORT_KEYS and report["status"] == "drift"
    assert report["n_predictions"] == len(orders_df) and report["n_skipped_lines"] == 1
    assert sorted(p.name for p in log.parent.iterdir()) == sorted([log.name, out.name])  # sans .tmp
    stdout = capsys.readouterr().out
    assert "Statut : DÉRIVE" in stdout and "Variables en dérive : " in stdout
    assert f"Prédictions analysées : {len(orders_df)}" in stdout and str(out) in stdout
    # Libellés français à l'écran, noms techniques dans le rapport JSON
    assert {"order_total", "shipping_mode=Same Day"} <= set(report["drifted"])
    assert field_label("order_total") in stdout
    assert f"{field_label('shipping_mode')} = Same Day" in stdout
    assert "order_total" not in stdout and "shipping_mode" not in stdout

    custom = tmp_path / "rapports" / "derive.json"
    assert drift.main(["--log", str(log), "--reference", str(ref), "--out", str(custom)]) == 0
    assert json.loads(custom.read_text("utf-8"))["status"] == "drift"


def test_cli_last_n(tmp_path, orders_df, reference) -> None:
    old = as_records(shifted(orders_df))
    recent = as_records(orders_df, orders_df["late"], offset=len(old))
    log = write_log(tmp_path / "logs" / "predictions.jsonl", old + recent)
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, reference)
    out = log.parent / drift.DRIFT_FILE

    assert drift.main(["--log", str(log), "--reference", str(ref)]) == 0
    assert json.loads(out.read_text("utf-8"))["status"] == "drift"
    assert drift.main(["--log", str(log), "--reference", str(ref), "--last", str(len(recent))]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert report["status"] == "ok" and report["n_predictions"] == len(recent)
    assert report["first_timestamp"] == recent[0]["timestamp"]
    assert report["last_timestamp"] == recent[-1]["timestamp"]


def test_cli_empty_log_gives_not_enough_data(tmp_path, reference, capsys) -> None:
    log = write_log(tmp_path / "predictions.jsonl", [])
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, reference)
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == 0
    report = json.loads((tmp_path / drift.DRIFT_FILE).read_text("utf-8"))
    assert report["status"] == "not_enough_data" and report["n_predictions"] == 0
    assert report["first_timestamp"] is None
    assert "pas de verdict" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("reference_text", "log_exists", "expected"),
    [
        # Référence absente : l'option et la variable à vérifier sont citées (pas seulement
        # l'entraînement : avec Docker, le .env désigne le dossier du conteneur).
        (None, True, ("statistiques de référence introuvables", "--reference",
                      "DELAYWATCH_MODEL_DIR")),
        ("{", True, ("statistiques de référence illisibles",)),
        ('{"numeric": {}}', True, ("statistiques de référence incomplètes",)),
        ("ok", False, ("journal des prédictions introuvable",)),
    ],
    ids=["reference-absente", "reference-illisible", "reference-incomplete", "journal-absent"],
)
def test_cli_missing_or_unreadable_files(
    tmp_path, reference, capsys, reference_text, log_exists, expected
) -> None:
    ref = tmp_path / drift.REFERENCE_FILE
    if reference_text == "ok":
        write_reference(ref, reference)
    elif reference_text is not None:
        ref.write_text(reference_text, encoding="utf-8")
    log = tmp_path / "predictions.jsonl"
    if log_exists:
        write_log(log, [])
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_ERROR
    err = capsys.readouterr().err
    assert all(text in err for text in expected) and "Traceback" not in err
    assert not (tmp_path / drift.DRIFT_FILE).exists()


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("numeric", "order_total"), {}),
        (("numeric", "sales", "mean"), math.nan),
        (("numeric", "n_items", "std"), -1.0),
        (("categorical", "market"), ["Europe"]),
        (("categorical", "shipping_mode", "Same Day"), 1.5),
        (("known_categories", "category_name"), None),
        (("markets", "Europe"), [0.5]),
        (("markets", "Europe", "alert_rate_val"), "0,5"),
        (("alert_reference",), [0.5]),
    ],
    ids=[
        "moyenne-absente",
        "moyenne-nan",
        "ecart-type-negatif",
        "parts-en-liste",
        "part-superieure-a-1",
        "categories-connues-nulles",
        "marche-en-liste",
        "taux-d-alerte-texte",
        "reference-d-alerte-en-liste",
    ],
)
def test_cli_rejects_malformed_reference(
    tmp_path, orders_df, reference, capsys, keys, value
) -> None:
    """Référence modifiée à la main ou mal réparée : code 2 et message « incomplètes », même
    avec assez de prédictions pour calculer la dérive (jamais de trace Python)."""
    broken = copy.deepcopy(reference)
    target = broken
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, broken)
    log = write_log(tmp_path / "predictions.jsonl", as_records(orders_df, orders_df["late"]))
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_ERROR
    err = capsys.readouterr().err
    assert "statistiques de référence incomplètes" in err and "Traceback" not in err
    assert not (tmp_path / drift.DRIFT_FILE).exists()


#: Fichiers de paramètres invalides : contenu écrit (``None`` : fichier absent).
INVALID_PARAMS: dict[str, Callable[[], bytes | None]] = {
    "absent": lambda: None,
    "yaml-invalide": lambda: b"seed: [\n",
    "pas-en-utf8": lambda: "# réglages locaux\n".encode("cp1252") + project_params_yaml(),
    "part-hors-bornes": lambda: project_params_yaml(new_category_share_max=1.5),
    "seuil-infini": lambda: project_params_yaml(mean_shift_threshold=math.inf),
}


@pytest.mark.parametrize("content", INVALID_PARAMS.values(), ids=INVALID_PARAMS)
def test_cli_invalid_params_file(
    params_file, tmp_path, orders_df, reference, capsys, content
) -> None:
    """``params.yaml`` absent, illisible ou invalide : code 2, message qui désigne
    ``params.yaml`` (et non le fichier ``.env``), aucune trace, aucun rapport."""
    text = content()
    if text is not None:
        params_file.write_bytes(text)
    log = write_log(tmp_path / "logs" / drift.PREDICTIONS_LOG, as_records(orders_df))
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, reference)
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_ERROR
    err = capsys.readouterr().err
    assert "params.yaml" in err and "DELAYWATCH_PARAMS" in err
    assert ".env" not in err and "Traceback" not in err
    assert not (log.parent / drift.DRIFT_FILE).exists()


def test_cli_thresholds_come_from_params_file(
    params_file, tmp_path, orders_df, reference
) -> None:
    params_file.write_bytes(
        project_params_yaml(min_requests=7, mean_shift_threshold=0.25, new_category_share_max=0.05)
    )
    log = write_log(tmp_path / "logs" / drift.PREDICTIONS_LOG, as_records(orders_df.head(7)))
    ref = write_reference(tmp_path / drift.REFERENCE_FILE, reference)
    assert drift.main(["--log", str(log), "--reference", str(ref)]) == drift.EXIT_OK
    report = json.loads((log.parent / drift.DRIFT_FILE).read_text("utf-8"))
    assert report["status"] != "not_enough_data"  # 7 prédictions suffisent ici
    assert (report["min_requests"], report["mean_shift_threshold"]) == (7, 0.25)
    assert report["new_category_share_max"] == 0.05


@pytest.mark.parametrize(
    ("env_file", "variables", "expected"),
    [
        ("# réglages locaux\n".encode("cp1252"), {}, "encodage UTF-8 attendu"),
        (b"", {"DELAYWATCH_ENV": "production"}, "réglage(s) : env"),
    ],
    ids=["env-pas-en-utf8", "reglage-invalide"],
)
def test_cli_invalid_settings(
    tmp_path, monkeypatch, capsys, env_file, variables, expected
) -> None:
    """Fichier ``.env`` (de ce dossier temporaire) ou variable invalide : code 2, message
    français, aucune trace, jamais la valeur du réglage."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_bytes(env_file)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    assert drift.main([]) == drift.EXIT_ERROR
    err = capsys.readouterr().err
    assert expected in err and ".env" in err and "Traceback" not in err
    assert "production" not in err


def test_write_report_retries_while_report_is_read(tmp_path, monkeypatch) -> None:
    """Windows refuse le remplacement tant que l'API lit l'ancien rapport : nouveaux essais
    rapprochés, puis erreur claire ; fichier temporaire unique, jamais laissé sur le disque."""
    out = drift.write_report({"status": "ok"}, tmp_path / drift.DRIFT_FILE)
    temporaries: list[Path] = []
    refusals = [2]  # remplacements encore refusés (rapport ouvert par /stats)
    real_replace = Path.replace

    def replace(self: Path, target: Path) -> Path:
        temporaries.append(self)
        if refusals[0] > 0:
            refusals[0] -= 1
            raise PermissionError("rapport ouvert par l'API")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    waits: list[float] = []
    drift.write_report({"status": "drift"}, out, sleep=waits.append)
    assert json.loads(out.read_text("utf-8")) == {"status": "drift"}
    assert len(waits) == 2 and len(set(temporaries)) == 1
    assert temporaries[0].parent == tmp_path

    refusals[0] = drift.REPLACE_ATTEMPTS  # rapport jamais relâché
    with pytest.raises(drift.DriftError, match="écriture du rapport impossible"):
        drift.write_report({"status": "ok"}, out, sleep=waits.append)
    assert json.loads(out.read_text("utf-8")) == {"status": "drift"}  # ancien rapport intact
    assert [p.name for p in tmp_path.iterdir()] == [out.name]  # aucun fichier temporaire
    assert temporaries[-1] != temporaries[0]  # un nom temporaire par écriture


@pytest.mark.parametrize("value", ["0", "-3", "abc"])
def test_cli_rejects_invalid_last(value, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        drift.main(["--last", value])
    assert exc.value.code == 2
    assert "entier strictement positif" in capsys.readouterr().err


def test_cli_default_paths_come_from_settings(
    tmp_path, monkeypatch, orders_df, reference
) -> None:
    monkeypatch.chdir(tmp_path)  # aucun fichier .env du développeur n'est lu
    monkeypatch.setenv("DELAYWATCH_LOG_DIR", str(tmp_path / "journaux"))
    monkeypatch.setenv("DELAYWATCH_MODEL_DIR", str(tmp_path / "modeles"))
    write_log(tmp_path / "journaux" / drift.PREDICTIONS_LOG, as_records(orders_df))
    write_reference(tmp_path / "modeles" / drift.REFERENCE_FILE, reference)
    assert drift.main([]) == 0
    report = json.loads((tmp_path / "journaux" / drift.DRIFT_FILE).read_text("utf-8"))
    assert report["n_predictions"] == len(orders_df)


# ---------------------------------------------------------------------------
# Exposition : /stats et page « Pilotage »
# ---------------------------------------------------------------------------


def test_file_names_match_the_api() -> None:
    from delaywatch.api import main as api_main

    assert drift.PREDICTIONS_LOG == api_main.PREDICTIONS_LOG
    assert drift.DRIFT_FILE == api_main.DRIFT_FILE


def test_stats_returns_written_report(
    make_client, trained_models_dir, tmp_path, params
) -> None:
    log_dir = tmp_path / "journaux"
    client = make_client(log_dir=log_dir)
    order = {**PREDICT_EXAMPLE, "shipping_mode": "Same Day", "scheduled_days": 0,
             "order_total": PREDICT_EXAMPLE["order_total"] * 20,
             "sales": PREDICT_EXAMPLE["sales"] * 20}
    for _ in range(params.min_requests):
        assert client.post("/v1/predict", json=order, headers=HEADERS).status_code == 200
    assert client.get("/stats", headers=HEADERS).json()["drift"] is None

    reference = trained_models_dir / drift.REFERENCE_FILE
    log = log_dir / drift.PREDICTIONS_LOG
    assert drift.main(["--log", str(log), "--reference", str(reference)]) == 0
    report = json.loads((log_dir / drift.DRIFT_FILE).read_text("utf-8"))
    assert report["n_predictions"] == params.min_requests and report["status"] == "drift"
    assert client.get("/stats", headers=HEADERS).json()["drift"] == report


def test_pilotage_page_shows_market_drift(api_client, tmp_path, orders_df, reference) -> None:
    """Taux d'alerte en dérive (une alerte pour chaque prédiction) : marchés à « Oui » dans
    le tableau et entrées « taux d'alerte » sous « Variables en dérive »."""
    report = drift.compute_drift(as_records(shifted(orders_df), True), reference)
    drifted_markets = {row["market"] for row in report["markets"] if row["drift"]}
    assert drifted_markets
    drift.write_report(report, tmp_path / "logs" / drift.DRIFT_FILE)  # dossier de l'API

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.session_state["client"] = DelayWatchClient(
        "http://testserver", TEST_API_KEY, http_client=api_client
    )
    at.run()
    at.radio(key="nav_page").set_value("Pilotage").run()
    assert not at.exception, [e.value for e in at.exception]
    (markets,) = [f.value for f in at.dataframe if "Taux d'alerte récent" in f.value.columns]
    assert set(markets.loc[markets["Dérive"] == "Oui", "Marché"]) == drifted_markets
    # Liste « Variables en dérive » (Markdown échappé : barres obliques retirées)
    (listed,) = [m.value.replace("\\", "") for m in at.markdown if "Variables en dérive" in m.value]
    for market in drifted_markets:
        assert f"{field_label('market')} = {market} (taux d'alerte)" in listed


# ---------------------------------------------------------------------------
# De bout en bout : simulation → journal de l'API → dérive → /stats → « Pilotage »
# ---------------------------------------------------------------------------

#: Graine des lots simulés : le lot décalé reprend les commandes du lot normal.
SIMULATION_SEED = 0


def no_wait(seconds: float) -> None:
    """Attente sur HTTP 429 : la limite de débit de ``api_client`` n'est jamais atteinte."""
    raise AssertionError(f"attente inattendue de {seconds} s")


@pytest.fixture()
def fixture_splits(trained_models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """``params.yaml`` du projet qui a entraîné ``trained_models_dir`` : la simulation tire ses
    commandes dans ses parties préparées, jamais dans ``data/processed`` du développeur."""
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(trained_models_dir.parent / "params.yaml"))
    get_params.cache_clear()
    yield
    get_params.cache_clear()


def simulate_then_drift(
    client: DelayWatchClient, log: Path, reference: Path, n: int, *options: str
) -> dict[str, Any]:
    """Envoie ``n`` commandes simulées à l'API, calcule la dérive sur ces ``n`` dernières
    prédictions du journal (``--last``) et retourne le rapport écrit à côté du journal."""
    argv = ["--n", str(n), "--seed", str(SIMULATION_SEED), *options]
    assert simulate.main(argv, client=client, sleep=no_wait) == 0
    args = ["--log", str(log), "--reference", str(reference), "--last", str(n)]
    assert drift.main(args) == drift.EXIT_OK
    return json.loads((log.parent / drift.DRIFT_FILE).read_text("utf-8"))


def test_simulation_drift_stats_and_pilotage(
    api_client, trained_models_dir, tmp_path, fixture_splits, params, capsys
) -> None:
    n = 4 * params.min_requests
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)
    log = tmp_path / "logs" / drift.PREDICTIONS_LOG  # journal écrit par api_client
    reference = trained_models_dir / drift.REFERENCE_FILE

    # Trafic normal tiré de la validation : la source qui correspond aux deux références
    # (variables : même générateur que l'entraînement ; taux d'alerte de A : mesuré sur ces
    # commandes). La validation de la fixture est petite (moins de cent commandes) et son
    # taux d'alerte s'écarte nettement de celui du même modèle sur des commandes neuves :
    # avec --source synthetic ou train, le taux d'alerte par marché dérive souvent pour
    # cette seule raison (voir test_synthetic_traffic_shift_detected).
    normal = simulate_then_drift(client, log, reference, n, "--source", "val")
    assert normal["status"] == "ok", normal["drifted"]
    assert normal["drifted"] == [] and "DÉRIVE" not in normal["message"]
    assert normal["n_predictions"] == n and normal["n_skipped_lines"] == 0
    evaluated = [row for row in normal["markets"] if row["n_predictions"] >= params.min_requests]
    assert evaluated and all(row["drift"] is False for row in evaluated)
    assert "Statut : pas de dérive" in capsys.readouterr().out

    # Mêmes commandes, décalées : DÉRIVE sur les n dernières prédictions
    report = simulate_then_drift(client, log, reference, n, "--source", "val", "--shift")
    assert report["status"] == "drift" and "DÉRIVE" in report["message"]
    assert {"order_total", "sales", "shipping_mode=Same Day"} <= set(report["drifted"])
    assert report["n_predictions"] == n
    first_shifted = datetime.fromisoformat(report["first_timestamp"])
    assert first_shifted > datetime.fromisoformat(normal["last_timestamp"])
    assert "Statut : DÉRIVE" in capsys.readouterr().out

    # Clés du contrat, dont celles que lit ui/app.py
    assert set(report) == REPORT_KEYS
    assert all(set(row) == NUMERIC_ROW_KEYS for row in report["numeric"])
    assert all(set(row) == CATEGORICAL_ROW_KEYS for row in report["categorical"])
    assert set(report["new_categories"]) == NEW_CATEGORY_KEYS
    assert all(set(row) == MARKET_ROW_KEYS for row in report["markets"])

    # /stats renvoie le rapport tel quel
    stats = client.stats()
    assert stats["drift"] == report and stats["n_predictions"] == 2 * n

    # Page « Pilotage » : vrai client, API en mémoire, rapport réel
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.session_state["client"] = client
    at.run()
    at.radio(key="nav_page").set_value("Pilotage").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("DÉRIVE" in e.value for e in at.error)
    assert any("Variables en dérive" in e.value for e in at.markdown)

    def frame(column: str) -> pd.DataFrame:
        (found,) = [f.value for f in at.dataframe if column in f.value.columns]
        return found

    numeric = frame("Moyenne récente").set_index("Variable")
    assert numeric.loc[field_label("order_total"), "Dérive"] == "Oui"
    shares = frame("Part récente").set_index(["Variable", "Valeur"])
    assert shares.loc[(field_label("shipping_mode"), "Same Day"), "Dérive"] == "Oui"
    markets = frame("Taux d'alerte récent")
    assert set(markets["Marché"]) == {row["market"] for row in report["markets"]}
    assert not markets["Taux de retard réel (entraînement)"].isin(["—"]).any()


def test_synthetic_traffic_shift_detected(api_client, trained_models_dir, tmp_path, params) -> None:
    """Sans données préparées (``--source synthetic``) : variables et parts du trafic normal
    restent sous les seuils ; le trafic décalé est signalé (« DÉRIVE »)."""
    n = 2 * params.min_requests
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)
    log = tmp_path / "logs" / drift.PREDICTIONS_LOG
    reference = trained_models_dir / drift.REFERENCE_FILE

    normal = simulate_then_drift(client, log, reference, n, "--source", "synthetic")
    assert normal["n_predictions"] == n
    assert not any(row["drift"] for row in normal["numeric"] + normal["categorical"])
    assert normal["new_categories"]["drift"] is False

    shifted = simulate_then_drift(client, log, reference, n, "--source", "synthetic", "--shift")
    assert shifted["status"] == "drift" and "DÉRIVE" in shifted["message"]
    assert {"order_total", "sales", "shipping_mode=Same Day"} <= set(shifted["drifted"])


def test_write_report_unencodable_text_is_a_drift_error(tmp_path: Path) -> None:
    """Journal modifié à la main (caractère isolé non encodable en UTF-8) : erreur française
    (code 2 dans la CLI), pas de trace ni de fichier temporaire oublié."""
    with pytest.raises(drift.DriftError, match="écriture du rapport impossible"):
        drift.write_report({"drifted": ["category_name=\ud800"]}, tmp_path / "r.json")
    assert list(tmp_path.iterdir()) == []

