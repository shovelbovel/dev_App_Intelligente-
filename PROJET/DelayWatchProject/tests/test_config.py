"""Tests de la configuration centrale (params.yaml, réglages, listes de colonnes)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from delaywatch import config


def test_params_yaml_loads() -> None:
    params = config.get_params()
    assert params.seed == 42
    assert params.data.encoding == "latin-1"
    assert params.split.train_end < params.split.val_start < params.split.test_start
    assert params.api.version_prefix == "/v1"


def test_params_reject_incoherent_split(tmp_path: Path) -> None:
    raw = yaml.safe_load(config.params_path().read_text(encoding="utf-8"))
    raw["split"]["val_start"] = "2016-01-01"
    bad = tmp_path / "params.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        config.load_params(bad)


def test_params_reject_unknown_key(tmp_path: Path) -> None:
    raw = yaml.safe_load(config.params_path().read_text(encoding="utf-8"))
    raw["unknown_section"] = {}
    bad = tmp_path / "params.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        config.load_params(bad)


def test_params_yaml_rag_llm_budget_fits_answer_timeout() -> None:
    """``params.yaml`` se charge : attente du modèle (tentatives comprises) inférieure à
    l'attente du client."""
    rag = config.load_params().rag
    assert rag.llm.timeout_seconds * (rag.llm.max_retries + 1) < rag.answer_timeout_seconds


@pytest.mark.parametrize(
    ("timeout_seconds", "max_retries", "answer_timeout_seconds"),
    [(40, 2, 100), (50, 1, 100), (100, 0, 100)],
)
def test_params_reject_llm_budget_over_answer_timeout(
    tmp_path: Path, timeout_seconds: float, max_retries: int, answer_timeout_seconds: float
) -> None:
    raw = yaml.safe_load(config.params_path().read_text(encoding="utf-8"))
    raw["rag"]["llm"]["timeout_seconds"] = timeout_seconds
    raw["rag"]["llm"]["max_retries"] = max_retries
    raw["rag"]["answer_timeout_seconds"] = answer_timeout_seconds
    bad = tmp_path / "params.yaml"
    bad.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValidationError, match="avant que le client cesse d'attendre"):
        config.load_params(bad)


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELAYWATCH_ENV", "test")
    monkeypatch.setenv("DELAYWATCH_CORS_ORIGINS", "http://a.example, http://b.example")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    settings = config.Settings(_env_file=None)
    assert settings.env == "test"
    assert settings.cors_origin_list == ["http://a.example", "http://b.example"]
    assert settings.database_url == "sqlite:///:memory:"


def test_raw_columns_complete() -> None:
    assert len(config.RAW_COLUMNS) == 53
    assert len(set(config.RAW_COLUMNS)) == 53
    for col in config.DROPPED_AT_INGESTION + config.LEAKAGE_COLUMNS + config.EXCLUDED_COLUMNS:
        assert col in config.RAW_COLUMNS


def test_feature_lists_have_no_forbidden_column() -> None:
    forbidden = {
        c.lower()
        for c in config.LEAKAGE_COLUMNS
        + config.DROPPED_AT_INGESTION
        + config.EXCLUDED_COLUMNS
        + [config.TARGET_CLASSIF, config.TARGET_REGRESSION, "days_real", "delivery_status",
           "late_delivery_risk"]
    }
    for features in (config.FEATURES_A, config.FEATURES_B):
        assert not forbidden & {f.lower() for f in features}
    assert config.PREP_FEATURE not in config.FEATURES_A
    assert config.FEATURES_B == config.FEATURES_A + [config.PREP_FEATURE]
