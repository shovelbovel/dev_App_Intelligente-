"""Tests du suivi MLflow (``data_md5``) et de la fiche ``model_info.json``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from delaywatch import tracking


def test_file_md5(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"delaywatch")
    assert tracking.file_md5(f) == hashlib.md5(b"delaywatch").hexdigest()
    f2 = tmp_path / "y.bin"
    f2.write_bytes(b"delaywatch")
    assert tracking.file_md5(f) == tracking.file_md5(f2)


def test_model_version_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracking, "_git", lambda *args: None)
    assert tracking.model_version("abcdef0123456789") == "0.1.0+abcdef01"


def test_model_version_ignores_tags_of_other_projects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dépôt partagé avec les TP : seuls les tags ``v*`` donnent la version du modèle."""
    calls: list[tuple[str, ...]] = []

    def fake_git(*args: str) -> str:
        calls.append(args)
        return "v0.1.0"

    monkeypatch.setattr(tracking, "_git", fake_git)
    assert tracking.model_version("abcdef0123456789") == "v0.1.0"
    assert calls[0][calls[0].index("--match") + 1] == "v*"


@pytest.mark.slow
def test_run_logs_data_md5(tmp_project) -> None:
    import mlflow

    data = tmp_project.processed_dir / "train.parquet"
    data.write_bytes(b"donnees d'entrainement")
    with tracking.start_run("test", {"model": {"family": "xgboost"}}, data_path=data) as run:
        tracking.log_metrics({"f1": 0.5, "nested": {"auc": 0.7}, "label": "texte"}, prefix="val")
    stored = mlflow.get_run(run.info.run_id)
    assert stored.data.params["data_md5"] == tracking.file_md5(data)
    assert stored.data.tags["data_md5"] == tracking.file_md5(data)
    assert stored.data.params["model.family"] == "xgboost"
    assert stored.data.metrics["val.f1"] == 0.5
    assert stored.data.metrics["val.nested.auc"] == 0.7
    # magasin dans le dossier temporaire, pas dans le projet
    assert (tmp_project.root / "mlruns" / "mlflow.db").exists()


def test_model_info_written_with_required_keys(tmp_project) -> None:
    models = tmp_project.root / "models"
    variant = {
        "model": "classifier_A.joblib", "family": "logreg", "params": {}, "threshold": 0.5,
        "threshold_strategy": "max_f1_min_precision", "metrics_val": {"f1": 0.7},
        "threshold_reference": 0.4, "metrics_val_reference": {"f1": 0.72},
        "features": ["shipping_mode"], "candidates": [{"ignored": True}],
    }
    tracking.write_json(models / tracking.CLASSIFIER_INFO_FILE,
                        {"data_md5": "0123456789abcdef", "variants": {"A": variant, "B": variant}})
    tracking.write_json(models / tracking.REGRESSOR_INFO_FILE,
                        {"model": "regressor_A.joblib", "family": "linear", "params": {},
                         "metrics_val": {"mae": 1.0}, "features": ["shipping_mode"]})
    path = tracking.write_model_info(models)
    info = json.loads(path.read_text("utf-8"))
    assert {"version", "trained_at", "data_md5", "variants", "regressor"} <= set(info)
    assert {"model", "threshold", "metrics_val", "features"} <= set(info["variants"]["A"])
    assert "candidates" not in info["variants"]["A"]
    assert info["regressor"]["model"] == "regressor_A.joblib"
    assert info["trained_at"].endswith("+00:00")


def test_model_info_requires_training(tmp_project) -> None:
    with pytest.raises(FileNotFoundError):
        tracking.build_model_info(tmp_project.root / "vide")
