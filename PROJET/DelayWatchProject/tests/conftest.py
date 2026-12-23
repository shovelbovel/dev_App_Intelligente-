"""Configuration commune des tests.

- saut automatique des tests marqués ``docker`` (Docker absent) et ``needs_data``
  (vrai CSV absent) ;
- fixtures de données synthétiques (``raw_sample_df``, ``orders_df``), projet temporaire
  (``tmp_project``, ``prepared_project``) ;
- API (phase 3) : ``trained_models_dir`` (petits modèles entraînés une fois par session sur
  l'échantillon synthétique), ``make_client`` (fabrique de ``TestClient`` avec SQLite et
  journaux temporaires) et ``api_client`` (client prêt, clé ``TEST_API_KEY``) ;
- assistant procédures (phase 7) : pour chaque test, ``RAG_LLM_API_KEY`` forcée à vide,
  ``ANTHROPIC_API_KEY`` retirée et cache de ``get_settings()`` vidé avant et après
  (``_no_llm_api_key``) : aucun test n'appelle un modèle de langage externe.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from delaywatch import config
from delaywatch.config import get_params
from delaywatch.data.features import add_calendar_features, add_prep_time
from delaywatch.data.ingest import drop_personal_columns, filter_cancelled
from delaywatch.data.preprocess import aggregate_orders, build_targets, parse_dates
from delaywatch.data.sample import make_sample

SAMPLE_ORDERS = 400
SAMPLE_SEED = 0
TEST_API_KEY = "cle-de-test-0123456789"


@pytest.fixture(autouse=True)
def _no_llm_api_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Aucun test n'appelle un modèle de langage externe : ``RAG_LLM_API_KEY`` est forcée à
    vide (mode extractif) et ``ANTHROPIC_API_KEY`` (lue par défaut par le SDK ``anthropic``)
    est retirée.

    Une variable d'environnement vide l'emporte sur le fichier ``.env`` du développeur : une
    vraie clé qui s'y trouverait n'est jamais lue. Le cache de ``get_settings()`` est vidé
    avant et après chaque test : il a pu être rempli, avec la vraie clé, avant cette
    fixture (import de ``delaywatch.api.main`` pendant la collecte, qui crée l'application).
    Une valeur passée explicitement à ``Settings(rag_llm_api_key=...)`` reste prioritaire
    (tests du mode génératif, avec un client factice).
    """
    monkeypatch.setenv("RAG_LLM_API_KEY", "")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


@pytest.fixture(scope="session")
def raw_sample_df() -> pd.DataFrame:
    """CSV brut synthétique (53 colonnes), petit pour des tests rapides."""
    return make_sample(n_orders=SAMPLE_ORDERS, seed=SAMPLE_SEED)


@pytest.fixture(scope="session")
def orders_df(raw_sample_df: pd.DataFrame) -> pd.DataFrame:
    """Commandes agrégées (cibles + variables) construites en mémoire depuis l'échantillon."""
    items = filter_cancelled(drop_personal_columns(raw_sample_df))
    orders = build_targets(aggregate_orders(parse_dates(items)))
    return add_prep_time(add_calendar_features(orders))


@dataclass
class TmpProject:
    """Projet temporaire : dossiers de données et ``params.yaml`` surchargé."""

    root: Path
    raw_dir: Path
    processed_dir: Path
    params_file: Path


def write_tmp_params(tmp_path: Path) -> Path:
    """Copie ``params.yaml`` en dirigeant données, modèles, rapports et MLflow vers
    ``tmp_path`` (grilles réduites pour des tests rapides) ; retourne le fichier écrit."""
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    params = yaml.safe_load(config.params_path().read_text(encoding="utf-8"))
    params["data"]["raw_path"] = str(raw_dir / "sample.csv")
    params["data"]["processed_dir"] = str(processed_dir)
    params["paths"] = {
        "models_dir": str(tmp_path / "models"),
        "reports_dir": str(tmp_path / "reports"),
    }
    params["mlflow"]["store_dir"] = str(tmp_path / "mlruns")
    # Grilles réduites : tests rapides, mêmes familles que la configuration réelle
    params["model"]["classifier_candidates"] = {
        "logreg": [{"alpha": 1.0}],
        "random_forest": [{"n_estimators": 20, "max_depth": 6}],
        "xgboost": [{"n_estimators": 30, "max_depth": 3}],
    }
    params["model"]["regressor_candidates"] = {
        "linear": [{}],
        "xgboost": [{"n_estimators": 30, "max_depth": 3}],
    }
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")
    return params_file


@pytest.fixture()
def tmp_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TmpProject]:
    """Projet temporaire activé via ``DELAYWATCH_PARAMS`` ; le cache des paramètres est vidé
    avant et après."""
    params_file = write_tmp_params(tmp_path)
    raw_dir, processed_dir = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(params_file))
    get_params.cache_clear()
    yield TmpProject(tmp_path, raw_dir, processed_dir, params_file)
    get_params.cache_clear()


@pytest.fixture()
def prepared_project(tmp_project: TmpProject) -> TmpProject:
    """Projet temporaire avec données synthétiques déjà ingérées, agrégées et découpées."""
    from delaywatch.data.ingest import run as run_ingest
    from delaywatch.data.preprocess import run as run_preprocess
    from delaywatch.data.sample import write_sample
    from delaywatch.data.split import run as run_split

    raw = write_sample(tmp_project.raw_dir / "sample.csv", n_orders=600, seed=3)
    run_ingest(raw, tmp_project.processed_dir)
    run_preprocess(tmp_project.processed_dir)
    run_split(tmp_project.processed_dir)
    return tmp_project


def _docker_available() -> bool:
    """Vrai si le démon Docker répond."""
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _real_data_available() -> bool:
    """Vrai si le CSV DataCo réel est présent à l'emplacement de ``params.yaml``."""
    params = get_params()
    return params.resolve(params.data.raw_path).exists()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Ignore les tests dont la ressource requise (Docker, données réelles) est absente."""
    need_docker = any("docker" in item.keywords for item in items)
    need_data = any("needs_data" in item.keywords for item in items)
    docker_ok = _docker_available() if need_docker else True
    data_ok = _real_data_available() if need_data else True
    skip_docker = pytest.mark.skip(reason="Docker indisponible")
    skip_data = pytest.mark.skip(reason="CSV DataCo réel absent de data/raw/")
    for item in items:
        if "docker" in item.keywords and not docker_ok:
            item.add_marker(skip_docker)
        if "needs_data" in item.keywords and not data_ok:
            item.add_marker(skip_data)


# ---------------------------------------------------------------------------
# API (phase 3)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def trained_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Petits modèles A, B et régresseur entraînés une fois sur l'échantillon synthétique."""
    from delaywatch.data.ingest import run as run_ingest
    from delaywatch.data.preprocess import run as run_preprocess
    from delaywatch.data.sample import write_sample
    from delaywatch.data.split import run as run_split
    from delaywatch.models import train_classifier, train_regressor
    from delaywatch.tracking import write_model_info

    root = tmp_path_factory.mktemp("trained")
    params_file = write_tmp_params(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DELAYWATCH_PARAMS", str(params_file))
        get_params.cache_clear()
        try:
            raw = write_sample(root / "data" / "raw" / "sample.csv", n_orders=600, seed=4)
            run_ingest(raw, root / "data" / "processed")
            run_preprocess(root / "data" / "processed")
            run_split(root / "data" / "processed")
            train_classifier.run(["A", "B"], track=False)
            train_regressor.run(track=False)
            write_model_info(root / "models")
        finally:
            get_params.cache_clear()
    return root / "models"


@pytest.fixture()
def make_client(
    trained_models_dir: Path, tmp_path: Path
) -> Iterator[Callable[..., TestClient]]:
    """Fabrique de clients : ``make_client(env="dev", rate_limit="2/minute", …)``.

    Chaque client a sa base SQLite et ses journaux dans ``tmp_path`` ; les clients ouverts
    sont fermés en fin de test.
    """
    from delaywatch.api.main import create_app
    from delaywatch.config import Settings

    opened: list[TestClient] = []

    def factory(**overrides: object) -> TestClient:
        values: dict[str, object] = {
            "env": "test",
            "api_key": TEST_API_KEY,
            "model_dir": trained_models_dir,
            "log_dir": tmp_path / "logs",
            "database_url": f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
            "rate_limit": "1000/minute",
            "cors_origins": "http://localhost:8501",
        }
        values.update(overrides)
        client = TestClient(create_app(Settings(_env_file=None, **values)))
        client.__enter__()
        opened.append(client)
        return client

    yield factory
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture()
def api_client(make_client: Callable[..., TestClient]) -> TestClient:
    """Client de test de l'API (environnement test, clé ``TEST_API_KEY``, SQLite)."""
    return make_client()
