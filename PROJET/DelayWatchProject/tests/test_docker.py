"""Tests de l'image Docker, de Compose et du déploiement.

Les tests statiques (lecture des fichiers) tournent toujours ; la construction réelle de
l'image porte le marqueur ``docker`` et est ignorée si Docker ne répond pas.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from delaywatch.config import PROJECT_ROOT

COMPOSE_FILES = [PROJECT_ROOT / "compose.yaml", PROJECT_ROOT / "deploy" / "compose.yaml"]
TEST_IMAGE = "delaywatch:test"


def _instructions() -> list[str]:
    """Instructions du Dockerfile, sans commentaires, lignes continuées recollées."""
    text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    joined = "\n".join(lines).replace("\\\n", " ")
    return [line.strip() for line in joined.splitlines() if line.strip()]


def _position(instructions: list[str], start: str) -> int:
    return next(i for i, line in enumerate(instructions) if line.startswith(start))


def _compose(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _env_keys(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def test_dependencies_installed_before_code() -> None:
    lines = _instructions()
    install = _position(lines, "RUN pip install --no-cache-dir -r requirements-docker.txt")
    assert install < _position(lines, "COPY delaywatch/")
    assert install < _position(lines, "COPY ui/")


def test_image_runs_as_non_root_with_healthcheck() -> None:
    lines = _instructions()
    users = [line.split()[1] for line in lines if line.startswith("USER ")]
    assert users and users[-1] not in {"root", "0"}
    assert any(line.startswith("HEALTHCHECK") and "/health" in line for line in lines)


def test_image_copies_no_data_model_or_secret() -> None:
    copied = " ".join(line for line in _instructions() if line.startswith(("COPY", "ADD")))
    for forbidden in ("data/raw", "models/", ".env", "COPY . "):
        assert forbidden not in copied
    assert "params.yaml" in copied  # lu par l'API au démarrage
    ignored = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {".env", "data/", "models/", "logs/", "mlruns/"} <= set(ignored)


def test_docker_requirements_match_project() -> None:
    """Mêmes bornes que requirements.txt ; aucun outil de développement dans l'image."""

    def read(name: str) -> set[str]:
        lines = (PROJECT_ROOT / name).read_text(encoding="utf-8").splitlines()
        return {line.strip() for line in lines if line.strip() and not line.startswith("#")}

    docker = {line.replace("xgboost-cpu", "xgboost") for line in read("requirements-docker.txt")}
    assert docker <= read("requirements.txt")
    names = {line.split(">=")[0].split("[")[0] for line in docker}
    assert names.isdisjoint({"mlflow", "dvc", "pytest", "ruff", "jupyter", "matplotlib"})


@pytest.mark.parametrize("path", COMPOSE_FILES, ids=["dev", "deploy"])
def test_compose_services(path: Path) -> None:
    services = _compose(path)["services"]
    assert set(services) == {"api", "ui", "db"}
    assert "./models:/app/models:ro" in services["api"]["volumes"]
    assert services["ui"]["environment"]["DELAYWATCH_API_URL"] == "http://api:8000"
    assert "@db:5432/" in services["api"]["environment"]["DATABASE_URL"]
    assert "DATABASE_URL" not in services["ui"]["environment"]
    assert "env_file" not in services["ui"]
    assert services["db"]["image"].startswith("postgres:16")
    assert "ports" not in services["db"]  # base jamais exposée
    assert services["api"]["depends_on"]["db"]["condition"] == "service_healthy"


def test_deploy_needs_no_source_code() -> None:
    services = _compose(PROJECT_ROOT / "deploy" / "compose.yaml")["services"]
    assert all("build" not in service for service in services.values())
    # Une seule ligne du .env change la version de l'API et de l'interface (retour arrière)
    assert services["api"]["image"] == services["ui"]["image"]
    assert services["api"]["image"].startswith("${DELAYWATCH_IMAGE")


@pytest.mark.parametrize("folder", [".", "deploy"])
def test_env_example_has_only_placeholders(folder: str) -> None:
    values = _env_keys(PROJECT_ROOT / folder / ".env.example")
    assert values["DELAYWATCH_API_KEY"] == "change-me"
    assert values["POSTGRES_PASSWORD"] == "change-me"
    assert values["RAG_LLM_API_KEY"] == ""
    # Valeurs propres aux conteneurs : réglées par compose ou l'image, sinon le même .env
    # casserait le lancement en local.
    assert {"DATABASE_URL", "DELAYWATCH_MODEL_DIR", "DELAYWATCH_API_URL"}.isdisjoint(values)


@pytest.mark.docker
@pytest.mark.slow
def test_real_build_contains_no_data_model_or_secret() -> None:
    """Construit l'image et inspecte son contenu."""
    build = subprocess.run(
        ["docker", "build", "-t", TEST_IMAGE, str(PROJECT_ROOT)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
        check=False,
    )
    assert build.returncode == 0, build.stderr[-3000:]
    script = (
        "import os, pathlib, delaywatch.api.main;"
        "names = [p.name for p in pathlib.Path('/app').rglob('*') if p.is_file()];"
        "bad = [n for n in names if n == '.env' or n.endswith(('.joblib', '.csv', '.parquet'))];"
        "print(os.getuid(), len(bad))"
    )
    result = subprocess.run(
        ["docker", "run", "--rm", "-e", "DELAYWATCH_ENV=test", TEST_IMAGE, "python", "-c", script],
        check=True, capture_output=True, text=True, timeout=180,
    )
    uid, n_bad = result.stdout.split()
    assert int(uid) != 0
    assert int(n_bad) == 0
