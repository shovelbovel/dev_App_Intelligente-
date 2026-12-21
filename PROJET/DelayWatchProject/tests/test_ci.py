"""Tests statiques du workflow d'intégration continue (GitHub Actions)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from delaywatch.config import PROJECT_ROOT

SUBFOLDER = "PROJET/DelayWatchProject"
TAG_CONDITION = "startsWith(github.ref, 'refs/tags/v')"


def workflow_path() -> Path:
    """Workflow à la racine du dépôt, seul endroit lu par GitHub."""
    return PROJECT_ROOT.parent.parent / ".github" / "workflows" / "delaywatch-ci.yml"


@pytest.fixture(scope="module")
def workflow() -> dict[Any, Any]:
    return yaml.safe_load(workflow_path().read_text(encoding="utf-8"))


def _runs(job: dict[str, Any]) -> list[str]:
    return [step.get("run", "") for step in job["steps"]]


def _index(runs: list[str], text: str) -> int:
    """Position de la première étape contenant ``text``."""
    return next(i for i, run in enumerate(runs) if text in run)


def test_runs_in_project_subfolder(workflow: dict[Any, Any]) -> None:
    assert workflow["defaults"]["run"]["working-directory"] == SUBFOLDER
    triggers = workflow[True]  # YAML 1.1 lit la clé « on » comme le booléen vrai
    assert triggers["push"]["tags"] == ["v*"]
    for event in ("push", "pull_request"):
        assert f"{SUBFOLDER}/**" in triggers[event]["paths"]


def test_jobs_and_order(workflow: dict[Any, Any]) -> None:
    jobs = workflow["jobs"]
    assert set(jobs) == {"test", "image"}
    assert jobs["image"]["needs"] == "test"
    runs = _runs(jobs["test"])
    steps = ["pip install", "ruff check", "delaywatch.data.sample", "train_classifier", "pytest"]
    positions = [_index(runs, text) for text in steps]
    assert positions == sorted(positions)


def test_python_version_supports_scikit_learn(workflow: dict[Any, Any]) -> None:
    """scikit-learn ≥ 1.10 exige Python 3.12."""
    setup = next(
        s for s in workflow["jobs"]["test"]["steps"] if "setup-python" in s.get("uses", "")
    )
    major, minor = (int(p) for p in str(setup["with"]["python-version"]).split("."))
    assert (major, minor) >= (3, 12)


def test_ci_never_uses_real_data(workflow: dict[Any, Any]) -> None:
    runs = "\n".join(_runs(workflow["jobs"]["test"]))
    assert "DataCoSupplyChainDataset" not in runs
    assert "not needs_data" in runs


def test_image_published_only_on_version_tag(workflow: dict[Any, Any]) -> None:
    steps = workflow["jobs"]["image"]["steps"]
    publishing = [
        s for s in steps if "docker push" in s.get("run", "") or "login-action" in s.get("uses", "")
    ]
    assert len(publishing) == 2
    assert all(s.get("if") == TAG_CONDITION for s in publishing)


def test_minimal_permissions_and_no_secret_in_clear(workflow: dict[Any, Any]) -> None:
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in workflow["jobs"]["test"]
    login = next(
        s for s in workflow["jobs"]["image"]["steps"] if "login-action" in s.get("uses", "")
    )
    assert login["with"]["password"] == "${{ secrets.GITHUB_TOKEN }}"
