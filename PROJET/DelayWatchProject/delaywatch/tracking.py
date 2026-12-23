"""Suivi des expériences (MLflow) et fiche du modèle (``models/model_info.json``).

Magasin MLflow local dans ``mlruns/`` (``params.yaml`` → ``mlflow.store_dir``) : base
SQLite ``mlruns/mlflow.db`` et artefacts dans ``mlruns/artifacts``. MLflow 3 refuse désormais
le magasin « fichiers » brut ; la variable ``MLFLOW_TRACKING_URI`` reste prioritaire si
elle est définie.

Chaque essai enregistre ses paramètres, ses métriques, l'empreinte ``data_md5`` (MD5 du
fichier d'entraînement traité), le commit Git s'il existe et ses artefacts.

Usage : ``python -m delaywatch.tracking --write-model-info`` (assemble ``model_info.json``
à partir de ``classifier_info.json`` et ``regressor_info.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from delaywatch import __version__
from delaywatch.config import PROJECT_ROOT, get_params

logger = logging.getLogger(__name__)

CLASSIFIER_INFO_FILE = "classifier_info.json"
REGRESSOR_INFO_FILE = "regressor_info.json"
MODEL_INFO_FILE = "model_info.json"


def models_dir() -> Path:
    """Dossier des modèles (``params.yaml`` → ``paths.models_dir``)."""
    params = get_params()
    return params.resolve(params.paths.models_dir)


def reports_dir() -> Path:
    """Dossier des rapports (``params.yaml`` → ``paths.reports_dir``)."""
    params = get_params()
    return params.resolve(params.paths.reports_dir)


def file_md5(path: Path) -> str:
    """Empreinte MD5 d'un fichier (lecture par blocs)."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def git_commit() -> str | None:
    """Hash du commit courant, ou ``None`` hors dépôt Git."""
    return _git("rev-parse", "HEAD")


def model_version(data_md5: str) -> str:
    """Version du modèle : dernier tag ``v*`` si disponible, sinon ``<version>+<md5 court>``.

    Seuls les tags ``v*`` comptent : le dépôt est partagé avec les TP (tags ``tp2``, ``tp6``…).
    """
    described = _git("describe", "--tags", "--match", "v*", "--dirty")
    return described or f"{__version__}+{data_md5[:8]}"


def write_json(path: Path, payload: Any) -> Path:
    """Écrit un JSON lisible (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), "utf-8")
    return path


def read_json(path: Path, default: Any = None) -> Any:
    """Lit un JSON, ou retourne ``default`` s'il n'existe pas."""
    if not path.exists():
        return default
    return json.loads(path.read_text("utf-8"))


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------


def setup_mlflow() -> str:
    """Configure le magasin MLflow et l'expérience ; retourne l'URI de suivi."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    params = get_params()
    store = params.resolve(params.mlflow.store_dir)
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        store.mkdir(parents=True, exist_ok=True)
        uri = "sqlite:///" + (store / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    name = params.mlflow.experiment
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(store / "artifacts").as_uri())
    mlflow.set_experiment(name)
    return uri


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = value


@contextmanager
def start_run(
    name: str, params: dict[str, Any] | None = None, data_path: Path | None = None
) -> Iterator[Any]:
    """Ouvre un essai MLflow ; enregistre paramètres, ``data_md5`` et commit Git."""
    setup_mlflow()
    import mlflow

    with mlflow.start_run(run_name=name) as run:
        flat: dict[str, Any] = {}
        _flatten("", params or {}, flat)
        if flat:
            mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})
        if data_path is not None:
            md5 = file_md5(data_path)
            mlflow.log_param("data_md5", md5)
            mlflow.set_tag("data_md5", md5)
        commit = git_commit()
        if commit:
            mlflow.set_tag("git_commit", commit)
        mlflow.set_tag("delaywatch_version", __version__)
        yield run


def log_metrics(metrics: dict[str, Any], prefix: str = "") -> None:
    """Enregistre les métriques numériques (les dictionnaires sont aplatis)."""
    import mlflow

    flat: dict[str, Any] = {}
    _flatten(prefix, metrics, flat)
    numeric = {
        k.replace(" ", "_"): float(v)
        for k, v in flat.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }
    if numeric:
        mlflow.log_metrics(numeric)


def log_artifacts(paths: list[Path], artifact_path: str | None = None) -> None:
    """Enregistre des fichiers existants comme artefacts de l'essai courant."""
    import mlflow

    for path in paths:
        if Path(path).exists():
            mlflow.log_artifact(str(path), artifact_path=artifact_path)


# ---------------------------------------------------------------------------
# Fiche du modèle
# ---------------------------------------------------------------------------


def build_model_info(directory: Path | None = None) -> dict[str, Any]:
    """Assemble ``model_info.json`` depuis les fiches du classifieur et du régresseur."""
    directory = Path(directory or models_dir())
    classifier = read_json(directory / CLASSIFIER_INFO_FILE)
    if classifier is None:
        raise FileNotFoundError(f"{CLASSIFIER_INFO_FILE} absent : lancer l'entraînement.")
    regressor = read_json(directory / REGRESSOR_INFO_FILE)
    data_md5 = classifier["data_md5"]
    keep = (
        "model", "family", "params", "threshold", "threshold_strategy", "metrics_val",
        "threshold_reference", "metrics_val_reference", "features", "warning", "background",
    )
    return {
        "version": model_version(data_md5),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_md5": data_md5,
        "git_commit": git_commit(),
        "variants": {
            v: {k: entry[k] for k in keep if k in entry}
            for v, entry in classifier["variants"].items()
        },
        "regressor": (
            {k: regressor[k] for k in ("model", "family", "params", "metrics_val", "features",
                                        "file", "background") if k in regressor}
            if regressor
            else None
        ),
    }


def write_model_info(directory: Path | None = None) -> Path:
    """Écrit ``model_info.json`` dans le dossier des modèles."""
    directory = Path(directory or models_dir())
    return write_json(directory / MODEL_INFO_FILE, build_model_info(directory))


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Suivi MLflow et fiche du modèle.")
    parser.add_argument("--write-model-info", action="store_true", help="Écrit model_info.json.")
    parser.add_argument("--models-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    if args.write_model_info:
        path = write_model_info(args.models_dir)
        print(f"Écrit : {path}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
