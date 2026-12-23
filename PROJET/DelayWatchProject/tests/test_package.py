"""Tests du paquet : import, version, point d'entrée ``delaywatch-predict``.

Les sous-processus sont lancés depuis un dossier temporaire vide (aucun fichier ``.env`` du
développeur n'est lu) avec un environnement nettoyé : variables ``DELAYWATCH_*`` retirées,
``DELAYWATCH_PROJECT_ROOT`` et ``PYTHONPATH`` pointant vers le projet (``params.yaml`` et le
paquet sont trouvés). Aucun accès réseau : l'API « injoignable » a une adresse ``ftp://``,
refusée par ``httpx`` avant toute connexion.
"""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path

import delaywatch
from delaywatch.api.schemas import PREDICT_EXAMPLE
from delaywatch.config import PROJECT_ROOT

SCRIPT_NAME = "delaywatch-predict"
SUBPROCESS_TIMEOUT = 120


def test_package_importable_and_versioned() -> None:
    assert isinstance(delaywatch.__version__, str)
    assert delaywatch.__version__.count(".") >= 2


def test_entry_point_declared_in_pyproject() -> None:
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as fh:
        pyproject = tomllib.load(fh)
    scripts = pyproject["project"]["scripts"]
    assert scripts["delaywatch-predict"] == "delaywatch.cli:main"


def test_cli_help_exits_zero(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "delaywatch.cli", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",  # la CLI écrit toujours en UTF-8
        check=False,
        cwd=tmp_path,
        env=clean_env(),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0
    assert "delaywatch-predict" in result.stdout


def test_drift_does_not_load_api_client(tmp_path: Path) -> None:
    """L'entraînement importe ``delaywatch.drift`` : ni la commande ``delaywatch-predict`` ni
    ``httpx`` ne sont chargés avec lui (outils communs dans ``delaywatch.console``)."""
    code = (
        "import sys, delaywatch.drift; "
        "print([m for m in ('httpx', 'delaywatch.cli', 'delaywatch.client') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=tmp_path,
        env=clean_env(),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def clean_env(**extra: str) -> dict[str, str]:
    """Environnement des sous-processus, indépendant des réglages locaux (``DELAYWATCH_*``,
    encodage des E/S, proxy) ; à combiner avec un répertoire courant sans ``.env``."""
    removed = ("PYTHONIOENCODING", "PYTHONUTF8")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("DELAYWATCH_") and key.upper() not in removed
    }
    env["DELAYWATCH_PROJECT_ROOT"] = str(PROJECT_ROOT)  # params.yaml du projet
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(PROJECT_ROOT), os.environ.get("PYTHONPATH", "")) if p
    )
    env["NO_PROXY"] = "*"  # un proxy (ALL_PROXY) ne doit jamais être contacté
    env.update(extra)
    return env


def console_script() -> Path | None:
    """Script ``delaywatch-predict`` installé à côté de l'interpréteur, s'il existe."""
    name = f"{SCRIPT_NAME}.exe" if os.name == "nt" else SCRIPT_NAME
    executable_dir = Path(sys.executable).parent
    candidates = [
        Path(sysconfig.get_path("scripts")),
        executable_dir,
        executable_dir / ("Scripts" if os.name == "nt" else "bin"),
    ]
    for directory in candidates:
        if (directory / name).is_file():
            return directory / name
    return None


def order_flags() -> list[str]:
    """Commande valide (exemple de l'API) sous forme d'options."""
    argv: list[str] = []
    for field, value in PREDICT_EXAMPLE.items():
        argv += ["--" + field.replace("_", "-"), str(value)]
    return argv


# ---------------------------------------------------------------------------
# Script installé (UTF-8 forcé), API injoignable
# ---------------------------------------------------------------------------


def test_console_script_help_in_utf8_with_ascii_io_encoding(tmp_path: Path) -> None:
    """Script installé : ``--help`` en français, en UTF-8 même si les E/S sont en ASCII."""
    script = console_script()
    assert script is not None, (
        f"{SCRIPT_NAME} introuvable à côté de {sys.executable} : lancer « pip install -e . »"
    )
    result = subprocess.run(
        [str(script), "--help"],
        capture_output=True,
        check=False,
        cwd=tmp_path,
        env=clean_env(PYTHONIOENCODING="ascii"),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    stdout = result.stdout.decode("utf-8")  # lève UnicodeDecodeError si ce n'est pas de l'UTF-8
    assert "Utilisation : delaywatch-predict" in stdout
    assert "Prédit le risque de retard" in stdout
    assert "Délai de livraison promis" in stdout
    assert "--api-url" in stdout and "--market" in stdout


def test_unreachable_api_exit_1_with_french_message(tmp_path: Path) -> None:
    argv = [
        sys.executable, "-m", "delaywatch.cli", *order_flags(),
        "--api-url", "ftp://api.invalid",  # schéma refusé par httpx : aucune connexion
        "--api-key", "cle-de-test-sous-processus",
    ]
    result = subprocess.run(
        argv,
        capture_output=True,
        check=False,
        cwd=tmp_path,
        env=clean_env(PYTHONIOENCODING="ascii"),
        timeout=SUBPROCESS_TIMEOUT,
    )
    stderr = result.stderr.decode("utf-8")
    assert result.returncode == 1, stderr
    assert result.stdout == b""
    assert "Traceback" not in stderr
    assert "échec de l'appel à l'API : API injoignable" in stderr
    assert "cle-de-test-sous-processus" not in stderr
