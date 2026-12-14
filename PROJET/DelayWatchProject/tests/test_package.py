"""Tests du paquet : import, version, point d'entrée ``delaywatch-predict``."""

from __future__ import annotations

import subprocess
import sys
import tomllib

import delaywatch
from delaywatch.config import PROJECT_ROOT


def test_package_importable_and_versioned() -> None:
    assert isinstance(delaywatch.__version__, str)
    assert delaywatch.__version__.count(".") >= 2


def test_entry_point_declared_in_pyproject() -> None:
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as fh:
        pyproject = tomllib.load(fh)
    scripts = pyproject["project"]["scripts"]
    assert scripts["delaywatch-predict"] == "delaywatch.cli:main"


def test_cli_help_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "delaywatch.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "delaywatch-predict" in result.stdout
