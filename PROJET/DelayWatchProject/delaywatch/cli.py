"""Commande en ligne ``delaywatch-predict``.

Phase 0 : analyse des arguments seulement. L'appel à l'API via ``DelayWatchClient`` est
ajouté en phase 4 (cf. ``avancement.md``, étape 2).
"""

from __future__ import annotations

import argparse
import os
import sys

from delaywatch import __version__


def build_parser() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments de ``delaywatch-predict``."""
    parser = argparse.ArgumentParser(
        prog="delaywatch-predict",
        description="Prédit le risque de retard d'une commande via l'API DelayWatch.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json", dest="json_file", help="Fichier JSON décrivant la commande.")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("DELAYWATCH_API_URL", "http://localhost:8000"),
        help="Adresse de l'API (défaut : variable DELAYWATCH_API_URL).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DELAYWATCH_API_KEY"),
        help="Clé d'API (défaut : variable DELAYWATCH_API_KEY).",
    )
    parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Format de sortie."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de la commande ; retourne le code de sortie."""
    build_parser().parse_args(argv)
    print("Appel de l'API non encore implémenté (phase 4).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
