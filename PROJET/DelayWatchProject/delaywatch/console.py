"""Outils communs aux commandes en ligne de DelayWatch (bibliothèque standard uniquement).

Analyse des arguments en français (aide, messages d'erreur d'``argparse`` dont les valeurs
saisies sont masquées), sortie forcée en UTF-8, analyseurs de valeurs d'options et mise en
forme des nombres à la française. Utilisé par ``delaywatch-predict`` (:mod:`delaywatch.cli`),
par le simulateur de trafic (:mod:`delaywatch.simulate`) et par le calcul de la dérive
(:mod:`delaywatch.drift`) : ce module n'importe ni le client de l'API ni ``httpx``, pour que
l'entraînement (qui importe :mod:`delaywatch.drift`) reste léger.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import re
import sys
from collections.abc import Callable, Iterable
from typing import Any, NoReturn

#: Codes de sortie communs : succès, et arguments ou entrée invalides (code d'``argparse``).
EXIT_OK = 0
EXIT_INVALID_INPUT = 2

#: Texte affiché à la place d'une valeur manquante ou illisible.
UNAVAILABLE = "non disponible"


# ---------------------------------------------------------------------------
# Sortie en UTF-8
# ---------------------------------------------------------------------------


def force_utf8_output() -> None:
    """Force l'UTF-8 sur ``stdout`` et ``stderr``.

    Sous Windows, une sortie redirigée (ou une console en cp1252 / cp850) ne sait pas
    encoder les accents : sans cette étape, ``--help`` ou un message d'erreur en français
    pourraient lever ``UnicodeEncodeError``.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(ValueError, OSError):  # flux fermé ou non reconfigurable
                reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Valeurs des options (messages d'erreur en français)
# ---------------------------------------------------------------------------


def parse_integer(text: str) -> int:
    """Valeur entière d'une option."""
    try:
        return int(text.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"nombre entier attendu, reçu « {text} »") from None


def parse_number(text: str) -> float:
    """Nombre fini d'une option (séparateur décimal : point ou virgule)."""
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        raise argparse.ArgumentTypeError(f"nombre attendu, reçu « {text} »") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"nombre fini attendu, reçu « {text} »")
    return value


def parse_positive_number(text: str) -> float:
    """Nombre strictement positif d'une option (délai d'attente, facteur…)."""
    value = parse_number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"nombre strictement positif attendu, reçu « {text} »")
    return value


def choice_parser(values: tuple[str, ...]) -> Callable[[str], str]:
    """Analyseur d'une option à valeurs énumérées (message d'erreur en français)."""

    def parse(text: str) -> str:
        if text in values:
            return text
        raise argparse.ArgumentTypeError(
            f"valeur « {text} » inconnue ; valeurs possibles : {', '.join(values)}"
        )

    return parse


# ---------------------------------------------------------------------------
# Analyseur d'arguments en français
# ---------------------------------------------------------------------------


class FrenchHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Mise en forme de l'aide en français (« Utilisation : », « Titre : »)."""

    def start_section(self, heading: str | None) -> None:
        super().start_section(f"{heading} " if heading else heading)

    def add_usage(
        self,
        usage: str | None,
        actions: Iterable[argparse.Action],
        groups: Iterable[Any],
        prefix: str | None = None,
    ) -> None:
        super().add_usage(usage, actions, groups, "Utilisation : " if prefix is None else prefix)


#: Nom d'option affichable dans un message d'erreur (``--nom`` ou ``-x``).
_OPTION_NAME = re.compile(r"--[^\W\d_][\w-]*|-[^\W\d_]")
#: Option dont la valeur peut être secrète (clé d'API mal orthographiée : ``--apikey``…).
_SECRET_OPTION = re.compile(r"key|cl[eé]|secret|token|pass", re.IGNORECASE)


def _redact_arguments(text: str) -> str:
    """Arguments non reconnus → noms d'options seulement, valeurs remplacées par « … ».

    Une valeur peut être la clé d'API passée à une option mal écrite (``--api_key CLÉ``,
    ``--apikey=CLÉ``) : elle n'est jamais affichée, même collée par « = » ou commençant par
    « - » (la valeur qui suit une option du type « clé » est toujours masquée).
    """
    shown: list[str] = []
    after_secret = False
    for token in text.split():
        name, equals, _ = token.partition("=")
        if _OPTION_NAME.fullmatch(name) and not after_secret:
            shown.append(f"{name}=…" if equals else name)
            after_secret = not equals and _SECRET_OPTION.search(name) is not None
        else:
            if not shown or shown[-1] != "…":
                shown.append("…")
            after_secret = False
    result = " ".join(shown)
    return f"{result} (valeurs non affichées)" if "…" in result else result


#: Traduction des messages d'erreur d'``argparse`` (motif anglais → texte français ou
#: fonction). Les messages qui citeraient une valeur saisie (peut-être la clé) la masquent.
_ARGPARSE_MESSAGES: tuple[tuple[str, str | Callable[[re.Match[str]], str]], ...] = (
    (r"expected one argument", "une valeur est attendue"),
    (r"invalid choice: (.*) \(choose from (.*)\)", r"valeur \1 inconnue ; valeurs possibles : \2"),
    (r"invalid \S+ value: (.*)", r"valeur \1 invalide"),
    (
        r"unrecognized arguments: (.*)",
        lambda found: f"arguments non reconnus : {_redact_arguments(found[1])}",
    ),
    (
        r"ambiguous option: (\S+) could match (.*)",
        lambda found: f"option ambiguë : {found[1].partition('=')[0]} peut désigner {found[2]}",
    ),
    (r"ignored explicit argument (.*)", "valeur inattendue : cette option n'en accepte pas"),
    (r"the following arguments are required: (.*)", r"arguments obligatoires manquants : \1"),
)


def translate_argparse_message(message: str) -> str:
    """Message d'erreur d'``argparse`` → français (inchangé s'il n'est pas reconnu)."""
    prefix = ""
    match = re.fullmatch(r"argument (\S+): (.*)", message, flags=re.DOTALL)
    if match:
        prefix, message = f"option {match[1]} : ", match[2]
    for pattern, replacement in _ARGPARSE_MESSAGES:
        found = re.fullmatch(pattern, message, flags=re.DOTALL)
        if found:
            text = found.expand(replacement) if isinstance(replacement, str) else replacement(found)
            return prefix + text
    return prefix + message


class FrenchArgumentParser(argparse.ArgumentParser):
    """Analyseur dont les erreurs sont affichées en français (code de sortie 2)."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(
            EXIT_INVALID_INPUT,
            f"{self.prog} : erreur : {translate_argparse_message(message)}\n",
        )


def exit_status(exc: SystemExit) -> int:
    """Code d'un ``SystemExit`` levé par ``argparse`` (aide, version, erreur)."""
    if exc.code is None:
        return EXIT_OK
    return exc.code if isinstance(exc.code, int) else EXIT_INVALID_INPUT


# ---------------------------------------------------------------------------
# Nombres à la française
# ---------------------------------------------------------------------------


def fr_number(value: Any, digits: int, unit: str = "") -> str:
    """Nombre avec ``digits`` décimales, virgule décimale et unité éventuelle ;
    « non disponible » (sans unité) si la valeur manque ou n'est pas un nombre fini."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return UNAVAILABLE
    text = f"{value:.{digits}f}".replace(".", ",")
    return f"{text} {unit}" if unit else text


def fr_percent(value: Any) -> str:
    """Proportion (0 à 1) → pourcentage à une décimale (« 78,4 % »)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return UNAVAILABLE
    return fr_number(value * 100, 1, "%")
