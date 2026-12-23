"""Commande en ligne ``delaywatch-predict`` : risque de retard d'une commande via l'API.

La commande est décrite par un fichier JSON (``--json``, objet avec les champs de
``PredictRequest``) et/ou par une option par champ (``--market``, ``--order-date``…) ; les
options remplacent les valeurs du fichier. La commande fusionnée est validée localement avec
``PredictRequest`` (aucun champ hors du schéma n'est envoyé), puis transmise telle quelle à
``POST /v1/predict`` par :class:`~delaywatch.client.DelayWatchClient`.

Adresse et clé de l'API : options ``--api-url`` / ``--api-key``, sinon variables
``DELAYWATCH_API_URL`` / ``DELAYWATCH_API_KEY`` ou fichier ``.env`` (via
:meth:`DelayWatchClient.from_settings`). La clé n'est jamais affichée.

Codes de sortie : 0 succès, 1 erreur de l'API (ou API injoignable), 2 entrée ou configuration
invalide.

Exemples ::

    delaywatch-predict --json commande.json
    delaywatch-predict --json commande.json --shipping-mode "First Class" --format json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn, get_args

import httpx
import yaml
from pydantic import ValidationError

from delaywatch import __version__
from delaywatch.api.schemas import (
    CustomerSegment,
    Market,
    PaymentType,
    PredictRequest,
    ShippingMode,
)
from delaywatch.client import DEFAULT_TIMEOUT, APIError, DelayWatchClient
from delaywatch.console import (
    EXIT_INVALID_INPUT,
    EXIT_OK,
    UNAVAILABLE,
    FrenchArgumentParser,
    FrenchHelpFormatter,
    choice_parser,
    exit_status,
    force_utf8_output,
    fr_number,
    fr_percent,
    parse_integer,
    parse_number,
    parse_positive_number,
)
from delaywatch.labels import LEAK_WARNING_FALLBACK, field_label

PROG = "delaywatch-predict"

#: Codes de sortie de la commande (EXIT_OK = 0 et EXIT_INVALID_INPUT = 2 viennent de
#: :mod:`delaywatch.console`).
EXIT_API_ERROR = 1
EXIT_INTERRUPTED = 130

#: Formats de sortie : ``text`` (lisible, en français) ou ``json`` (réponse de l'API).
OUTPUT_FORMATS: tuple[str, ...] = ("text", "json")

#: Libellé des variantes du modèle.
VARIANT_LABELS: dict[str, str] = {"A": "validation de la commande", "B": "expédition"}

DESCRIPTION = "Prédit le risque de retard d'une commande via l'API DelayWatch."

EPILOG = """\
La commande est décrite par un fichier JSON (--json) et/ou par une option par champ ;
les options remplacent les valeurs du fichier. Elle est validée localement avant l'envoi.

Exemples :
  delaywatch-predict --json commande.json
  delaywatch-predict --json commande.json --shipping-mode "First Class" --format json

Codes de sortie : 0 succès, 1 erreur de l'API, 2 entrée ou configuration invalide."""

USAGE = (
    "%(prog)s [--json FICHIER] [--<champ> VALEUR ...] [--api-url URL]\n"
    "              [--api-key CLÉ] [--timeout SECONDES] [--format {text,json}]"
)


class InputError(Exception):
    """Entrée invalide (fichier JSON, champs de la commande, configuration) : code 2."""


# ---------------------------------------------------------------------------
# Analyse des arguments (aide et erreurs en français : voir delaywatch.console)
# ---------------------------------------------------------------------------


def _join(values: Iterable[str]) -> str:
    return ", ".join(values)


@dataclass(frozen=True)
class OrderOption:
    """Option de la ligne de commande associée à un champ de ``PredictRequest``."""

    field: str
    help: str
    metavar: str
    parse: Callable[[str], Any] = str
    choices: tuple[str, ...] | None = None

    @property
    def flag(self) -> str:
        """Nom de l'option : ``--`` + nom du champ avec des tirets."""
        return "--" + self.field.replace("_", "-")


def _enum_option(field: str, help_text: str, metavar: str, literal: Any) -> OrderOption:
    """Option énumérée : valeurs tirées du type ``Literal`` du schéma de l'API."""
    values = tuple(str(v) for v in get_args(literal))
    return OrderOption(field, help_text, metavar, choice_parser(values), values)


#: Une option par champ de ``PredictRequest`` (ordre d'affichage dans l'aide).
ORDER_OPTIONS: tuple[OrderOption, ...] = (
    OrderOption("order_ref", "Référence interne de la commande (facultatif).", "REF"),
    OrderOption(
        "order_date",
        "Date et heure de validation de la commande, au format ISO 8601 "
        "(ex. 2018-01-14T10:30:00).",
        "DATE",
    ),
    OrderOption(
        "shipping_date",
        "Date et heure d'expédition (ISO 8601) : si elle est fournie, la variante B "
        "(expédition) est utilisée.",
        "DATE",
    ),
    OrderOption("scheduled_days", "Délai de livraison promis, en jours.", "JOURS", parse_integer),
    _enum_option("shipping_mode", "Mode d'expédition", "MODE", ShippingMode),
    _enum_option("market", "Marché", "MARCHÉ", Market),
    OrderOption("order_region", "Région de la commande.", "RÉGION"),
    OrderOption("order_country", "Pays de la commande.", "PAYS"),
    OrderOption("category_name", "Catégorie de produit.", "CATÉGORIE"),
    OrderOption("department_name", "Rayon (département) du produit.", "RAYON"),
    OrderOption("quantity_total", "Nombre total d'articles.", "N", parse_integer),
    OrderOption(
        "sales", "Montant des ventes avant remise (point ou virgule décimale).", "MONTANT",
        parse_number,
    ),
    OrderOption(
        "order_total", "Montant total de la commande (point ou virgule décimale).", "MONTANT",
        parse_number,
    ),
    OrderOption("n_items", "Nombre de lignes de la commande.", "N", parse_integer),
    _enum_option("payment_type", "Type de paiement", "TYPE", PaymentType),
    _enum_option("customer_segment", "Segment client", "SEGMENT", CustomerSegment),
)


def build_parser() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments de ``delaywatch-predict``."""
    parser = FrenchArgumentParser(
        prog=PROG,
        usage=USAGE,
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=FrenchHelpFormatter,
        add_help=False,
        # Pas d'abréviation : « --api=VALEUR » serait ambigu et son message citerait la valeur.
        allow_abbrev=False,
    )
    order = parser.add_argument_group(
        "Commande",
        "Fichier JSON et/ou une option par champ ; les options remplacent les valeurs du "
        "fichier.",
    )
    order.add_argument(
        "--json",
        dest="json_file",
        metavar="FICHIER",
        help="Fichier JSON (UTF-8) décrivant la commande : objet avec les champs de "
        "PredictRequest.",
    )
    for option in ORDER_OPTIONS:
        help_text = option.help
        if option.choices is not None:
            help_text = f"{option.help} : {_join(option.choices)}."
        order.add_argument(
            option.flag,
            dest=option.field,
            type=option.parse,
            choices=option.choices,
            metavar=option.metavar,
            help=help_text,
        )

    api = parser.add_argument_group("API")
    api.add_argument(
        "--api-url",
        default=None,
        metavar="URL",
        help="Adresse de l'API (défaut : variable DELAYWATCH_API_URL ou fichier .env).",
    )
    api.add_argument(
        "--api-key",
        default=None,
        metavar="CLÉ",
        help="Clé d'API (défaut : variable DELAYWATCH_API_KEY ou fichier .env, à préférer : "
        "une option reste visible dans l'historique). La clé n'est jamais affichée.",
    )
    api.add_argument(
        "--timeout",
        type=parse_positive_number,
        default=DEFAULT_TIMEOUT,
        metavar="SECONDES",
        help=f"Délai d'attente de la requête, en secondes (défaut : {DEFAULT_TIMEOUT:g}).",
    )

    output = parser.add_argument_group("Sortie")
    output.add_argument(
        "--format",
        type=choice_parser(OUTPUT_FORMATS),
        choices=OUTPUT_FORMATS,
        default="text",
        metavar="{text,json}",
        help="Format de sortie : text (résumé lisible) ou json (réponse de l'API) ; "
        "défaut : text.",
    )

    misc = parser.add_argument_group("Divers")
    misc.add_argument("-h", "--help", action="help", help="Affiche cette aide et quitte.")
    misc.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Affiche la version et quitte.",
    )
    return parser


# ---------------------------------------------------------------------------
# Commande : fichier JSON, options, validation locale
# ---------------------------------------------------------------------------

_JSON_TYPE_LABELS: dict[type, str] = {
    list: "une liste",
    str: "une chaîne de caractères",
    bool: "un booléen",
    int: "un nombre",
    float: "un nombre",
    type(None): "la valeur null",
}


def _reject_constant(name: str) -> NoReturn:
    """Refuse ``NaN`` / ``Infinity`` dans le fichier JSON (non sérialisables vers l'API)."""
    raise ValueError(f"valeur {name} non autorisée (nombre fini attendu)")


def load_order_file(path: Path) -> dict[str, Any]:
    """Lit un fichier JSON (UTF-8, BOM accepté) contenant un objet ; lève :class:`InputError`."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise InputError(f"fichier JSON introuvable : {path}") from None
    except (IsADirectoryError, PermissionError):
        raise InputError(f"fichier JSON illisible (dossier ou accès refusé) : {path}") from None
    except UnicodeDecodeError:
        raise InputError(f"le fichier JSON {path} n'est pas encodé en UTF-8.") from None
    except OSError:
        raise InputError(f"lecture impossible du fichier JSON : {path}") from None
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise InputError(
            f"JSON invalide dans {path} (ligne {exc.lineno}, colonne {exc.colno})."
        ) from None
    except ValueError as exc:
        raise InputError(f"JSON invalide dans {path} : {exc}.") from None
    if not isinstance(data, dict):
        label = _JSON_TYPE_LABELS.get(type(data), "une valeur")
        raise InputError(
            f"le fichier JSON {path} doit contenir un objet décrivant la commande, pas {label}."
        )
    return data


_DATE_MESSAGE = "date invalide : format ISO 8601 attendu (ex. 2018-01-14T10:30:00)"

#: Messages de validation en français, par type d'erreur Pydantic (``{…}`` : contexte).
_VALIDATION_MESSAGES: dict[str, str] = {
    "missing": "champ obligatoire manquant",
    "extra_forbidden": "champ non autorisé (absent du schéma PredictRequest)",
    "greater_than": "doit être strictement supérieur à {gt}",
    "greater_than_equal": "doit être supérieur ou égal à {ge}",
    "less_than": "doit être strictement inférieur à {lt}",
    "less_than_equal": "doit être inférieur ou égal à {le}",
    "int_type": "nombre entier attendu",
    "int_parsing": "nombre entier attendu",
    "int_from_float": "nombre entier attendu (sans partie décimale)",
    "float_type": "nombre attendu",
    "float_parsing": "nombre attendu",
    "finite_number": "nombre fini attendu",
    "string_type": "chaîne de caractères attendue",
    "string_too_short": "doit contenir au moins {min_length} caractère(s)",
    "string_too_long": "doit contenir au plus {max_length} caractères",
    "datetime_type": _DATE_MESSAGE,
    "datetime_parsing": _DATE_MESSAGE,
    "datetime_from_date_parsing": _DATE_MESSAGE,
    "model_type": "objet attendu",
    "dict_type": "objet attendu",
}


def _plain_number(value: Any) -> str:
    """Nombre du contexte d'une erreur (``0.0`` → ``0``, virgule décimale)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).replace(".", ",")


def _short(value: Any, limit: int = 60) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _validation_message(error: Mapping[str, Any]) -> str:
    """Message français d'une erreur Pydantic (message d'origine si le type est inconnu)."""
    kind = str(error.get("type", ""))
    ctx = error.get("ctx") or {}
    if kind == "literal_error":
        field = str(error["loc"][-1]) if error.get("loc") else ""
        option = next((o for o in ORDER_OPTIONS if o.field == field), None)
        expected = (
            _join(option.choices)
            if option is not None and option.choices
            else str(ctx.get("expected", "")).replace(" or ", ", ")
        )
        return f"valeur « {_short(error.get('input'))} » inconnue ; valeurs possibles : {expected}"
    if kind == "value_error" and "error" in ctx:
        return str(ctx["error"])
    template = _VALIDATION_MESSAGES.get(kind)
    if template is None:
        return str(error.get("msg", "valeur invalide"))
    try:
        return template.format(**{k: _plain_number(v) for k, v in ctx.items()})
    except (KeyError, IndexError):
        return str(error.get("msg", "valeur invalide"))


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Erreurs de validation → lignes lisibles en français (« champ : problème »)."""
    lines = []
    for error in exc.errors(include_url=False):
        field = ".".join(str(part) for part in error.get("loc", ())) or "commande"
        lines.append(f"{field} : {_validation_message(error)}")
    return lines


def build_order(args: argparse.Namespace) -> dict[str, Any]:
    """Fusionne le fichier JSON et les options (les options l'emportent), puis valide la
    commande avec ``PredictRequest`` ; retourne le dictionnaire fusionné (non re-sérialisé)."""
    order: dict[str, Any] = load_order_file(Path(args.json_file)) if args.json_file else {}
    for option in ORDER_OPTIONS:
        value = getattr(args, option.field)
        if value is not None:
            order[option.field] = value
    if not order:
        raise InputError(
            "aucune commande fournie : utiliser --json FICHIER et/ou les options des champs "
            "(voir --help)."
        )
    try:
        request = PredictRequest.model_validate(order)
    except ValidationError as exc:
        lines = format_validation_errors(exc)
    else:
        # « inf » ou 1e999 passent le schéma mais ne sont pas sérialisables vers l'API.
        lines = [
            f"{name} : nombre fini attendu"
            for name, value in request
            if isinstance(value, float) and not math.isfinite(value)
        ]
    if lines:
        details = "\n".join(f"  - {line}" for line in lines)
        raise InputError(f"commande invalide :\n{details}")
    return order


# ---------------------------------------------------------------------------
# Client de l'API
# ---------------------------------------------------------------------------


def make_client(args: argparse.Namespace) -> DelayWatchClient:
    """Client configuré par les options, sinon par l'environnement ou le fichier ``.env``.

    Toute erreur de configuration devient une :class:`InputError` (code 2) : le message cite
    au plus le nom d'un réglage ou le type de l'erreur, jamais une valeur (clé d'API).
    """
    try:
        client = DelayWatchClient.from_settings(
            base_url=args.api_url, api_key=args.api_key, timeout=args.timeout
        )
    except ValidationError as exc:
        # Seuls les noms des réglages sont affichés : jamais leurs valeurs (clé d'API).
        fields = sorted({".".join(str(p) for p in e.get("loc", ())) for e in exc.errors()})
        raise InputError(
            "configuration invalide (variables DELAYWATCH_*, fichier .env ou params.yaml), "
            f"réglage(s) : {_join(f for f in fields if f) or 'inconnu'}."
        ) from None
    except UnicodeDecodeError:
        raise InputError(
            "fichier .env ou params.yaml illisible : encodage UTF-8 attendu (sous PowerShell "
            "5.1, « > » et Out-File écrivent en UTF-16) ; réenregistrer le fichier en UTF-8."
        ) from None
    except yaml.YAMLError:
        raise InputError(
            "params.yaml illisible : YAML invalide (fichier du projet ou variable "
            "DELAYWATCH_PARAMS)."
        ) from None
    except httpx.InvalidURL:
        raise InputError(
            "adresse de l'API invalide (option --api-url, variable DELAYWATCH_API_URL ou "
            "fichier .env)."
        ) from None
    except OSError:
        raise InputError(
            "paramètres du projet illisibles (params.yaml, variable DELAYWATCH_PARAMS)."
        ) from None
    except Exception as exc:  # dernier recours : ni trace, ni valeur de réglage
        raise InputError(
            f"configuration illisible ({type(exc).__name__}) : vérifier les variables "
            "DELAYWATCH_*, le fichier .env et params.yaml."
        ) from None
    if client.api_key is not None and not client.api_key.isascii():
        # httpx n'envoie que des en-têtes ASCII ; la clé elle-même n'est jamais citée.
        client.close()
        raise InputError(
            "clé d'API invalide : caractères ASCII uniquement (option --api-key, variable "
            "DELAYWATCH_API_KEY ou fichier .env)."
        )
    return client


# ---------------------------------------------------------------------------
# Affichage du résultat
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    """Valeur textuelle de la réponse ; « non disponible » si elle manque."""
    return UNAVAILABLE if value is None or value == "" else str(value)


def _feature_name(name: Any) -> str:
    """Libellé français d'une variable, suivi de son nom technique entre crochets (celui des
    options ``--<champ>``) ; nom brut seul si la variable n'a pas de libellé."""
    label = field_label(name, missing="variable inconnue")
    return f"{label} [{name}]" if name and label != str(name) else label


def _factor_value(value: Any) -> str:
    """Valeur d'une variable explicative, lisible."""
    if value is None:
        return "(absente)"
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return str(value)


def _contribution(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return UNAVAILABLE
    return f"{value:+.3f}".replace(".", ",")


def _timestamp(value: Any) -> str:
    """Horodatage ISO 8601 de l'API → « JJ/MM/AAAA HH:MM:SS UTC » (inchangé si illisible)."""
    if not isinstance(value, str):
        return UNAVAILABLE
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    if moment.tzinfo is None:
        return moment.strftime("%d/%m/%Y %H:%M:%S")
    return moment.astimezone(UTC).strftime("%d/%m/%Y %H:%M:%S UTC")


def format_result(result: Mapping[str, Any], order_ref: str | None = None) -> str:
    """Résumé en français d'une réponse de ``POST /v1/predict`` (champs manquants ou mal
    formés affichés « non disponible », facteurs illisibles ignorés)."""
    if not isinstance(result, Mapping):
        return "Réponse inattendue de l'API (objet JSON attendu)."
    variant = str(result.get("variant") or "?")
    raw_alert = result.get("alert")
    alert = (
        "ALERTE" if raw_alert is True else "pas d'alerte" if raw_alert is False
        else "alerte inconnue"
    )
    delay = result.get("estimated_delay_days")
    delay_text = fr_number(delay, 2, "jour(s)")
    if delay_text != UNAVAILABLE and delay < 0:
        delay_text += " (livraison en avance sur le délai promis)"

    rows: list[tuple[str, str]] = []
    if order_ref:
        rows.append(("Commande", str(order_ref)))
    rows += [
        ("Variante", f"{variant} ({VARIANT_LABELS.get(variant, 'inconnue')})"),
        (
            "Risque de retard",
            f"{fr_percent(result.get('late_probability'))} "
            f"(seuil : {fr_percent(result.get('threshold'))}) — {alert}",
        ),
        ("Retard estimé", delay_text),
        ("Score de priorité", fr_number(result.get("priority_score"), 2)),
    ]
    width = max(len(label) for label in [*(r[0] for r in rows), "Identifiant de la prédiction"])

    def line(label: str, value: str) -> str:
        return f"{label.ljust(width)} : {value}"

    lines = [line(label, value) for label, value in rows]
    raw_factors = result.get("top_factors")
    factors = (
        [f for f in raw_factors if isinstance(f, Mapping)] if isinstance(raw_factors, list) else []
    )
    lines.append("Principaux facteurs :")
    if not factors:
        lines.append("  (aucun facteur disponible)")
    for rank, factor in enumerate(factors, start=1):
        lines.append(
            f"  {rank}. {_feature_name(factor.get('feature'))} = "
            f"{_factor_value(factor.get('value'))} "
            f"(contribution : {_contribution(factor.get('contribution'))})"
        )
    lines += [
        line("Version du modèle", _text(result.get("model_version"))),
        line("Calculée le", _timestamp(result.get("computed_at"))),
        line("Durée du calcul", fr_number(result.get("computation_ms"), 1, "ms")),
        line("Identifiant de la prédiction", _text(result.get("prediction_id"))),
    ]

    warning = result.get("warning")
    if warning:
        prefix = "AVERTISSEMENT (variante B)" if variant == "B" else "AVERTISSEMENT"
        lines += ["", f"{prefix} : {warning}"]
    elif variant == "B":  # l'API n'a pas fourni l'avertissement de fuite (ADR 001)
        lines += ["", f"AVERTISSEMENT : {LEAK_WARNING_FALLBACK}"]
    return "\n".join(lines)


def render(result: Mapping[str, Any], output_format: str, order_ref: str | None = None) -> str:
    """Sortie de la commande : résumé lisible ou JSON de l'API (UTF-8, indenté)."""
    if output_format == "json":
        return json.dumps(result, ensure_ascii=False, indent=2)
    return format_result(result, order_ref)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


_API_FAILURE = "échec de l'appel à l'API"


def _print_error(message: str, kind: str = "erreur") -> None:
    """Message d'erreur en français sur ``stderr`` (jamais de trace technique)."""
    print(f"{PROG} : {kind} : {message}", file=sys.stderr)


def main(argv: list[str] | None = None, client: DelayWatchClient | None = None) -> int:
    """Point d'entrée de la commande ; retourne le code de sortie.

    ``client`` : client déjà construit (tests : client lié à l'API en mémoire) ; il n'est
    pas fermé. Sinon un client est créé à partir des options et de l'environnement, puis
    fermé.
    """
    force_utf8_output()  # avant tout affichage, y compris --help
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:  # --help, --version ou arguments invalides
        return exit_status(exc)

    try:
        order = build_order(args)
        api = client if client is not None else make_client(args)
    except InputError as exc:
        _print_error(str(exc))
        return EXIT_INVALID_INPUT

    try:
        result = api.predict(order)
    except APIError as exc:
        _print_error(str(exc), kind=_API_FAILURE)
        return EXIT_API_ERROR
    except KeyboardInterrupt:
        _print_error("interrompu par l'utilisateur.")
        return EXIT_INTERRUPTED
    finally:
        if client is None:
            api.close()

    if not isinstance(result, Mapping):  # autre service à cette adresse, version différente…
        _print_error("réponse inattendue de l'API (objet JSON attendu).", kind=_API_FAILURE)
        return EXIT_API_ERROR
    print(render(result, args.format, order.get("order_ref")))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
