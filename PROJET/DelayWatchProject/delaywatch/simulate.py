"""Simulation de trafic vers l'API DelayWatch (phase 5 : surveillance de la dérive).

Envoie N commandes à ``POST /v1/predict`` par :class:`~delaywatch.client.DelayWatchClient` ;
l'API journalise chaque prédiction dans ``predictions.jsonl``, que ``python -m
delaywatch.drift`` compare ensuite aux statistiques de l'entraînement.

- **Source** : commandes tirées au hasard (graine) dans une partie préparée (``test`` par
  défaut, ``val`` ou ``train``). Si la partie est absente ou vide, ou avec
  ``--source synthetic``, elles viennent du générateur synthétique
  (:func:`delaywatch.data.sample.make_sample`, puis ingestion et agrégation en mémoire).
- **Corps envoyé** : uniquement les champs de ``PredictRequest`` (référence ``SIM-…``, dates
  ISO 8601, nombres Python) ; jamais les cibles ni les variables connues après la livraison.
- **Variante** : A par défaut ; ``--b-share`` = part des commandes envoyées avec leur date
  d'expédition (variante B).
- **Décalage** (``--shift``) : ``order_total`` et ``sales`` multipliés par un facteur et une
  part des commandes passée en « Same Day », pour provoquer une dérive.
- **Limite de débit** : sur HTTP 429, attente (durée demandée par l'API dans l'en-tête
  ``Retry-After``, sinon 10 s) puis nouvel essai, au plus 10 fois par commande. La
  simulation s'arrête si l'API demande d'attendre trop longtemps (limite par heure, par
  exemple) ou si la limite persiste après le dernier essai.
- **Autres erreurs de l'API** : comptées, la simulation continue ; elle s'arrête si l'API
  est injoignable.
- **Fin** : résumé, puis commande de calcul de la dérive (API lancée depuis le projet ou
  Docker Compose).

Codes de sortie : 0 si au moins une commande a été acceptée, 1 si toutes ont échoué (ou API
injoignable), 2 options ou configuration invalides. La clé d'API n'est jamais affichée.

Exemples ::

    python -m delaywatch.simulate --n 100
    python -m delaywatch.simulate --n 100 --shift --seed 7
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from delaywatch.api.schemas import PredictRequest
from delaywatch.cli import EXIT_API_ERROR, InputError, make_client
from delaywatch.client import DEFAULT_TIMEOUT, APIError, DelayWatchClient, to_jsonable
from delaywatch.config import Params, Settings, get_params
from delaywatch.console import (
    EXIT_INVALID_INPUT,
    EXIT_OK,
    FrenchArgumentParser,
    FrenchHelpFormatter,
    choice_parser,
    exit_status,
    force_utf8_output,
    fr_percent,
    parse_integer,
    parse_number,
    parse_positive_number,
)
from delaywatch.data.ingest import drop_personal_columns, filter_cancelled
from delaywatch.data.preprocess import aggregate_orders, parse_dates
from delaywatch.data.sample import make_sample
from delaywatch.data.split import load_split
from delaywatch.drift import PREDICTIONS_LOG, REFERENCE_FILE
from delaywatch.drift import PROG as DRIFT_PROG
from delaywatch.labels import field_label

PROG = "python -m delaywatch.simulate"

#: Source « générateur synthétique » ; les autres sources sont les parties préparées.
SYNTHETIC = "synthetic"
SOURCES: tuple[str, ...] = ("test", "val", "train", SYNTHETIC)
#: Source par défaut : la partie de test (commandes les plus récentes, jamais vues).
DEFAULT_SOURCE = "test"
DEFAULT_N = 100

#: Décalage (``--shift``) : montants multipliés par ``SHIFT_AMOUNT_FACTOR``. Avec 3, la
#: moyenne s'écarte de plusieurs écarts-types de celle de l'entraînement.
SHIFTED_AMOUNTS: tuple[str, ...] = ("order_total", "sales")
SHIFT_AMOUNT_FACTOR = 3.0
#: Décalage : part des commandes passées en « Same Day » (environ 6 % dans les données).
SHIFT_SAME_DAY_SHARE = 0.5
SAME_DAY = "Same Day"
#: Montants décalés tels qu'affichés (libellés français, jamais les noms techniques).
SHIFTED_AMOUNTS_LABEL = " et ".join(f"« {field_label(name)} »" for name in SHIFTED_AMOUNTS)

#: Limite de débit (HTTP 429) : attente avant un nouvel essai quand l'API ne donne pas de
#: durée (en-tête ``Retry-After``), en secondes, et nombre maximal de nouveaux essais par
#: commande. L'API envoie normalement ``Retry-After`` (60 s pour la limite par défaut
#: ``60/minute``) : c'est alors cette durée qui est attendue à chaque essai.
RATE_LIMIT_WAIT_SECONDS = 10.0
RATE_LIMIT_MAX_RETRIES = 10
#: Attente la plus longue acceptée pour UN essai (secondes, pas un budget total) : la limite
#: par minute demande 60 s ; si l'API demande davantage (limite par heure : 3600 s), la
#: simulation s'arrête aussitôt.
RATE_LIMIT_MAX_WAIT_SECONDS = RATE_LIMIT_WAIT_SECONDS * RATE_LIMIT_MAX_RETRIES
HTTP_TOO_MANY_REQUESTS = 429
#: Erreur comptée quand la limite de débit arrête la simulation (message de la simulation :
#: le détail renvoyé par l'API n'est pas repris).
RATE_LIMIT_ERROR = "Erreur 429 : limite de débit de l'API atteinte"

#: Préfixe des références des commandes simulées (``SIM-00001``…).
ORDER_REF_PREFIX = "SIM"
#: Calcul de la dérive dans le conteneur de l'API (Docker Compose, service ``api``) : les
#: chemins par défaut y sont ceux du conteneur.
DOCKER_DRIFT_COMMAND = f"docker compose exec api {DRIFT_PROG}"

#: Champs de ``PredictRequest`` lus dans les commandes : la référence est fabriquée et la
#: date d'expédition n'est envoyée qu'en variante B. Tirés du schéma : aucun autre champ
#: (cible, fuite) ne peut partir vers l'API.
ORDER_FIELDS: tuple[str, ...] = tuple(
    name for name in PredictRequest.model_fields if name not in ("order_ref", "shipping_date")
)

_UNEXPECTED_RESPONSE = "Réponse inattendue de l'API (objet JSON attendu)."

DESCRIPTION = "Envoie des commandes simulées à l'API DelayWatch (surveillance de la dérive)."

EPILOG = f"""\
Exemples :
  {PROG} --n 100
  {PROG} --n 100 --shift --seed 7

Ensuite, calculer la dérive avec {DRIFT_PROG} : la commande complète est affichée
à la fin de la simulation.

Codes de sortie : 0 au moins une commande acceptée, 1 toutes refusées ou API injoignable,
2 options ou configuration invalides."""


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def _decimal(value: float) -> str:
    """Nombre court avec la virgule décimale (``0.5`` → ``0,5``)."""
    return f"{value:g}".replace(".", ",")


def _count(text: str) -> int:
    """Nombre de commandes : entier strictement positif."""
    value = parse_integer(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"nombre entier ≥ 1 attendu, reçu « {text} »")
    return value


def _seed(text: str) -> int:
    """Graine du tirage : entier positif ou nul."""
    value = parse_integer(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"nombre entier ≥ 0 attendu, reçu « {text} »")
    return value


def _share(text: str) -> float:
    """Part de commandes : nombre entre 0 et 1."""
    value = parse_number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"part entre 0 et 1 attendue, reçu « {text} »")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments de la simulation (aide et erreurs en français)."""
    parser = FrenchArgumentParser(
        prog=PROG,
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=FrenchHelpFormatter,
        add_help=False,
        allow_abbrev=False,
    )
    sim = parser.add_argument_group("Simulation")
    sim.add_argument(
        "--n", type=_count, default=DEFAULT_N, metavar="N",
        help=f"Nombre de commandes à envoyer (défaut : {DEFAULT_N}).",
    )
    sim.add_argument(
        "--source", type=choice_parser(SOURCES), choices=SOURCES, default=DEFAULT_SOURCE,
        metavar="{" + ",".join(SOURCES) + "}",
        help="Origine des commandes : partie préparée (test, val, train) ou générateur "
        f"synthétique ; repli sur le générateur si la partie est absente (défaut : "
        f"{DEFAULT_SOURCE}).",
    )
    sim.add_argument(
        "--seed", type=_seed, default=None, metavar="GRAINE",
        help="Graine du tirage (défaut : seed de params.yaml).",
    )
    sim.add_argument(
        "--b-share", type=_share, default=0.0, metavar="PART",
        help="Part des commandes envoyées avec leur date d'expédition (variante B), entre 0 "
        "et 1 (défaut : 0, tout en variante A).",
    )

    shift = parser.add_argument_group("Décalage (dérive provoquée)")
    shift.add_argument(
        "--shift", action="store_true",
        help="Envoie des commandes décalées : montants multipliés et davantage de Same Day.",
    )
    shift.add_argument(
        "--shift-factor", type=parse_positive_number, default=None, metavar="FACTEUR",
        help=f"Avec --shift : facteur multipliant {SHIFTED_AMOUNTS_LABEL} (défaut : "
        f"{_decimal(SHIFT_AMOUNT_FACTOR)}).",
    )
    shift.add_argument(
        "--same-day-share", type=_share, default=None, metavar="PART",
        help="Avec --shift : part des commandes passées en Same Day, entre 0 et 1 (défaut : "
        f"{_decimal(SHIFT_SAME_DAY_SHARE)}).",
    )

    api = parser.add_argument_group("API")
    api.add_argument(
        "--api-url", default=None, metavar="URL",
        help="Adresse de l'API (défaut : variable DELAYWATCH_API_URL ou fichier .env).",
    )
    api.add_argument(
        "--api-key", default=None, metavar="CLÉ",
        help="Clé d'API (défaut : variable DELAYWATCH_API_KEY ou fichier .env). La clé "
        "n'est jamais affichée.",
    )
    api.add_argument(
        "--timeout", type=parse_positive_number, default=DEFAULT_TIMEOUT, metavar="SECONDES",
        help=f"Délai d'attente d'une requête, en secondes (défaut : {DEFAULT_TIMEOUT:g}).",
    )

    misc = parser.add_argument_group("Divers")
    misc.add_argument("-h", "--help", action="help", help="Affiche cette aide et quitte.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analyse les options et complète les valeurs du décalage (``SystemExit`` si invalides)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.shift and (args.shift_factor is not None or args.same_day_share is not None):
        parser.error("--shift-factor et --same-day-share ne s'utilisent qu'avec --shift")
    if args.shift_factor is None:
        args.shift_factor = SHIFT_AMOUNT_FACTOR
    if args.same_day_share is None:
        args.same_day_share = SHIFT_SAME_DAY_SHARE
    return args


# ---------------------------------------------------------------------------
# Commandes à envoyer
# ---------------------------------------------------------------------------


def load_project_params() -> Params:
    """Paramètres du projet ; lève :class:`InputError` s'ils sont illisibles."""
    try:
        return get_params()
    except (OSError, ValueError, yaml.YAMLError):
        raise InputError(
            "paramètres du projet illisibles (params.yaml, variable DELAYWATCH_PARAMS)."
        ) from None


def synthetic_orders(n_orders: int, seed: int) -> pd.DataFrame:
    """Commandes synthétiques construites en mémoire avec les fonctions du pipeline de
    données : générateur, suppression des données personnelles, retrait des annulations,
    agrégation par commande."""
    items = filter_cancelled(drop_personal_columns(make_sample(n_orders=n_orders, seed=seed)))
    return aggregate_orders(parse_dates(items))


def read_split(source: str, processed_dir: Path) -> pd.DataFrame | None:
    """Partie préparée, ou ``None`` si son fichier est absent ; lève :class:`InputError` si
    elle est illisible ou s'il lui manque des champs de ``PredictRequest``."""
    try:
        orders = load_split(source, processed_dir)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):  # fichier corrompu, accès refusé…
        raise InputError(f"partie « {source} » illisible dans {processed_dir}.") from None
    missing = [name for name in ORDER_FIELDS if name not in orders.columns]
    if missing:
        raise InputError(
            f"partie « {source} » incomplète, colonne(s) absente(s) : {', '.join(missing)}."
        )
    return orders


def load_orders(source: str, n: int, seed: int, processed_dir: Path) -> tuple[pd.DataFrame, str]:
    """Commandes candidates et phrase décrivant leur origine.

    Partie préparée absente ou vide → repli sur le générateur synthétique, signalé dans la
    phrase.
    """
    if source == SYNTHETIC:
        origin = "générateur synthétique (--source synthetic)"
    else:
        orders = read_split(source, processed_dir)
        if orders is not None and not orders.empty:
            return orders, f"partie « {source} » des données préparées ({processed_dir})"
        problem = "introuvable" if orders is None else "vide"
        origin = (
            f"partie « {source} » {problem} dans {processed_dir} : commandes produites par le "
            "générateur synthétique"
        )
    # Le double de commandes : le pipeline retire les commandes annulées (environ 4 %).
    return synthetic_orders(2 * n, seed), origin


def same_day_scheduled_days(orders: pd.DataFrame) -> int:
    """Délai promis des commandes « Same Day » observé dans les données (0 à défaut)."""
    days = orders.loc[orders["shipping_mode"] == SAME_DAY, "scheduled_days"].dropna()
    return int(days.mode().iloc[0]) if len(days) else 0


def shift_orders(
    orders: pd.DataFrame,
    rng: np.random.Generator,
    amount_factor: float = SHIFT_AMOUNT_FACTOR,
    same_day_share: float = SHIFT_SAME_DAY_SHARE,
    same_day_days: int = 0,
) -> pd.DataFrame:
    """Commandes décalées : ``order_total`` et ``sales`` multipliés par ``amount_factor``,
    une part ``same_day_share`` des commandes (tirée au hasard) passée en « Same Day » avec
    le délai promis ``same_day_days``."""
    out = orders.copy()
    for column in SHIFTED_AMOUNTS:
        out[column] = (out[column] * amount_factor).round(2)
    switched = out.index[rng.choice(len(out), size=round(same_day_share * len(out)), replace=False)]
    out.loc[switched, "shipping_mode"] = SAME_DAY
    out.loc[switched, "scheduled_days"] = same_day_days
    return out


def to_payload(order: Mapping[str, Any], order_ref: str, variant_b: bool = False) -> dict[str, Any]:
    """Commande → corps de ``POST /v1/predict`` : champs de ``PredictRequest`` seulement,
    dates ISO 8601 et nombres Python ; ``shipping_date`` seulement en variante B (si connue)."""
    payload = {"order_ref": order_ref, **{name: order[name] for name in ORDER_FIELDS}}
    if variant_b and not pd.isna(order.get("shipping_date")):
        payload["shipping_date"] = order["shipping_date"]
    return to_jsonable(payload)


def build_payloads(
    orders: pd.DataFrame,
    n: int,
    seed: int,
    *,
    b_share: float = 0.0,
    shift: bool = False,
    shift_factor: float = SHIFT_AMOUNT_FACTOR,
    same_day_share: float = SHIFT_SAME_DAY_SHARE,
) -> list[dict[str, Any]]:
    """Tire ``n`` commandes (graine ``seed`` ; avec remise seulement si la source en compte
    moins), choisit celles envoyées en variante B, applique le décalage éventuel et retourne
    les corps de requête. Le tirage ne dépend pas de ``shift`` : avec la même graine, les
    commandes décalées sont les mêmes que les commandes normales."""
    rng = np.random.default_rng(seed)
    usable = orders.dropna(subset=list(ORDER_FIELDS))
    if usable.empty:
        raise InputError("aucune commande complète dans la source.")
    sample = usable.sample(n=n, replace=len(usable) < n, random_state=rng).reset_index(drop=True)
    variant_b = np.zeros(n, dtype=bool)
    variant_b[rng.choice(n, size=round(b_share * n), replace=False)] = True
    if shift:
        days = same_day_scheduled_days(usable)
        sample = shift_orders(sample, rng, shift_factor, same_day_share, days)
    return [
        to_payload(order, f"{ORDER_REF_PREFIX}-{i:05d}", bool(is_b))
        for i, (order, is_b) in enumerate(
            zip(sample.to_dict("records"), variant_b, strict=True), start=1
        )
    ]


# ---------------------------------------------------------------------------
# Envoi
# ---------------------------------------------------------------------------


@dataclass
class SimulationReport:
    """Bilan d'une simulation : des comptes, aucune donnée de commande."""

    planned: int
    sent: int = 0
    accepted: int = 0
    alerts: int = 0
    rate_limit_waits: int = 0
    variants: Counter[str] = field(default_factory=Counter)
    #: Message d'erreur (en français) → nombre d'occurrences.
    errors: Counter[str] = field(default_factory=Counter)
    #: Raison d'un arrêt avant la fin (API injoignable, limite de débit, interruption).
    stopped: str | None = None


class RateLimitStop(Exception):
    """Limite de débit persistante : attendre davantage est inutile, la simulation s'arrête.
    Le message (en français) donne la raison de l'arrêt."""


def predict_with_retry(
    client: DelayWatchClient,
    payload: dict[str, Any],
    report: SimulationReport,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """``client.predict`` ; sur HTTP 429, attend la durée demandée par l'API (en-tête
    ``Retry-After``, sinon ``RATE_LIMIT_WAIT_SECONDS``) puis réessaie, au plus
    ``RATE_LIMIT_MAX_RETRIES`` fois.

    Lève :class:`RateLimitStop` si l'API demande d'attendre plus de
    ``RATE_LIMIT_MAX_WAIT_SECONDS`` ou si la limite persiste après le dernier essai, et
    :class:`APIError` pour toute autre erreur.
    """
    for attempt in range(RATE_LIMIT_MAX_RETRIES + 1):
        try:
            return client.predict(payload)
        except APIError as exc:
            if exc.status_code != HTTP_TOO_MANY_REQUESTS:
                raise
            wait = RATE_LIMIT_WAIT_SECONDS if exc.retry_after is None else exc.retry_after
        if attempt == RATE_LIMIT_MAX_RETRIES:
            break
        if wait > RATE_LIMIT_MAX_WAIT_SECONDS:
            raise RateLimitStop(
                f"limite de débit de l'API atteinte, nouvel essai possible dans "
                f"{_decimal(wait)} s (attente maximale : "
                f"{_decimal(RATE_LIMIT_MAX_WAIT_SECONDS)} s)."
            )
        print(
            f"Limite de débit de l'API atteinte (HTTP 429) : nouvel essai dans "
            f"{_decimal(wait)} s ({attempt + 1}/{RATE_LIMIT_MAX_RETRIES}).",
            flush=True,
        )
        report.rate_limit_waits += 1
        sleep(wait)
    raise RateLimitStop(
        f"limite de débit de l'API toujours atteinte après {RATE_LIMIT_MAX_RETRIES} "
        "nouveaux essais."
    )


def send_orders(
    client: DelayWatchClient,
    payloads: list[dict[str, Any]],
    sleep: Callable[[float], None] = time.sleep,
) -> SimulationReport:
    """Envoie les commandes une à une et compte les résultats. Une erreur de l'API est
    comptée et la simulation continue ; elle s'arrête si l'API est injoignable ou si la
    limite de débit persiste."""
    report = SimulationReport(planned=len(payloads))
    try:
        for payload in payloads:
            report.sent += 1
            try:
                result = predict_with_retry(client, payload, report, sleep)
            except RateLimitStop as exc:  # détail de l'API non repris (message à nous)
                report.errors[RATE_LIMIT_ERROR] += 1
                report.stopped = str(exc)
                break
            except APIError as exc:
                report.errors[str(exc)] += 1
                if exc.status_code is None:  # API injoignable : inutile d'insister
                    report.stopped = "aucune réponse de l'API (voir les erreurs ci-dessous)."
                    break
                continue
            if not isinstance(result, Mapping):
                report.errors[_UNEXPECTED_RESPONSE] += 1
                continue
            report.accepted += 1
            report.alerts += result.get("alert") is True
            report.variants[str(result.get("variant") or "?")] += 1
    except KeyboardInterrupt:
        report.stopped = "interrompue par l'utilisateur."
    return report


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------


def describe_run(
    args: argparse.Namespace, origin: str, payloads: list[dict[str, Any]], base_url: str
) -> str:
    """En-tête de la simulation : volume, source, variantes, décalage (jamais la clé)."""
    n_b = sum("shipping_date" in payload for payload in payloads)
    shift = "non"
    if args.shift:
        shift = (
            f"oui ({SHIFTED_AMOUNTS_LABEL} multipliés par {_decimal(args.shift_factor)}, "
            f"{fr_percent(args.same_day_share)} des commandes passées en {SAME_DAY})"
        )
    return "\n".join(
        [
            f"Simulation : {len(payloads)} commande(s) à envoyer à l'API {base_url}.",
            f"Source : {origin}.",
            f"Variantes : A = {len(payloads) - n_b}, B = {n_b} (date d'expédition fournie).",
            f"Décalage : {shift}.",
        ]
    )


def format_report(report: SimulationReport) -> str:
    """Résumé final en français : envoyées, acceptées par variante, alertes, erreurs."""
    lines = [f"Commandes envoyées : {report.sent} sur {report.planned}."]
    if report.stopped:
        lines.append(f"Simulation arrêtée : {report.stopped}")
    variants = ", ".join(f"{name} = {count}" for name, count in sorted(report.variants.items()))
    accepted = f"  acceptées : {report.accepted}"
    lines.append(f"{accepted} (variante {variants})" if variants else accepted)
    alert_rate = (
        f" ({fr_percent(report.alerts / report.accepted)} des commandes acceptées)"
        if report.accepted
        else ""
    )
    lines.append(f"  alertes : {report.alerts}{alert_rate}")
    lines.append(f"  erreurs : {sum(report.errors.values())}")
    lines += [f"    - {message} ({count} fois)" for message, count in report.errors.most_common()]
    if report.rate_limit_waits:
        lines.append(f"  attentes dues à la limite de débit : {report.rate_limit_waits}")
    if report.accepted:
        lines.append(drift_commands())
    return "\n".join(lines)


def _command_path(path: Path) -> str:
    """Chemin affiché dans une commande : relatif au dossier courant si possible, avec des
    barres obliques (valables sous Windows comme ailleurs), entre guillemets s'il contient
    une espace."""
    with contextlib.suppress(ValueError):  # hors du dossier courant : chemin absolu
        path = path.relative_to(Path.cwd())
    text = path.as_posix()
    return f'"{text}"' if " " in text else text


def drift_commands() -> str:
    """Deux lignes : calcul de la dérive pour l'API lancée depuis le projet, puis pour
    l'API sous Docker Compose.

    Les chemins sont les valeurs par défaut de :class:`Settings` (dossiers ``logs`` et
    ``models`` du projet), donnés explicitement : le fichier ``.env`` de Docker Compose
    (``DELAYWATCH_MODEL_DIR=/app/models``…) ne vaut que dans le conteneur.
    """
    log = Settings.model_fields["log_dir"].default / PREDICTIONS_LOG
    reference = Settings.model_fields["model_dir"].default / REFERENCE_FILE
    local = f"{DRIFT_PROG} --log {_command_path(log)} --reference {_command_path(reference)}"
    return (
        f"Calcul de la dérive (API lancée depuis le projet) : {local}\n"
        f"Calcul de la dérive (API sous Docker Compose) : {DOCKER_DRIFT_COMMAND}"
    )


def _print_error(message: str) -> None:
    """Message d'erreur en français sur ``stderr`` (jamais de trace technique)."""
    print(f"{PROG} : erreur : {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    client: DelayWatchClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Point d'entrée de la simulation ; retourne le code de sortie.

    ``client`` : client déjà construit (tests : API en mémoire ou ``MockTransport``), non
    fermé ; sinon un client est créé à partir des options et de l'environnement, puis fermé.
    ``sleep`` : fonction d'attente sur HTTP 429 (tests : aucune vraie attente).
    """
    force_utf8_output()  # avant tout affichage, y compris --help
    try:
        args = parse_args(argv)
    except SystemExit as exc:  # --help ou options invalides
        return exit_status(exc)

    try:
        params = load_project_params()
        seed = params.seed if args.seed is None else args.seed
        processed_dir = params.resolve(params.data.processed_dir)
        orders, origin = load_orders(args.source, args.n, seed, processed_dir)
        payloads = build_payloads(
            orders,
            args.n,
            seed,
            b_share=args.b_share,
            shift=args.shift,
            shift_factor=args.shift_factor,
            same_day_share=args.same_day_share,
        )
        api = client if client is not None else make_client(args)
    except InputError as exc:
        _print_error(str(exc))
        return EXIT_INVALID_INPUT

    print(describe_run(args, origin, payloads, api.base_url), flush=True)
    try:
        report = send_orders(api, payloads, sleep)
    finally:
        if client is None:
            api.close()
    print(format_report(report))
    if not report.accepted:
        _print_error("aucune commande acceptée par l'API.")
        return EXIT_API_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
