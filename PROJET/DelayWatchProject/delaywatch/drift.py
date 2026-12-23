"""Surveillance de la dérive des données (phase 5).

Deux temps :

1. **À l'entraînement** (:func:`write_reference_stats`, appelée à la fin de
   ``delaywatch.models.train_classifier.run``) : statistiques de référence calculées sur
   l'ensemble d'**entraînement** et écrites dans ``models/reference_stats.json`` : moyenne et
   écart-type des variables numériques, parts des modes d'expédition et des marchés,
   catégories de produit connues, taux de retard réel par marché, et taux d'alerte de la
   variante A sur la **validation** (global et par marché). Uniquement des agrégats : aucune
   ligne de commande, aucune donnée personnelle.
2. **En service** (``python -m delaywatch.drift``) : les prédictions journalisées par l'API
   (``logs/predictions.jsonl``) sont comparées à cette référence ; le rapport est écrit dans
   ``logs/drift_latest.json``, repris tel quel par ``GET /stats`` et la page « Pilotage ».

Indicateurs (seuils lus dans ``params.yaml``, section ``drift``) :

- variable numérique : écart normalisé ``|moyenne récente − moyenne de référence| /
  écart-type de référence`` ; dérive au-delà de ``mean_shift_threshold`` ;
- part d'une catégorie (mode d'expédition, marché) : même écart pour une variable 0/1,
  ``|q − p| / √(p(1 − p))`` ;
- nouvelles catégories de produit : part des prédictions dont la catégorie est absente de
  l'entraînement ; dérive au-delà de ``new_category_share_max`` ;
- taux d'alerte par marché, sur les prédictions de la variante A seulement (la variante B
  contient la cible, ADR 001), comparé au taux d'alerte de A sur la validation.

Moins de ``min_requests`` prédictions : « pas assez de requêtes », aucun verdict.

Usage : ``python -m delaywatch.drift [--log FICHIER] [--reference FICHIER] [--out FICHIER]
[--last N]``. Codes de sortie : 0 rapport écrit (dérive, pas de dérive ou pas assez de
requêtes) ; 2 fichier introuvable ou illisible, option, configuration (``.env``) ou
paramètres (``params.yaml``) invalides.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import ValidationError

from delaywatch.config import TARGET_CLASSIF, DriftParams, Settings, features_for, get_params
from delaywatch.console import FrenchArgumentParser, FrenchHelpFormatter, force_utf8_output
from delaywatch.labels import field_label
from delaywatch.tracking import read_json, write_json

PROG = "python -m delaywatch.drift"
REFERENCE_FILE = "reference_stats.json"
#: Mêmes noms que dans ``delaywatch.api.main`` (non importé ici : il charge toute l'API).
PREDICTIONS_LOG = "predictions.jsonl"
DRIFT_FILE = "drift_latest.json"

#: Variables surveillées (listes de l'étude, pas des hyper-paramètres).
NUMERIC_FEATURES: tuple[str, ...] = (
    "scheduled_days",
    "quantity_total",
    "order_total",
    "sales",
    "n_items",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("shipping_mode", "market")
CATEGORY_COLUMN = "category_name"
MARKET_COLUMN = "market"
#: Variables textuelles lues dans le journal (parts surveillées et catégorie de produit).
TEXT_FEATURES: tuple[str, ...] = (*CATEGORICAL_FEATURES, CATEGORY_COLUMN)
#: Nombre maximal de nouvelles catégories citées dans le rapport.
MAX_LISTED_CATEGORIES = 20
#: Décimales des nombres du rapport.
DIGITS = 4
#: Remplacement du rapport refusé tant que l'API le lit (Windows, ``/stats``) : nombre
#: d'essais et attente entre deux essais, en secondes.
REPLACE_ATTEMPTS = 5
REPLACE_WAIT_SECONDS = 0.2

EXIT_OK = 0
EXIT_ERROR = 2

STATUS_LABELS: dict[str, str] = {
    "drift": "DÉRIVE",
    "ok": "pas de dérive",
    "not_enough_data": "pas de verdict (pas assez de requêtes)",
}


class DriftError(Exception):
    """Fichier introuvable, illisible ou impossible à écrire (code de sortie 2)."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), DIGITS)


def _differs(a: float, b: float) -> bool:
    """Vrai si deux valeurs diffèrent (aux erreurs d'arrondi près)."""
    return not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _is_number(value: Any) -> bool:
    """Nombre fini (ni booléen, ni texte, ni NaN, ni infini)."""
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, OverflowError):
        return False


def _is_rate(value: Any, optional: bool = False) -> bool:
    """Part ou taux : nombre fini entre 0 et 1 (ou ``None`` si ``optional``)."""
    if value is None:
        return optional
    return _is_number(value) and 0 <= value <= 1


# ---------------------------------------------------------------------------
# Statistiques de référence (à l'entraînement)
# ---------------------------------------------------------------------------


def validation_alerts(model: Any, val: pd.DataFrame, threshold: float) -> np.ndarray:
    """Alertes de la variante A sur la validation : probabilité ≥ seuil opérationnel."""
    return model.predict_proba(val[features_for("A")])[:, 1] >= threshold


def _shares(values: pd.Series) -> dict[str, float]:
    """Part de chaque valeur (somme 1), par ordre alphabétique."""
    shares = values.value_counts(normalize=True)
    return {str(value): float(share) for value, share in sorted(shares.items())}


def reference_stats(
    train: pd.DataFrame,
    val: pd.DataFrame,
    data_md5: str,
    val_alerts: np.ndarray | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Statistiques de référence (agrégats seulement).

    ``val_alerts`` : alertes de la variante A sur chaque commande de validation (seuil
    ``threshold``), ou ``None`` si A n'a pas été entraînée : taux d'alerte de référence nuls.
    """
    late = train.groupby(MARKET_COLUMN)[TARGET_CLASSIF].agg(["mean", "size"])
    val_markets = val[MARKET_COLUMN].to_numpy()
    markets: dict[str, dict[str, Any]] = {}
    for market in sorted(set(train[MARKET_COLUMN]) | set(val_markets)):
        in_val = val_markets == market
        markets[str(market)] = {
            "late_rate_train": float(late["mean"][market]) if market in late.index else None,
            "n_train": int(late["size"].get(market, 0)),
            "alert_rate_val": (
                float(val_alerts[in_val].mean())
                if val_alerts is not None and in_val.any()
                else None
            ),
            "n_val": int(in_val.sum()),
        }
    alert_reference = None
    if val_alerts is not None:
        alert_reference = {
            "variant": "A",
            "split": "val",
            "threshold": float(threshold),
            "alert_rate_val": float(np.mean(val_alerts)),
        }
    return {
        "created_at": _now(),
        "data_md5": data_md5,
        "n_train": len(train),
        "numeric": {  # écart-type de population (ddof=0)
            name: {"mean": float(train[name].mean()), "std": float(train[name].std(ddof=0))}
            for name in NUMERIC_FEATURES
        },
        "categorical": {feature: _shares(train[feature]) for feature in CATEGORICAL_FEATURES},
        "known_categories": {
            CATEGORY_COLUMN: sorted(train[CATEGORY_COLUMN].dropna().astype(str).unique())
        },
        "markets": markets,
        "alert_reference": alert_reference,
    }


def write_reference_stats(
    out_dir: Path,
    train: pd.DataFrame,
    val: pd.DataFrame,
    data_md5: str,
    model_a: Any | None = None,
    threshold_a: float | None = None,
) -> Path:
    """Écrit ``reference_stats.json`` (appelée à la fin de l'entraînement des classifieurs).

    ``model_a`` / ``threshold_a`` : meilleur pipeline de la variante A et son seuil
    opérationnel. Si seule B vient d'être entraînée (``model_a`` nul), les taux d'alerte de
    référence de A sont repris du fichier existant s'il porte la même empreinte ``data_md5``,
    sinon ils restent nuls.
    """
    path = Path(out_dir) / REFERENCE_FILE
    alerts = None if model_a is None else validation_alerts(model_a, val, threshold_a)
    stats = reference_stats(train, val, data_md5, alerts, threshold_a)
    if model_a is None:
        previous = None
        with contextlib.suppress(OSError, ValueError):
            previous = read_json(path)
        if isinstance(previous, dict) and previous.get("data_md5") == data_md5:
            stats["alert_reference"] = previous.get("alert_reference")
            old_markets = previous.get("markets") or {}
            for market, entry in stats["markets"].items():
                entry["alert_rate_val"] = (old_markets.get(market) or {}).get("alert_rate_val")
    return write_json(path, stats)


def _is_complete(reference: Any) -> bool:
    """Référence de la forme écrite par :func:`reference_stats` : nombres finis, écarts-types
    positifs ou nuls, parts et taux entre 0 et 1, catégories connues en liste de textes."""
    if not isinstance(reference, dict):
        return False
    numeric, categorical = reference.get("numeric"), reference.get("categorical")
    known, markets = reference.get("known_categories"), reference.get("markets")
    alert_reference = reference.get("alert_reference")
    return (
        isinstance(numeric, dict)
        and all(
            isinstance(numeric.get(name), dict)
            and _is_number(numeric[name].get("mean"))
            and _is_number(numeric[name].get("std"))
            and numeric[name]["std"] >= 0
            for name in NUMERIC_FEATURES
        )
        and isinstance(categorical, dict)
        and all(
            isinstance(categorical.get(name), dict)
            and all(_is_rate(share) for share in categorical[name].values())
            for name in CATEGORICAL_FEATURES
        )
        and isinstance(known, dict)
        and isinstance(known.get(CATEGORY_COLUMN), list)
        and all(isinstance(value, str) for value in known[CATEGORY_COLUMN])
        and isinstance(markets, dict)
        and all(
            isinstance(entry, dict)
            and isinstance(entry.get("n_val"), int)
            and _is_rate(entry.get("late_rate_train"), optional=True)
            and _is_rate(entry.get("alert_rate_val"), optional=True)
            for entry in markets.values()
        )
        and (
            alert_reference is None
            or (
                isinstance(alert_reference, dict)
                and _is_rate(alert_reference.get("alert_rate_val"), optional=True)
            )
        )
    )


def load_reference(path: Path) -> dict[str, Any]:
    """Lit ``reference_stats.json`` ; :class:`DriftError` s'il manque, est illisible ou n'a
    pas la forme attendue."""
    try:
        reference = json.loads(Path(path).read_text("utf-8"))
    except FileNotFoundError:
        raise DriftError(
            f"statistiques de référence introuvables : {path}. Vérifier l'option --reference "
            "ou la variable DELAYWATCH_MODEL_DIR (environnement ou fichier .env) ; si le "
            "fichier n'existe pas encore, lancer d'abord l'entraînement "
            "(python -m delaywatch.models.train_classifier)."
        ) from None
    except (OSError, ValueError):
        raise DriftError(f"statistiques de référence illisibles : {path}.") from None
    if not _is_complete(reference):
        raise DriftError(
            f"statistiques de référence incomplètes : {path} (relancer l'entraînement)."
        )
    return reference


# ---------------------------------------------------------------------------
# Journal des prédictions
# ---------------------------------------------------------------------------


def _is_valid(record: Any) -> bool:
    """Ligne exploitable : entrée avec les variables surveillées, sortie avec l'alerte."""
    if not isinstance(record, dict):
        return False
    inputs, output = record.get("input"), record.get("output")
    return (
        isinstance(inputs, dict)
        and isinstance(output, dict)
        and isinstance(output.get("alert"), bool)
        and all(_is_number(inputs.get(name)) for name in NUMERIC_FEATURES)
        and all(isinstance(inputs.get(name), str) for name in TEXT_FEATURES)
    )


def _essentials(record: dict[str, Any]) -> dict[str, Any]:
    """Seuls les champs utiles à la dérive (variables surveillées, alerte, variante, date) :
    la mémoire reste faible même sur un long journal."""
    timestamp = record.get("timestamp")
    return {
        "timestamp": timestamp if isinstance(timestamp, str) else None,
        "variant": record.get("variant"),
        "input": {name: record["input"][name] for name in (*NUMERIC_FEATURES, *TEXT_FEATURES)},
        "output": {"alert": record["output"]["alert"]},
    }


def read_predictions(path: Path, last: int | None = None) -> tuple[list[dict[str, Any]], int]:
    """Prédictions valides du journal (les ``last`` dernières si demandé), réduites aux champs
    utiles à la dérive, et nombre de lignes ignorées sur tout le fichier (JSON invalide,
    entrée ou sortie absente ou incomplète). Les lignes vides ne comptent pas."""
    records: deque[dict[str, Any]] = deque(maxlen=last)
    skipped = 0
    try:
        with open(path, "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:  # JSON ou UTF-8 invalide
                    record = None
                if _is_valid(record):
                    records.append(_essentials(record))
                else:
                    skipped += 1
    except FileNotFoundError:
        raise DriftError(
            f"journal des prédictions introuvable : {path} (l'API écrit ce fichier dans "
            "DELAYWATCH_LOG_DIR à chaque prédiction)."
        ) from None
    except OSError:
        raise DriftError(f"journal des prédictions illisible : {path}.") from None
    return list(records), skipped


# ---------------------------------------------------------------------------
# Calcul de la dérive
# ---------------------------------------------------------------------------


def mean_shift(
    recent: float, mean_ref: float, std_ref: float, threshold: float
) -> tuple[float | None, bool]:
    """Écart normalisé ``|moyenne récente − moyenne de référence| / écart-type de référence``
    et dérive (écart > seuil).

    Écart-type de référence nul : pas d'écart normalisé, dérive dès que la moyenne change.
    Écart au-delà du plus grand flottant (montants démesurés) : pas d'écart normalisé, dérive.
    Une part de catégorie ou un taux d'alerte est la moyenne d'une variable 0/1, d'écart-type
    ``√(p(1 − p))`` (nul si p vaut 0 ou 1).
    """
    if std_ref > 0:
        shift = abs(recent - mean_ref) / std_ref
        if not math.isfinite(shift):
            return None, True
        return shift, shift > threshold
    return None, _differs(recent, mean_ref)


def _proportion_std(p: float) -> float:
    return math.sqrt(p * (1 - p))


def _mean(values: list[float]) -> float | None:
    """Moyenne exacte sans dépassement de capacité : chaque valeur est divisée avant la
    somme (deux montants de 1e308 ne débordent pas). ``None`` si la moyenne elle-même dépasse
    le plus grand flottant."""
    try:
        return math.fsum(value / len(values) for value in values)
    except OverflowError:
        return None


def numeric_drift(
    inputs: list[dict[str, Any]], reference: dict[str, Any], threshold: float
) -> list[dict[str, Any]]:
    """Dérive de la moyenne de chaque variable numérique (moyenne au-delà du plus grand
    flottant : moyenne récente et écart non renseignés, dérive signalée)."""
    rows = []
    for feature in NUMERIC_FEATURES:
        ref = reference[feature]
        recent = _mean([float(x[feature]) for x in inputs])
        if recent is None:
            shift, drift = None, True
        else:
            shift, drift = mean_shift(recent, ref["mean"], ref["std"], threshold)
        rows.append(
            {
                "feature": feature,
                "mean_ref": _round(ref["mean"]),
                "std_ref": _round(ref["std"]),
                "mean_recent": _round(recent),
                "mean_shift": _round(shift),
                "drift": drift,
            }
        )
    return rows


def categorical_drift(
    inputs: list[dict[str, Any]], reference: dict[str, Any], threshold: float
) -> list[dict[str, Any]]:
    """Dérive de la part de chaque valeur (référence ∪ récentes) des variables catégorielles."""
    rows = []
    for feature in CATEGORICAL_FEATURES:
        shares_ref = reference[feature]
        counts = Counter(x[feature] for x in inputs)
        for value in sorted(set(shares_ref) | set(counts)):
            p, q = shares_ref.get(value, 0.0), counts[value] / len(inputs)
            shift, drift = mean_shift(q, p, _proportion_std(p), threshold)
            rows.append(
                {
                    "feature": feature,
                    "value": value,
                    "share_ref": _round(p),
                    "share_recent": _round(q),
                    "mean_shift": _round(shift),
                    "drift": drift,
                }
            )
    return rows


def new_category_drift(
    inputs: list[dict[str, Any]], known: list[str], share_max: float
) -> dict[str, Any]:
    """Part des prédictions dont la catégorie de produit est absente de l'entraînement."""
    known_set = set(known)
    unseen = [x[CATEGORY_COLUMN] for x in inputs if x[CATEGORY_COLUMN] not in known_set]
    share = len(unseen) / len(inputs)
    return {
        "share": _round(share),
        "values": sorted(set(unseen))[:MAX_LISTED_CATEGORIES],
        "drift": share > share_max,
    }


def market_drift(
    records: list[dict[str, Any]], reference: dict[str, Any], params: DriftParams
) -> list[dict[str, Any]]:
    """Taux d'alerte récent par marché (prédictions de la variante A seulement).

    Référence : taux d'alerte de A sur la validation du marché s'il porte sur au moins
    ``min_requests`` commandes (``val_market``), sinon taux global de la validation
    (``val_global``). Un marché avec moins de ``min_requests`` prédictions A n'est pas évalué
    (écart et dérive nuls). Marchés listés : ceux de la référence et ceux des prédictions A.
    """
    alerts: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        if record.get("variant") == "A":
            alerts[record["input"][MARKET_COLUMN]].append(record["output"]["alert"])
    ref_markets = reference.get("markets") or {}
    global_rate = (reference.get("alert_reference") or {}).get("alert_rate_val")
    rows = []
    for market in sorted(set(ref_markets) | set(alerts)):
        ref = ref_markets.get(market) or {}
        if ref.get("alert_rate_val") is not None and (ref.get("n_val") or 0) >= params.min_requests:
            rate_ref, source = ref["alert_rate_val"], "val_market"
        elif global_rate is not None:
            rate_ref, source = global_rate, "val_global"
        else:  # variante A jamais entraînée sur ces données : pas de référence
            rate_ref, source = None, None
        market_alerts = alerts.get(market, [])
        recent = statistics.fmean(market_alerts) if market_alerts else None
        enough = len(market_alerts) >= max(params.min_requests, 1)
        shift = drift = None
        if enough and rate_ref is not None:
            shift, drift = mean_shift(
                recent, rate_ref, _proportion_std(rate_ref), params.mean_shift_threshold
            )
        rows.append(
            {
                "market": market,
                "n_predictions": len(market_alerts),
                "alert_rate_recent": _round(recent),
                "alert_rate_ref": _round(rate_ref),
                "alert_rate_ref_source": source,
                "late_rate_train": _round(ref.get("late_rate_train")),
                "mean_shift": _round(shift),
                "drift": drift,
            }
        )
    return rows


def compute_drift(
    records: list[dict[str, Any]],
    reference: dict[str, Any],
    n_skipped: int = 0,
    params: DriftParams | None = None,
) -> dict[str, Any]:
    """Rapport de dérive des prédictions récentes par rapport à la référence.

    ``params`` : section ``drift`` de ``params.yaml`` par défaut. Moins de ``min_requests``
    prédictions : statut ``not_enough_data``, aucun indicateur calculé.
    """
    params = params or get_params().drift
    n = len(records)
    report: dict[str, Any] = {
        "computed_at": _now(),
        "status": "not_enough_data",
        "message": (
            f"Pas assez de requêtes : {n} prédiction(s) récente(s) pour un minimum de "
            f"{params.min_requests} ; pas de verdict."
        ),
        "n_predictions": n,
        "n_skipped_lines": n_skipped,
        "first_timestamp": records[0].get("timestamp") if records else None,
        "last_timestamp": records[-1].get("timestamp") if records else None,
        "min_requests": params.min_requests,
        "mean_shift_threshold": params.mean_shift_threshold,
        "new_category_share_max": params.new_category_share_max,
        "numeric": [],
        "categorical": [],
        "new_categories": None,
        "markets": [],
        "drifted": [],
    }
    if n < max(params.min_requests, 1):
        return report

    inputs = [record["input"] for record in records]
    threshold = params.mean_shift_threshold
    numeric = numeric_drift(inputs, reference["numeric"], threshold)
    categorical = categorical_drift(inputs, reference["categorical"], threshold)
    new_categories = new_category_drift(
        inputs, reference["known_categories"][CATEGORY_COLUMN], params.new_category_share_max
    )
    markets = market_drift(records, reference, params)

    drifted = [row["feature"] for row in numeric if row["drift"]]
    drifted += [f"{row['feature']}={row['value']}" for row in categorical if row["drift"]]
    if new_categories["drift"]:
        drifted.append(f"{CATEGORY_COLUMN}=nouvelles catégories")
    drifted += [
        f"{MARKET_COLUMN}={row['market']} (taux d'alerte)" for row in markets if row["drift"]
    ]
    if drifted:
        status = "drift"
        message = f"DÉRIVE détectée sur {len(drifted)} indicateur(s) ({n} prédictions récentes)."
    else:
        status = "ok"
        message = f"Aucune dérive détectée sur les {n} prédictions récentes."
    report.update(
        status=status,
        message=message,
        numeric=numeric,
        categorical=categorical,
        new_categories=new_categories,
        markets=markets,
        drifted=drifted,
    )
    return report


def write_report(
    report: dict[str, Any], path: Path, sleep: Callable[[float], None] = time.sleep
) -> Path:
    """Écrit le rapport de façon atomique : fichier temporaire au nom unique dans le même
    dossier, puis remplacement (``/stats`` ne lit jamais un fichier à moitié écrit).

    Sous Windows, le remplacement est refusé tant que l'API lit l'ancien rapport : nouveaux
    essais rapprochés (``REPLACE_ATTEMPTS``). Le fichier temporaire ne reste jamais sur le
    disque. Nombres finis uniquement (JSON strict, sans NaN ni infini).
    """
    path = Path(path)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        for _ in range(REPLACE_ATTEMPTS - 1):
            try:
                tmp.replace(path)
                return path
            except PermissionError:  # Windows : ancien rapport ouvert par l'API
                sleep(REPLACE_WAIT_SECONDS)
        tmp.replace(path)  # dernier essai
        return path
    except (OSError, ValueError):  # ValueError : texte non encodable (journal modifié à la main)
        raise DriftError(f"écriture du rapport impossible : {path}.") from None
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def run_drift(
    log_path: Path,
    reference_path: Path,
    out_path: Path,
    params: DriftParams,
    last: int | None = None,
) -> dict[str, Any]:
    """Lit la référence et le journal, calcule la dérive et écrit le rapport ``out_path``."""
    reference = load_reference(reference_path)
    records, skipped = read_predictions(log_path, last)
    report = compute_drift(records, reference, skipped, params)
    write_report(report, out_path)
    return report


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    """Entier strictement positif (option ``--last``)."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"entier strictement positif attendu, reçu « {text} »")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Analyseur d'arguments (aide et erreurs en français)."""
    parser = FrenchArgumentParser(
        prog=PROG,
        description="Compare les prédictions journalisées par l'API aux statistiques de "
        "référence de l'entraînement et écrit le rapport de dérive (lu par /stats).",
        formatter_class=FrenchHelpFormatter,
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--log",
        type=Path,
        metavar="FICHIER",
        help=f"Journal des prédictions (défaut : {PREDICTIONS_LOG} dans DELAYWATCH_LOG_DIR).",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        metavar="FICHIER",
        help=f"Statistiques de référence (défaut : {REFERENCE_FILE} dans DELAYWATCH_MODEL_DIR).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="FICHIER",
        help=f"Rapport écrit (défaut : {DRIFT_FILE} dans le dossier du journal, lu par /stats).",
    )
    parser.add_argument(
        "--last",
        type=_positive_int,
        metavar="N",
        help="Seulement les N dernières prédictions valides (défaut : toutes).",
    )
    parser.add_argument("-h", "--help", action="help", help="Affiche cette aide et quitte.")
    return parser


def drifted_label(entry: str) -> str:
    """Entrée de la liste ``drifted`` avec le libellé français de la variable (« Marché =
    Europe (taux d'alerte) ») ; le rapport JSON garde les noms techniques."""
    name, separator, value = entry.partition("=")
    return f"{field_label(name)} = {value}" if separator else field_label(name)


def format_summary(report: dict[str, Any], out_path: Path) -> str:
    """Résumé en français du rapport (affiché sur la sortie standard)."""
    lines = [
        f"Statut : {STATUS_LABELS[report['status']]}",
        report["message"],
        f"Prédictions analysées : {report['n_predictions']} (minimum : "
        f"{report['min_requests']} ; lignes ignorées : {report['n_skipped_lines']})",
    ]
    if report["drifted"]:
        labels = ", ".join(drifted_label(entry) for entry in report["drifted"])
        lines.append(f"Variables en dérive : {labels}")
    lines.append(f"Rapport écrit : {out_path}")
    return "\n".join(lines)


def load_drift_params() -> DriftParams:
    """Seuils de la section ``drift`` de ``params.yaml`` ; :class:`DriftError` si le fichier
    est absent, illisible ou invalide."""
    try:
        params = get_params().drift
    except (OSError, ValueError, yaml.YAMLError):  # ValueError : UTF-8 ou validation
        params = None
    if params is None or not math.isfinite(params.mean_shift_threshold):
        raise DriftError(
            "paramètres du projet illisibles ou invalides (params.yaml, variable "
            "DELAYWATCH_PARAMS)."
        )
    return params


def load_settings() -> Settings:
    """Réglages d'environnement ; :class:`DriftError` si une variable ``DELAYWATCH_*`` ou le
    fichier ``.env`` est invalide (seuls les noms des réglages sont cités, jamais leurs
    valeurs)."""
    try:
        return Settings()
    except ValidationError as exc:
        fields = sorted({".".join(map(str, error["loc"])) for error in exc.errors()})
        raise DriftError(
            "configuration invalide (variables DELAYWATCH_* ou fichier .env), réglage(s) : "
            f"{', '.join(fields)}."
        ) from None
    except UnicodeDecodeError:
        raise DriftError(
            "fichier .env illisible : encodage UTF-8 attendu (sous PowerShell 5.1, « > » et "
            "Out-File écrivent en UTF-16) ; réenregistrer le fichier en UTF-8."
        ) from None
    except OSError:
        raise DriftError("fichier .env illisible.") from None


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande ; retourne le code de sortie."""
    force_utf8_output()
    args = build_parser().parse_args(argv)  # option invalide : message français, code 2
    try:
        params = load_drift_params()
        log_path, reference_path = args.log, args.reference
        if log_path is None or reference_path is None:
            settings = load_settings()  # DELAYWATCH_LOG_DIR / DELAYWATCH_MODEL_DIR ou .env
            log_path = log_path or settings.log_dir / PREDICTIONS_LOG
            reference_path = reference_path or settings.model_dir / REFERENCE_FILE
        out_path = args.out or log_path.parent / DRIFT_FILE
        report = run_drift(log_path, reference_path, out_path, params, args.last)
    except DriftError as exc:
        print(f"{PROG} : erreur : {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(format_summary(report, out_path))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
