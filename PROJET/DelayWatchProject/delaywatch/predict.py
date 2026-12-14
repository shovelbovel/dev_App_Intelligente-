"""Logique de prédiction pure, partagée par l'API, la CLI et la simulation.

- :func:`load_artefacts` charge une fois ``model_info.json``, les pipelines (classifieurs A
  et B, régresseur) et construit les explicateurs ;
- :func:`predict_order` transforme une commande (champs du schéma ``PredictRequest``) en
  prédiction : variante, probabilité, alerte au seuil opérationnel, retard estimé, score
  de priorité, facteurs principaux.

Aucun accès réseau ni base de données ici.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from delaywatch.config import Variant, features_for
from delaywatch.data.features import add_calendar_features, add_prep_time
from delaywatch.models.explain import Explainer
from delaywatch.tracking import MODEL_INFO_FILE, read_json

TOP_K_FACTORS = 3

#: Champs de la requête utilisés pour construire les variables (les autres sont ignorés).
REQUEST_FIELDS = [
    "order_date",
    "shipping_date",
    "scheduled_days",
    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "category_name",
    "department_name",
    "quantity_total",
    "sales",
    "order_total",
    "n_items",
    "payment_type",
    "customer_segment",
]


class ModelNotLoadedError(RuntimeError):
    """Les artefacts du modèle sont absents ou illisibles."""


@dataclass
class Artefacts:
    """Modèles chargés et prêts à servir."""

    info: dict[str, Any]
    classifiers: dict[str, Any]
    regressor: Any
    explainers: dict[str, Explainer] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.info["version"])


def load_artefacts(model_dir: Path, build_explainers: bool = True) -> Artefacts:
    """Charge ``model_info.json``, les pipelines et (option) les explicateurs."""
    model_dir = Path(model_dir)
    info = read_json(model_dir / MODEL_INFO_FILE)
    if info is None:
        raise ModelNotLoadedError(f"{MODEL_INFO_FILE} absent de {model_dir}")
    try:
        classifiers = {
            v: joblib.load(model_dir / entry["model"]) for v, entry in info["variants"].items()
        }
        regressor = joblib.load(model_dir / info["regressor"]["model"])
    except (OSError, KeyError, TypeError) as exc:
        raise ModelNotLoadedError(f"Artefacts du modèle illisibles : {exc}") from exc
    artefacts = Artefacts(info=info, classifiers=classifiers, regressor=regressor)
    if build_explainers:
        for v, entry in info["variants"].items():
            background_file = model_dir / entry.get("background", f"background_{v}.parquet")
            background = pd.read_parquet(background_file)
            artefacts.explainers[v] = Explainer(classifiers[v], background)
    return artefacts


def to_frame(order: dict[str, Any]) -> pd.DataFrame:
    """Une commande (champs du schéma) → DataFrame avec les variables dérivées."""
    row = {k: order.get(k) for k in REQUEST_FIELDS}
    df = pd.DataFrame([row])
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["shipping_date"] = pd.to_datetime(df["shipping_date"])
    return add_prep_time(add_calendar_features(df))


def choose_variant(order: dict[str, Any]) -> Variant:
    """Variante B si la date d'expédition est connue, sinon A."""
    return "B" if order.get("shipping_date") is not None else "A"


def predict_order(order: dict[str, Any], artefacts: Artefacts) -> dict[str, Any]:
    """Prédit le retard d'une commande ; retourne un dictionnaire prêt pour la réponse."""
    start = time.perf_counter()
    variant = choose_variant(order)
    entry = artefacts.info["variants"][variant]
    frame = to_frame(order)
    X = frame[features_for(variant)]
    probability = float(artefacts.classifiers[variant].predict_proba(X)[:, 1][0])
    threshold = float(entry["threshold"])
    X_reg = frame[artefacts.info["regressor"]["features"]]
    delay = float(artefacts.regressor.predict(X_reg)[0])
    explainer = artefacts.explainers.get(variant)
    factors = explainer.explain(X, top_k=TOP_K_FACTORS)[0] if explainer else []
    order_total = float(order.get("order_total") or 0.0)
    return {
        "variant": variant,
        "late_probability": round(probability, 4),
        "alert": probability >= threshold,
        "threshold": threshold,
        "estimated_delay_days": round(delay, 2),
        "priority_score": round(probability * order_total, 2),
        "top_factors": factors,
        "known_features": features_for(variant),
        "model_version": artefacts.version,
        "computed_at": datetime.now(UTC),
        "computation_ms": round((time.perf_counter() - start) * 1000, 1),
        "warning": entry.get("warning"),
    }
