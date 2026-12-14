"""Choix du seuil d'alerte sur la **validation uniquement** (étude §3 et §5).

Stratégies (grille 0,01 … 0,99 ; en cas d'égalité le seuil le plus bas est retenu, car un
retard manqué coûte plus qu'une fausse alerte, étude §2) :

- ``max_f1_on_val`` : meilleur F1 (classe retard). Définition de l'étude, utilisée comme
  **référence** pour les critères d'acceptation. Sur DataCo (≈ 57 % de retards), elle
  aboutit à alerter presque toutes les commandes (phase 2) ;
- ``max_f1_min_precision`` : meilleur F1 parmi les seuils dont la précision atteint
  ``min_precision`` — seuil **opérationnel** de l'API (décision du groupe, ADR 004). Si aucun
  seuil n'atteint la précision demandée, repli sur le seuil de meilleure précision.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def threshold_curve(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """F1, précision et rappel (classe retard) pour chaque seuil de la grille."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    rows = []
    for t in THRESHOLD_GRID:
        pred = (proba >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "f1": f1_score(y_true, pred, zero_division=0),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    strategy: str = "max_f1_on_val",
    min_precision: float | None = None,
) -> float:
    """Retourne le seuil choisi sur la validation (toujours dans ]0, 1[)."""
    curve = threshold_curve(y_true, proba)
    if strategy == "max_f1_on_val":
        eligible = curve
    elif strategy == "max_f1_min_precision":
        if min_precision is None:
            raise ValueError("min_precision est requis pour la stratégie max_f1_min_precision.")
        eligible = curve[curve["precision"] >= min_precision]
        if eligible.empty:
            best_precision = curve["precision"].max()
            eligible = curve[curve["precision"] == best_precision]
    else:
        raise ValueError(f"Stratégie de seuil inconnue : {strategy}")
    best = eligible.loc[eligible["f1"].idxmax()]  # première occurrence = seuil le plus bas
    return float(best["threshold"])


def thresholds_from_params(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """(seuil opérationnel, seuil de référence) selon ``params.yaml``."""
    from delaywatch.config import get_params

    cfg = get_params().threshold
    operational = choose_threshold(y_true, proba, cfg.strategy, cfg.min_precision)
    reference = choose_threshold(y_true, proba, cfg.reference_strategy, cfg.min_precision)
    return operational, reference


def plot_threshold_curve(curve: pd.DataFrame, threshold: float, path: Path, title: str) -> Path:
    """Enregistre la courbe F1 / précision / rappel en fonction du seuil."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, label in [("f1", "F1"), ("precision", "Précision"), ("recall", "Rappel")]:
        ax.plot(curve["threshold"], curve[col], label=label)
    ax.axvline(threshold, color="grey", ls="--", lw=1, label=f"Seuil choisi = {threshold:.2f}")
    ax.set_xlabel("Seuil sur la probabilité de retard")
    ax.set_ylabel("Score (classe retard, validation)")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
