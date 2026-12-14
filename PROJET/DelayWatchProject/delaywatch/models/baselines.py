"""Baselines à battre (étude §3.1 et §5), avec l'interface scikit-learn.

- :class:`MajorityBaseline` : « tout en retard » (classe majoritaire) ;
- :class:`RateByModeMarketBaseline` : taux historique de retard par mode × marché
  (repli : taux du mode, puis taux global) — baseline métier de la variante A ;
- :class:`MeanDelayByModeBaseline` : retard moyen par mode (régression) ;
- :class:`PrepTimeRuleBaseline` : « préparation > 2 jours → retard » (variante B).

Toutes s'entraînent sur l'entraînement seulement et lisent les colonnes au niveau commande.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from delaywatch.config import PREP_FEATURE, get_params


def _proba_matrix(p_late: np.ndarray) -> np.ndarray:
    """Colonnes [P(à l'heure), P(retard)], comme ``predict_proba`` de scikit-learn."""
    p_late = np.clip(np.asarray(p_late, dtype=float), 0.0, 1.0)
    return np.column_stack([1.0 - p_late, p_late])


class _BinaryBaseline(ClassifierMixin, BaseEstimator):
    """Base commune : ``predict`` = probabilité de retard ≥ ``threshold``."""

    threshold: float = 0.5

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # pragma: no cover - abstraite
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


class MajorityBaseline(_BinaryBaseline):
    """Prédit toujours la classe majoritaire de l'entraînement (« tout en retard » sur DataCo).

    La probabilité renvoyée est le taux de retard de l'entraînement (constante).
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MajorityBaseline:
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.late_rate_ = float(y.mean())
        self.majority_ = int(self.late_rate_ >= 0.5)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _proba_matrix(np.full(len(X), self.late_rate_))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.majority_, dtype=int)


class RateByModeMarketBaseline(_BinaryBaseline):
    """Taux historique de retard par (mode, marché), appris sur l'entraînement.

    Repli pour un couple absent (ou de moins de ``min_count`` commandes) : taux du mode,
    puis taux global. Alerte si le taux ≥ ``threshold`` (0,5 par défaut, ou seuil choisi
    sur la validation).
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_count: int = 1,
        mode_col: str = "shipping_mode",
        market_col: str = "market",
    ) -> None:
        self.threshold = threshold
        self.min_count = min_count
        self.mode_col = mode_col
        self.market_col = market_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RateByModeMarketBaseline:
        df = pd.DataFrame(
            {"mode": X[self.mode_col].to_numpy(), "market": X[self.market_col].to_numpy(),
             "y": np.asarray(y, dtype=int)}
        )
        self.classes_ = np.array([0, 1])
        self.global_rate_ = float(df["y"].mean())
        self.mode_rates_ = df.groupby("mode")["y"].mean().to_dict()
        pairs = df.groupby(["mode", "market"])["y"].agg(["mean", "size"])
        pairs = pairs[pairs["size"] >= self.min_count]
        self.pair_rates_ = {k: float(v) for k, v in pairs["mean"].items()}
        return self

    def rate_for(self, mode: str, market: str) -> float:
        """Taux appris pour un couple, avec repli mode puis global."""
        if (mode, market) in self.pair_rates_:
            return self.pair_rates_[(mode, market)]
        return float(self.mode_rates_.get(mode, self.global_rate_))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rates = [
            self.rate_for(m, k)
            for m, k in zip(X[self.mode_col], X[self.market_col], strict=True)
        ]
        return _proba_matrix(np.array(rates))


class MeanDelayByModeBaseline(RegressorMixin, BaseEstimator):
    """Retard moyen (jours) par mode d'expédition ; repli : moyenne globale."""

    def __init__(self, mode_col: str = "shipping_mode") -> None:
        self.mode_col = mode_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MeanDelayByModeBaseline:
        df = pd.DataFrame({"mode": X[self.mode_col].to_numpy(), "y": np.asarray(y, float)})
        self.global_mean_ = float(df["y"].mean())
        self.mode_means_ = df.groupby("mode")["y"].mean().to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.mode_means_.get(m, self.global_mean_) for m in X[self.mode_col]], dtype=float
        )


class PrepTimeRuleBaseline(_BinaryBaseline):
    """Règle de la variante B : retard si ``prep_days`` > seuil (2 jours par défaut, params).

    Aucun apprentissage : ``fit`` ne fait que vérifier la présence de la colonne.
    """

    def __init__(self, prep_days_threshold: float | None = None) -> None:
        self.prep_days_threshold = prep_days_threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> PrepTimeRuleBaseline:
        if PREP_FEATURE not in X.columns:
            raise ValueError(f"Colonne {PREP_FEATURE} absente : règle de la variante B seulement.")
        self.classes_ = np.array([0, 1])
        self.threshold_days_ = float(
            get_params().baseline_b.prep_days_threshold
            if self.prep_days_threshold is None
            else self.prep_days_threshold
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _proba_matrix(X[PREP_FEATURE].to_numpy(dtype=float) > self.threshold_days_)
