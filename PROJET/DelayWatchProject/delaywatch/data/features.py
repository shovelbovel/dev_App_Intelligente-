"""Variables dérivées et préprocesseur scikit-learn.

Les listes de variables viennent toutes de :mod:`delaywatch.config` (``FEATURES_A``,
``FEATURES_B``…). Le préprocesseur est un ``ColumnTransformer`` destiné à être placé dans un
``Pipeline`` : tous les encodages sont donc appris sur l'entraînement seulement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from delaywatch.config import (
    FORBIDDEN_INPUT_COLUMNS,
    FREQUENCY_FEATURES,
    NUMERIC_FEATURES_A,
    ONEHOT_FEATURES,
    PREP_FEATURE,
    Variant,
    features_for,
)


def add_calendar_features(df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
    """Ajoute jour de semaine (0 = lundi), mois, trimestre et année de la commande.

    L'année sert à l'analyse et au découpage ; elle n'est pas une variable d'entrée
    (le test temporel porte sur des années absentes de l'entraînement).
    """
    out = df.copy()
    dates = pd.to_datetime(out[date_col])
    out["order_weekday"] = dates.dt.day_of_week.astype(int)
    out["order_month"] = dates.dt.month.astype(int)
    out["order_quarter"] = dates.dt.quarter.astype(int)
    out["order_year"] = dates.dt.year.astype(int)
    return out


def add_prep_time(
    df: pd.DataFrame, order_col: str = "order_date", ship_col: str = "shipping_date"
) -> pd.DataFrame:
    """Ajoute ``prep_days`` = (expédition − commande) en jours décimaux — variante B seulement.

    Valeur manquante si la date d'expédition est inconnue (variante A).
    """
    out = df.copy()
    if ship_col not in out.columns:
        out[PREP_FEATURE] = np.nan
        return out
    delta = pd.to_datetime(out[ship_col]) - pd.to_datetime(out[order_col])
    out[PREP_FEATURE] = delta.dt.total_seconds() / 86400.0
    return out


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Remplace chaque modalité par sa fréquence relative dans l'entraînement.

    Une modalité inconnue (absente de l'entraînement) vaut 0.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> FrequencyEncoder:
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.frequencies_ = {
            col: X[col].astype(str).value_counts(normalize=True).to_dict() for col in X.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        cols = [
            X[col].astype(str).map(self.frequencies_[col]).fillna(0.0).to_numpy(dtype=float)
            for col in self.feature_names_in_
        ]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray([f"{c}_freq" for c in self.feature_names_in_], dtype=object)


class LeakageError(ValueError):
    """Une colonne interdite (fuite, cible, donnée personnelle) a été fournie au modèle."""


class LeakageGuard(TransformerMixin, BaseEstimator):
    """Première étape de chaque pipeline : refuse toute colonne interdite.

    Décision (phase 2) : le pipeline **refuse** (``LeakageError``) plutôt que d'ignorer, pour
    qu'une erreur d'appel soit visible au lieu d'être silencieuse.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> LeakageGuard:
        self._check(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        return X

    @staticmethod
    def _check(X: pd.DataFrame) -> None:
        bad = sorted(set(getattr(X, "columns", [])) & FORBIDDEN_INPUT_COLUMNS)
        if bad:
            raise LeakageError(f"Colonnes interdites en entrée du modèle : {bad}")


def numeric_features(variant: Variant) -> list[str]:
    """Variables numériques d'une variante."""
    return NUMERIC_FEATURES_A + ([PREP_FEATURE] if variant == "B" else [])


def build_preprocessor(variant: Variant, scale_numeric: bool = True) -> ColumnTransformer:
    """Construit le préprocesseur d'une variante.

    - one-hot sur les catégorielles de faible cardinalité (modalités inconnues ignorées) ;
    - encodage par fréquence du pays (appris sur l'entraînement, inconnu → 0) ;
    - numériques : imputation par la médiane, puis standardisation si ``scale_numeric``
      (utile aux modèles linéaires, sans effet sur les arbres).

    Les colonnes hors ``FEATURES_A`` / ``FEATURES_B`` sont ignorées (``remainder="drop"``).
    """
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    expected = set(features_for(variant))
    transformer = ColumnTransformer(
        transformers=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ONEHOT_FEATURES,
            ),
            ("freq", FrequencyEncoder(), FREQUENCY_FEATURES),
            ("num", Pipeline(numeric_steps), numeric_features(variant)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    used = set(ONEHOT_FEATURES) | set(FREQUENCY_FEATURES) | set(numeric_features(variant))
    assert used == expected, "Préprocesseur incohérent avec FEATURES_A / FEATURES_B"
    return transformer
