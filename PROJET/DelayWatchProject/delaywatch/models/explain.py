"""Explication des prédictions (étude §3 : justifier un surclassement payant).

- modèles à arbres (XGBoost, forêt) : valeurs SHAP par ``shap.TreeExplainer`` ;
- modèles linéaires (logistique, linéaire) : contribution exacte ``coef × (x − moyenne)``
  dans l'espace transformé (équivalent SHAP d'un modèle linéaire).

Les contributions des colonnes transformées (une par modalité en one-hot) sont regroupées
par variable d'origine. Unité : log-odds pour la logistique et XGBoost (classification),
probabilité pour la forêt, jours pour la régression.

L'explicateur est construit **une fois** (au démarrage de l'API) puis réutilisé.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

MAX_BACKGROUND = 200


def feature_groups(pre: ColumnTransformer) -> list[str]:
    """Variable d'origine de chaque colonne en sortie du préprocesseur (même ordre)."""
    groups: list[str] = []
    for name, transformer, cols in pre.transformers_:
        if name == "remainder":
            continue
        if name == "onehot":
            for col, cats in zip(cols, transformer.categories_, strict=True):
                groups.extend([col] * len(cats))
        else:
            groups.extend(cols)
    return groups


def _python(value: Any) -> Any:
    """Convertit une valeur numpy/pandas en type Python sérialisable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value


class Explainer:
    """Explicateur réutilisable pour un pipeline ``guard → pre → model``."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame) -> None:
        self.pipeline = pipeline
        self.model = pipeline.steps[-1][1]
        self.transform = pipeline[:-1]
        pre = pipeline.named_steps["pre"]
        self.groups = feature_groups(pre)
        self.features = list(dict.fromkeys(self.groups))
        bg = self.transform.transform(background.head(MAX_BACKGROUND))
        self.kind = "linear" if hasattr(self.model, "coef_") else "tree"
        if self.kind == "linear":
            self.coef = np.ravel(self.model.coef_)
            self.background_mean = bg.mean(axis=0)
        else:
            import shap

            self.tree_explainer = shap.TreeExplainer(self.model)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Contributions par variable d'origine (une ligne par commande)."""
        Z = self.transform.transform(X)
        if self.kind == "linear":
            values = (Z - self.background_mean) * self.coef
        else:
            values = self.tree_explainer.shap_values(Z)
            if isinstance(values, list):  # anciennes versions : une matrice par classe
                values = values[-1]
            values = np.asarray(values)
            if values.ndim == 3:  # (n, colonnes, classes) : classe « retard »
                values = values[:, :, -1]
        per_column = pd.DataFrame(values, columns=range(values.shape[1]))
        grouped = per_column.T.groupby(np.array(self.groups)).sum().T
        return grouped[self.features]

    def explain(self, X: pd.DataFrame, top_k: int = 3) -> list[list[dict[str, Any]]]:
        """Pour chaque ligne : les ``top_k`` variables de plus forte contribution absolue."""
        contrib = self.contributions(X)
        out = []
        for i in range(len(X)):
            row = contrib.iloc[i]
            order = row.abs().sort_values(ascending=False).index[:top_k]
            out.append(
                [
                    {
                        "feature": f,
                        "value": _python(X.iloc[i][f]),
                        "contribution": round(float(row[f]), 4),
                    }
                    for f in order
                ]
            )
        return out

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Importance globale : moyenne des contributions absolues, triée."""
        return self.contributions(X).abs().mean().sort_values(ascending=False)


def explain_one(
    pipeline: Pipeline,
    X_row: pd.DataFrame,
    top_k: int = 3,
    explainer: Explainer | None = None,
    background: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Top facteurs d'une commande : ``[{"feature", "value", "contribution"}, …]``.

    Passer un ``explainer`` déjà construit (cas de l'API) ; sinon ``background`` est requis.
    """
    if explainer is None:
        if background is None:
            raise ValueError("background est requis si aucun explainer n'est fourni.")
        explainer = Explainer(pipeline, background)
    return explainer.explain(X_row.head(1), top_k=top_k)[0]
