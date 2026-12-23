"""Tests des libellés français partagés (``delaywatch/labels.py``).

L'interface Streamlit et la commande ``delaywatch-predict`` ne montrent jamais un nom
technique : chaque champ de ``PredictRequest``, chaque variable des modèles (variantes A et B,
noms des facteurs explicatifs) et chaque action de l'API a un libellé français.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, get_args

import pytest

from delaywatch.api.schemas import Action, PredictRequest
from delaywatch.config import FEATURES_A, FEATURES_B
from delaywatch.labels import (
    ACTION_LABELS,
    FIELD_LABELS,
    LEAK_WARNING_FALLBACK,
    action_label,
    field_label,
)

REQUEST_FIELDS = list(PredictRequest.model_fields)
ACTIONS = list(get_args(Action))


# ---------------------------------------------------------------------------
# Couverture des tables
# ---------------------------------------------------------------------------


def test_every_request_field_has_a_label() -> None:
    assert [f for f in REQUEST_FIELDS if f not in FIELD_LABELS] == []


@pytest.mark.parametrize("features", [FEATURES_A, FEATURES_B], ids=["A", "B"])
def test_every_model_feature_has_a_label(features: list[str]) -> None:
    assert [f for f in features if f not in FIELD_LABELS] == []


def test_every_action_has_a_label() -> None:
    assert ACTIONS, "aucune action lue dans schemas.Action"
    assert set(ACTION_LABELS) == set(ACTIONS)


@pytest.mark.parametrize("table", [FIELD_LABELS, ACTION_LABELS], ids=["champs", "actions"])
def test_labels_are_readable_and_distinct(table: dict[str, str]) -> None:
    for name, label in table.items():
        assert isinstance(label, str) and label == label.strip() and label, name
        assert label != name and "_" not in label, f"{name} : nom technique affiché"
        assert label[0].isupper(), f"{name} : libellé sans majuscule initiale"
    assert len(set(table.values())) == len(table), "deux noms partagent le même libellé"


def test_leak_warning_fallback_mentions_the_leak() -> None:
    assert "Variante B" in LEAK_WARNING_FALLBACK
    assert "fuite" in LEAK_WARNING_FALLBACK


# ---------------------------------------------------------------------------
# Fonctions de libellé et valeurs de repli
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FIELD_LABELS))
def test_field_label_known(name: str) -> None:
    assert field_label(name) == FIELD_LABELS[name]


@pytest.mark.parametrize("action", ACTIONS)
def test_action_label_known(action: str) -> None:
    assert action_label(action) == ACTION_LABELS[action]


@pytest.mark.parametrize("function", [field_label, action_label], ids=["champ", "action"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [("nom_inconnu", "nom_inconnu"), (42, "42"), (None, "—"), ("", "—")],
    ids=["inconnu", "non-texte", "none", "vide"],
)
def test_label_fallbacks(function: Callable[..., str], value: Any, expected: str) -> None:
    """Nom inconnu → nom brut ; valeur absente → tiret (jamais d'erreur ni de « None »)."""
    assert function(value) == expected


@pytest.mark.parametrize("function", [field_label, action_label], ids=["champ", "action"])
@pytest.mark.parametrize("value", [None, ""], ids=["none", "vide"])
def test_label_custom_missing(function: Callable[..., str], value: Any) -> None:
    assert function(value, missing="Aucune décision") == "Aucune décision"
    # Le repli personnalisé ne s'applique qu'aux valeurs absentes
    assert function("market", missing="Aucune décision") != "Aucune décision"
