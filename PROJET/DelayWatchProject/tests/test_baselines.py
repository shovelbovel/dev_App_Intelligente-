"""Tests des baselines sur de petits jeux dont la réponse est connue."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delaywatch.models.baselines import (
    MajorityBaseline,
    MeanDelayByModeBaseline,
    PrepTimeRuleBaseline,
    RateByModeMarketBaseline,
)


@pytest.fixture()
def toy() -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.DataFrame(
        {
            "shipping_mode": ["First Class"] * 4 + ["Standard Class"] * 4,
            "market": ["Europe", "Europe", "LATAM", "LATAM", "Europe", "Europe", "Europe", "USCA"],
        }
    )
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    return X, y


def test_majority_predicts_all_late(toy) -> None:
    X, y = toy
    model = MajorityBaseline().fit(X, y)
    assert model.predict(X).tolist() == [1] * len(X)  # 4/8 = 0,5 → retard majoritaire
    assert np.allclose(model.predict_proba(X)[:, 1], 0.5)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1.0)


def test_majority_follows_training_class() -> None:
    model = MajorityBaseline().fit(pd.DataFrame({"a": [0, 0, 0]}), [0, 0, 1])
    assert model.predict(pd.DataFrame({"a": [0, 0]})).tolist() == [0, 0]


def test_rate_by_mode_market_known_rates(toy) -> None:
    X, y = toy
    model = RateByModeMarketBaseline().fit(X, y)
    assert model.rate_for("First Class", "Europe") == pytest.approx(1.0)
    assert model.rate_for("First Class", "LATAM") == pytest.approx(0.5)
    assert model.rate_for("Standard Class", "Europe") == pytest.approx(1 / 3)
    proba = model.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert model.predict(X.head(2)).tolist() == [1, 1]


def test_rate_by_mode_market_fallbacks(toy) -> None:
    X, y = toy
    model = RateByModeMarketBaseline().fit(X, y)
    # couple inconnu → taux du mode
    assert model.rate_for("First Class", "Africa") == pytest.approx(0.75)
    # mode inconnu → taux global
    assert model.rate_for("Same Day", "Africa") == pytest.approx(0.5)
    # couple trop rare (min_count) → taux du mode
    rare = RateByModeMarketBaseline(min_count=2).fit(X, y)
    assert rare.rate_for("Standard Class", "USCA") == pytest.approx(0.25)


def test_rate_threshold_changes_alerts(toy) -> None:
    X, y = toy
    strict = RateByModeMarketBaseline(threshold=0.9).fit(X, y)
    assert strict.predict(X).tolist() == [1, 1, 0, 0, 0, 0, 0, 0]


def test_mean_delay_by_mode() -> None:
    X = pd.DataFrame({"shipping_mode": ["A", "A", "B"]})
    model = MeanDelayByModeBaseline().fit(X, [1.0, 3.0, -1.0])
    pred = model.predict(pd.DataFrame({"shipping_mode": ["A", "B", "Inconnu"]}))
    assert pred.tolist() == pytest.approx([2.0, -1.0, 1.0])


def test_prep_time_rule() -> None:
    X = pd.DataFrame({"prep_days": [0.5, 2.0, 2.01, 5.0]})
    model = PrepTimeRuleBaseline().fit(X)
    assert model.threshold_days_ == 2.0  # valeur de params.yaml
    assert model.predict(X).tolist() == [0, 0, 1, 1]
    assert PrepTimeRuleBaseline(prep_days_threshold=0.1).fit(X).predict(X).tolist() == [1] * 4


def test_prep_time_rule_requires_prep_days() -> None:
    with pytest.raises(ValueError, match="prep_days"):
        PrepTimeRuleBaseline().fit(pd.DataFrame({"x": [1]}))
