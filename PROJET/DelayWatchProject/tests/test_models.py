"""Tests des modèles : entraînement sur l'échantillon, seuils, garde anti-fuite, évaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delaywatch.config import FEATURES_A, TARGET_CLASSIF
from delaywatch.data.features import LeakageError
from delaywatch.data.split import temporal_split
from delaywatch.models import clustering, evaluate, train_classifier, train_regressor
from delaywatch.models.explain import Explainer, explain_one
from delaywatch.models.threshold import choose_threshold

SMALL_GRID = {
    "logreg": [{"alpha": 1.0}],
    "xgboost": [{"n_estimators": 20, "max_depth": 3}],
}


@pytest.fixture(scope="module")
def splits(orders_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return temporal_split(orders_df)


def test_pipeline_probabilities_in_unit_interval(splits) -> None:
    train, val, _ = splits
    result = train_classifier.train_variant("A", train, val, grid=SMALL_GRID, seed=42)
    proba = result["best"].predict_proba(val[FEATURES_A])[:, 1]
    assert proba.shape == (len(val),)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert {c["family"] for c in result["candidates"]} == {"logreg", "xgboost"}


def test_training_is_reproducible(splits) -> None:
    train, val, _ = splits
    grid = {"xgboost": [{"n_estimators": 20, "max_depth": 3, "subsample": 0.8}]}
    p1 = train_classifier.train_variant("A", train, val, grid=grid, seed=42)["best"]
    p2 = train_classifier.train_variant("A", train, val, grid=grid, seed=42)["best"]
    assert np.allclose(
        p1.predict_proba(val[FEATURES_A]), p2.predict_proba(val[FEATURES_A])
    )


def test_threshold_in_open_interval(splits) -> None:
    train, val, _ = splits
    entry = train_classifier.train_variant("A", train, val, grid=SMALL_GRID, seed=42)
    for key in ("threshold", "threshold_reference"):
        assert 0.0 < entry["best_entry"][key] < 1.0


def test_min_precision_strategy() -> None:
    # meilleur F1 : 7 premières (6 retards + 1 à l'heure, précision 0,86) ;
    # précision ≥ 0,95 : seulement les 2 premières
    y = np.array([1, 1, 0, 1, 1, 1, 1, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.3, 0.2])
    t_f1 = choose_threshold(y, proba, "max_f1_on_val")
    t_prec = choose_threshold(y, proba, "max_f1_min_precision", min_precision=0.95)
    assert t_prec > t_f1  # la contrainte de précision relève le seuil
    pred = proba >= t_prec
    assert y[pred].mean() >= 0.95
    with pytest.raises(ValueError):
        choose_threshold(y, proba, "inconnue")
    with pytest.raises(ValueError):
        choose_threshold(y, proba, "max_f1_min_precision")


def test_pipeline_refuses_leakage_columns(splits) -> None:
    train, val, _ = splits
    pipe = train_classifier.train_variant("A", train, val, grid=SMALL_GRID, seed=42)["best"]
    for col in ("days_real", "late", "Days for shipping (real)", "Customer Email"):
        X = val[FEATURES_A].copy()
        X[col] = 1
        with pytest.raises(LeakageError, match=col.replace("(", r"\(").replace(")", r"\)")):
            pipe.predict_proba(X)
    with pytest.raises(LeakageError):
        train_classifier.make_pipeline("A", "logreg", {}, 42).fit(
            train[FEATURES_A + [TARGET_CLASSIF]], train[TARGET_CLASSIF]
        )


def test_explain_one_returns_top_factors(splits) -> None:
    train, val, _ = splits
    for grid in ({"logreg": [{"alpha": 1.0}]}, {"xgboost": [{"n_estimators": 20}]},
                 {"random_forest": [{"n_estimators": 10, "max_depth": 4}]}):
        pipe = train_classifier.train_variant("A", train, val, grid=grid, seed=42)["best"]
        explainer = Explainer(pipe, train[FEATURES_A])
        factors = explain_one(pipe, val[FEATURES_A].head(1), top_k=3, explainer=explainer)
        assert len(factors) == 3
        assert all(f["feature"] in FEATURES_A for f in factors)
        assert set(factors[0]) == {"feature", "value", "contribution"}
        contribs = [abs(f["contribution"]) for f in factors]
        assert contribs == sorted(contribs, reverse=True)


def test_full_training_and_evaluation(prepared_project) -> None:
    info = train_classifier.run(["A", "B"], track=False)
    assert set(info["variants"]) == {"A", "B"}
    assert "warning" in info["variants"]["B"]
    reg = train_regressor.run(track=False)
    assert reg["metrics_val"]["mae"] >= 0
    out = evaluate.run(track=False)
    metrics, acceptance = out["metrics"], out["acceptance"]
    for variant in ("A", "B"):
        m = metrics[f"variant_{variant}"]
        assert {"chosen", "threshold", "models", "per_market", "global_importance"} <= set(m)
        chosen = m["models"][m["chosen"]]["operational"]
        assert {"f1", "precision", "recall", "roc_auc", "confusion", "cost"} <= set(chosen)
        assert {"majority", "rate_mode_market"} <= set(m["models"])
    assert "prep_time_rule" in metrics["variant_B"]["models"]
    assert set(acceptance["criteria"]) == {
        "variant_a_f1_min", "variant_a_gain_vs_baseline", "regression_mae", "variant_b_f1_min"
    }
    assert all(isinstance(c["passed"], bool) for c in acceptance["criteria"].values())
    assert acceptance["criteria"]["variant_b_f1_min"]["valid"] is False
    reports = prepared_project.root / "reports"
    assert (reports / "acceptance.json").exists() and (reports / "metrics.json").exists()
    assert (reports / "figures" / "confusion_matrices.png").exists()


def test_clustering_chooses_k_in_range(prepared_project) -> None:
    info = clustering.run()
    assert 2 <= info["k"] <= 8
    assert info["silhouette_by_k"]
    assert (prepared_project.root / "reports" / "segments.csv").exists()
