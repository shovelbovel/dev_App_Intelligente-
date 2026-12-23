"""Entraînement des classifieurs de retard (variantes A et B).

Échelle de complexité (étude §3.1) : régression logistique → forêt aléatoire → XGBoost,
chacun dans un ``Pipeline`` complet (garde anti-fuite → préprocesseur → modèle). Les
configurations essayées viennent de ``params.yaml`` (``model.classifier_candidates``).
Chaque configuration est apprise sur l'entraînement et jugée sur la **validation** :
seuil opérationnel choisi sur la validation (meilleur F1 à précision ≥ ``min_precision``),
puis F1 (classe retard) à ce seuil. Le seuil de référence de l'étude (meilleur F1 sans
contrainte) est aussi enregistré pour les critères d'acceptation. Le test n'est pas lu ici.

Sorties : ``models/classifier_{A,B}.joblib`` (meilleur modèle),
``models/candidates_classifier/`` (meilleur de chaque famille, pour l'évaluation),
``models/background_{A,B}.parquet`` (échantillon pour les explications),
``models/classifier_info.json``, courbes de seuil dans ``reports/figures/``,
``models/reference_stats.json`` (statistiques de référence de la surveillance, phase 5).

Usage : ``python -m delaywatch.models.train_classifier --variant A|B|all``
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from delaywatch.config import TARGET_CLASSIF, Variant, features_for, get_params
from delaywatch.data.features import LeakageGuard, build_preprocessor
from delaywatch.data.split import load_split
from delaywatch.drift import write_reference_stats
from delaywatch.models.baselines import (
    MajorityBaseline,
    PrepTimeRuleBaseline,
    RateByModeMarketBaseline,
)
from delaywatch.models.threshold import (
    plot_threshold_curve,
    threshold_curve,
    thresholds_from_params,
)
from delaywatch.tracking import (
    CLASSIFIER_INFO_FILE,
    file_md5,
    log_artifacts,
    log_metrics,
    models_dir,
    read_json,
    reports_dir,
    start_run,
    write_json,
)

logger = logging.getLogger(__name__)

FAMILY_ORDER = ("logreg", "random_forest", "xgboost")
BACKGROUND_ROWS = 200
CANDIDATES_DIR = "candidates_classifier"
B_LEAKAGE_WARNING = (
    "Fuite de la cible : sur DataCo, le délai de préparation (expédition − commande) est égal "
    "au délai de livraison réel sur 97,42 % des lignes. Les scores de la variante B sont "
    "surestimés et ne mesurent pas un vrai gain d'information (cf. ADR 001)."
)


def make_classifier(family: str, params: dict[str, Any], seed: int) -> Any:
    """Instancie le modèle d'une famille avec ses hyper-paramètres."""
    if family == "logreg":
        return LogisticRegression(max_iter=2000, random_state=seed, **params)
    if family == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if family == "xgboost":
        return XGBClassifier(
            random_state=seed, n_jobs=-1, tree_method="hist", eval_metric="logloss", **params
        )
    raise ValueError(f"Famille de modèle inconnue : {family}")


def make_pipeline(variant: Variant, family: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Pipeline complet : garde anti-fuite → préprocesseur → modèle."""
    return Pipeline(
        [
            ("guard", LeakageGuard()),
            ("pre", build_preprocessor(variant, scale_numeric=family == "logreg")),
            ("model", make_classifier(family, params, seed)),
        ]
    )


def split_xy(df: pd.DataFrame, variant: Variant) -> tuple[pd.DataFrame, np.ndarray]:
    """Variables de la variante (et seulement elles) et cible ``late``."""
    return df[features_for(variant)].copy(), df[TARGET_CLASSIF].to_numpy(dtype=int)


def classification_scores(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """F1, précision, rappel (classe retard) au seuil, ROC-AUC et taux d'alerte."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    auc = roc_auc_score(y, proba) if len(np.unique(proba)) > 1 and len(np.unique(y)) > 1 else 0.5
    return {
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(auc), 4),
        "alert_rate": round(float(pred.mean()), 4),
    }


def baselines_on_validation(
    variant: Variant, train: pd.DataFrame, val: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    """Baselines apprises sur l'entraînement, évaluées sur la validation."""
    y_train, y_val = train[TARGET_CLASSIF].to_numpy(int), val[TARGET_CLASSIF].to_numpy(int)
    out: dict[str, dict[str, Any]] = {}
    majority = MajorityBaseline().fit(train, y_train)
    majority_scores = classification_scores(y_val, majority.predict(val).astype(float), 0.5)
    out["majority"] = {
        "threshold": None,
        "metrics_val": majority_scores,
        "threshold_reference": None,
        "metrics_val_reference": majority_scores,
    }
    rate = RateByModeMarketBaseline().fit(train, y_train)
    proba = rate.predict_proba(val)[:, 1]
    t_op, t_ref = thresholds_from_params(y_val, proba)
    out["rate_mode_market"] = {
        "threshold": t_op,
        "metrics_val": classification_scores(y_val, proba, t_op),
        "threshold_reference": t_ref,
        "metrics_val_reference": classification_scores(y_val, proba, t_ref),
    }
    out["rate_mode_market_t050"] = {
        "threshold": 0.5,
        "metrics_val": classification_scores(y_val, proba, 0.5),
    }
    if variant == "B":
        rule = PrepTimeRuleBaseline().fit(train)
        out["prep_time_rule"] = {
            "threshold": rule.threshold_days_,
            "metrics_val": classification_scores(y_val, rule.predict_proba(val)[:, 1], 0.5),
        }
    return out


def train_variant(
    variant: Variant,
    train: pd.DataFrame,
    val: pd.DataFrame,
    grid: dict[str, list[dict]] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Essaie toutes les configurations ; retourne le meilleur pipeline et le détail.

    Clés du résultat : ``best`` (pipeline), ``best_entry``, ``per_family`` (meilleur
    pipeline par famille), ``candidates`` (toutes les configurations), ``curve`` (courbe de
    seuil du meilleur sur la validation).
    """
    params = get_params()
    grid = grid or params.model.classifier_grid()
    seed = params.seed if seed is None else seed
    X_tr, y_tr = split_xy(train, variant)
    X_val, y_val = split_xy(val, variant)

    candidates: list[dict[str, Any]] = []
    per_family: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
    for family in [f for f in FAMILY_ORDER if f in grid]:
        for cfg in grid[family]:
            start = time.perf_counter()
            pipe = make_pipeline(variant, family, cfg, seed).fit(X_tr, y_tr)
            proba = pipe.predict_proba(X_val)[:, 1]
            threshold, threshold_ref = thresholds_from_params(y_val, proba)
            entry = {
                "family": family,
                "params": cfg,
                "threshold": threshold,
                "metrics_val": classification_scores(y_val, proba, threshold),
                "threshold_reference": threshold_ref,
                "metrics_val_reference": classification_scores(y_val, proba, threshold_ref),
                "fit_seconds": round(time.perf_counter() - start, 2),
            }
            candidates.append(entry)
            logger.info("Variante %s | %s %s → val %s", variant, family, cfg, entry["metrics_val"])
            best_f1 = per_family.get(family, (None, {"metrics_val": {"f1": -1.0}}))[1]
            if entry["metrics_val"]["f1"] > best_f1["metrics_val"]["f1"]:
                per_family[family] = (pipe, entry)

    best_family = max(per_family, key=lambda f: per_family[f][1]["metrics_val"]["f1"])
    best_pipe, best_entry = per_family[best_family]
    proba_best = best_pipe.predict_proba(X_val)[:, 1]
    return {
        "best": best_pipe,
        "best_entry": best_entry,
        "per_family": per_family,
        "candidates": candidates,
        "curve": threshold_curve(y_val, proba_best),
    }


def run(
    variants: list[Variant],
    processed_dir: Path | None = None,
    out_dir: Path | None = None,
    track: bool = True,
) -> dict[str, Any]:
    """Entraîne les variantes demandées et met à jour ``classifier_info.json``."""
    params = get_params()
    out_dir = Path(out_dir or models_dir())
    figures = reports_dir() / "figures"
    (out_dir / CANDIDATES_DIR).mkdir(parents=True, exist_ok=True)
    train, val = load_split("train", processed_dir), load_split("val", processed_dir)
    train_file = (
        Path(processed_dir or params.resolve(params.data.processed_dir)) / "train.parquet"
    )
    data_md5 = file_md5(train_file)

    info = read_json(out_dir / CLASSIFIER_INFO_FILE, default={"variants": {}})
    if info.get("data_md5") != data_md5:
        info = {"variants": {}}  # données changées : les anciennes fiches ne valent plus
    info["data_md5"] = data_md5

    model_a, threshold_a = None, None  # variante A : alertes de référence de la surveillance
    for variant in variants:
        result = train_variant(variant, train, val)
        best = result["best_entry"]
        if variant == "A":
            model_a, threshold_a = result["best"], best["threshold"]
        model_file = out_dir / f"classifier_{variant}.joblib"
        joblib.dump(result["best"], model_file)
        # Échantillon de référence (variables seules) pour les explications de l'API
        background_file = out_dir / f"background_{variant}.parquet"
        X_bg = split_xy(train, variant)[0]
        X_bg.sample(min(BACKGROUND_ROWS, len(X_bg)), random_state=params.seed).to_parquet(
            background_file, index=False
        )
        family_files = {}
        for family, (pipe, _entry) in result["per_family"].items():
            path = out_dir / CANDIDATES_DIR / f"classifier_{variant}_{family}.joblib"
            joblib.dump(pipe, path)
            family_files[family] = f"{CANDIDATES_DIR}/{path.name}"
        curve_png = plot_threshold_curve(
            result["curve"],
            best["threshold"],
            figures / f"threshold_curve_{variant}.png",
            f"Variante {variant} — {best['family']} : choix du seuil (validation)",
        )
        entry = {
            "model": model_file.name,
            "background": background_file.name,
            "family": best["family"],
            "params": best["params"],
            "threshold": best["threshold"],
            "metrics_val": best["metrics_val"],
            "threshold_strategy": params.threshold.strategy,
            "threshold_reference": best["threshold_reference"],
            "metrics_val_reference": best["metrics_val_reference"],
            "features": features_for(variant),
            "best_per_family": {
                f: {**e, "file": family_files[f]} for f, (_p, e) in result["per_family"].items()
            },
            "candidates": result["candidates"],
            "baselines_val": baselines_on_validation(variant, train, val),
        }
        if variant == "B":
            entry["warning"] = B_LEAKAGE_WARNING
        info["variants"][variant] = entry
        logger.info("Variante %s : retenu %s, seuil %.2f, val %s", variant, best["family"],
                    best["threshold"], best["metrics_val"])

        if track:
            with start_run(f"classifier_{variant}", {"variant": variant, "family": best["family"],
                                                     "params": best["params"], "seed": params.seed,
                                                     "threshold": best["threshold"]},
                           data_path=train_file):
                log_metrics(best["metrics_val"], prefix="val")
                log_metrics({k: v["metrics_val"] for k, v in entry["baselines_val"].items()},
                            prefix="baseline_val")
                log_artifacts([model_file, curve_png])

    write_json(out_dir / CLASSIFIER_INFO_FILE, info)
    write_reference_stats(out_dir, train, val, data_md5, model_a, threshold_a)
    return info


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraînement des classifieurs A et B.")
    parser.add_argument("--variant", choices=["A", "B", "all"], default="all")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="Sans suivi MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    variants: list[Variant] = ["A", "B"] if args.variant == "all" else [args.variant]
    info = run(variants, args.processed_dir, args.models_dir, track=not args.no_mlflow)
    summary = {
        v: {"family": e["family"], "threshold": e["threshold"], **e["metrics_val"]}
        for v, e in info["variants"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
