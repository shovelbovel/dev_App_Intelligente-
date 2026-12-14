"""Entraînement du régresseur du retard en jours (``delay_days`` = réel − promis).

Échelle de complexité : régression linéaire → XGBoost, avec les variables de la variante A
(la variante B n'est pas utilisée en régression : son délai de préparation contient la
cible, cf. ADR 001). Choix sur la MAE de **validation** ; le test n'est pas lu ici.

Sorties : ``models/regressor_A.joblib``, ``models/candidates_regressor/``,
``models/regressor_info.json``.

Usage : ``python -m delaywatch.models.train_regressor``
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from delaywatch.config import TARGET_REGRESSION, features_for, get_params
from delaywatch.data.features import LeakageGuard, build_preprocessor
from delaywatch.data.split import load_split
from delaywatch.models.baselines import MeanDelayByModeBaseline
from delaywatch.tracking import (
    REGRESSOR_INFO_FILE,
    file_md5,
    log_artifacts,
    log_metrics,
    models_dir,
    start_run,
    write_json,
)

logger = logging.getLogger(__name__)

FAMILY_ORDER = ("linear", "xgboost")
REGRESSOR_VARIANT = "A"
CANDIDATES_DIR = "candidates_regressor"


def make_regressor(family: str, params: dict[str, Any], seed: int) -> Any:
    """Instancie le régresseur d'une famille."""
    if family == "linear":
        return LinearRegression(**params)
    if family == "xgboost":
        return XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **params)
    raise ValueError(f"Famille de régresseur inconnue : {family}")


def make_pipeline(family: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Pipeline complet : garde anti-fuite → préprocesseur (variante A) → régresseur."""
    return Pipeline(
        [
            ("guard", LeakageGuard()),
            ("pre", build_preprocessor(REGRESSOR_VARIANT, scale_numeric=family == "linear")),
            ("model", make_regressor(family, params, seed)),
        ]
    )


def regression_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """MAE et biais moyen (jours)."""
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 4),
        "bias": round(float(np.mean(np.asarray(pred) - np.asarray(y))), 4),
    }


def train_regressor(
    train: pd.DataFrame, val: pd.DataFrame, grid: dict[str, list[dict]] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Essaie les configurations ; retourne le meilleur pipeline (MAE de validation)."""
    params = get_params()
    grid = grid or params.model.regressor_grid()
    seed = params.seed if seed is None else seed
    features = features_for(REGRESSOR_VARIANT)
    X_tr, y_tr = train[features], train[TARGET_REGRESSION].to_numpy(float)
    X_val, y_val = val[features], val[TARGET_REGRESSION].to_numpy(float)
    candidates, per_family = [], {}
    for family in [f for f in FAMILY_ORDER if f in grid]:
        for cfg in grid[family]:
            start = time.perf_counter()
            pipe = make_pipeline(family, cfg, seed).fit(X_tr, y_tr)
            entry = {
                "family": family,
                "params": cfg,
                "metrics_val": regression_scores(y_val, pipe.predict(X_val)),
                "fit_seconds": round(time.perf_counter() - start, 2),
            }
            candidates.append(entry)
            logger.info("Régression | %s %s → val %s", family, cfg, entry["metrics_val"])
            current = per_family.get(family)
            if current is None or entry["metrics_val"]["mae"] < current[1]["metrics_val"]["mae"]:
                per_family[family] = (pipe, entry)
    best_family = min(per_family, key=lambda f: per_family[f][1]["metrics_val"]["mae"])
    baseline = MeanDelayByModeBaseline().fit(train, y_tr)
    return {
        "best": per_family[best_family][0],
        "best_entry": per_family[best_family][1],
        "per_family": per_family,
        "candidates": candidates,
        "baseline_val": regression_scores(y_val, baseline.predict(val)),
    }


def run(
    processed_dir: Path | None = None, out_dir: Path | None = None, track: bool = True
) -> dict[str, Any]:
    """Entraîne le régresseur et écrit ``regressor_info.json``."""
    params = get_params()
    out_dir = Path(out_dir or models_dir())
    (out_dir / CANDIDATES_DIR).mkdir(parents=True, exist_ok=True)
    train, val = load_split("train", processed_dir), load_split("val", processed_dir)
    train_file = (
        Path(processed_dir or params.resolve(params.data.processed_dir)) / "train.parquet"
    )
    result = train_regressor(train, val)
    best = result["best_entry"]
    model_file = out_dir / f"regressor_{REGRESSOR_VARIANT}.joblib"
    joblib.dump(result["best"], model_file)
    background_file = out_dir / f"background_regressor_{REGRESSOR_VARIANT}.parquet"
    X_bg = train[features_for(REGRESSOR_VARIANT)]
    X_bg.sample(min(200, len(X_bg)), random_state=params.seed).to_parquet(
        background_file, index=False
    )
    family_files = {}
    for family, (pipe, _entry) in result["per_family"].items():
        path = out_dir / CANDIDATES_DIR / f"regressor_{REGRESSOR_VARIANT}_{family}.joblib"
        joblib.dump(pipe, path)
        family_files[family] = f"{CANDIDATES_DIR}/{path.name}"
    info = {
        "data_md5": file_md5(train_file),
        "model": model_file.name,
        "file": model_file.name,
        "background": background_file.name,
        "family": best["family"],
        "params": best["params"],
        "metrics_val": best["metrics_val"],
        "features": features_for(REGRESSOR_VARIANT),
        "best_per_family": {
            f: {**e, "file": family_files[f]} for f, (_p, e) in result["per_family"].items()
        },
        "candidates": result["candidates"],
        "baseline_val": {"mean_delay_by_mode": result["baseline_val"]},
    }
    write_json(out_dir / REGRESSOR_INFO_FILE, info)
    if track:
        with start_run("regressor_A", {"family": best["family"], "params": best["params"],
                                       "seed": params.seed}, data_path=train_file):
            log_metrics(best["metrics_val"], prefix="val")
            log_metrics(result["baseline_val"], prefix="baseline_val")
            log_artifacts([model_file])
    return info


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraînement du régresseur du retard.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="Sans suivi MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    info = run(args.processed_dir, args.models_dir, track=not args.no_mlflow)
    print(json.dumps({"family": info["family"], **info["metrics_val"],
                      "baseline": info["baseline_val"]}, indent=2))


if __name__ == "__main__":
    main()
