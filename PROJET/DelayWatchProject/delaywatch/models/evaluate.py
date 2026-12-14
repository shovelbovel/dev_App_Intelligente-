"""Évaluation **unique** sur le test temporel (étude §5).

Pour chaque variante : toutes les baselines et le meilleur modèle de chaque famille, au
seuil opérationnel (précision ≥ ``min_precision`` sur la validation) et au seuil de référence
de l'étude (meilleur F1 sur la validation). Métriques : F1, précision, rappel (classe
retard), ROC-AUC, matrice de confusion, coûts (retards manqués / fausses alertes), et
analyse par marché (biais, étude §8 Q8). Régression : MAE du modèle et de la baseline.

Les critères d'acceptation de ``params.yaml`` sont vérifiés tels que définis dans l'étude
(seuil de référence) ; les valeurs au seuil opérationnel sont données à côté. Un critère
non atteint est rapporté tel quel.

Sorties : ``reports/metrics.json``, ``reports/acceptance.json``, ``reports/figures/*.png``,
``reports/importance_*.csv``.

Usage : ``python -m delaywatch.models.evaluate``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve  # noqa: E402

from delaywatch.config import (  # noqa: E402
    TARGET_CLASSIF,
    TARGET_REGRESSION,
    features_for,
    get_params,
)
from delaywatch.data.split import load_split  # noqa: E402
from delaywatch.models.baselines import (  # noqa: E402
    MajorityBaseline,
    MeanDelayByModeBaseline,
    PrepTimeRuleBaseline,
    RateByModeMarketBaseline,
)
from delaywatch.models.explain import Explainer  # noqa: E402
from delaywatch.models.train_classifier import classification_scores  # noqa: E402
from delaywatch.models.train_regressor import regression_scores  # noqa: E402
from delaywatch.tracking import (  # noqa: E402
    CLASSIFIER_INFO_FILE,
    REGRESSOR_INFO_FILE,
    log_artifacts,
    log_metrics,
    models_dir,
    read_json,
    reports_dir,
    start_run,
    write_json,
)

logger = logging.getLogger(__name__)

METRICS_FILE = "metrics.json"
ACCEPTANCE_FILE = "acceptance.json"
IMPORTANCE_ROWS = 2000


def full_scores(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """Scores + exactitude, matrice de confusion et coûts au seuil donné."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        **classification_scores(y, proba, threshold),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "threshold": threshold,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost": {"retards_manques": int(fn), "fausses_alertes": int(fp)},
    }


def per_market(test: pd.DataFrame, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """F1, taux d'alerte et taux de retard réel par marché."""
    out = {}
    for market, idx in test.groupby("market").groups.items():
        rows = test.index.get_indexer(idx)
        y = test[TARGET_CLASSIF].to_numpy(int)[rows]
        s = classification_scores(y, proba[rows], threshold)
        out[str(market)] = {
            "n": int(len(rows)),
            "real_late_rate": round(float(y.mean()), 4),
            "alert_rate": s["alert_rate"],
            "f1": s["f1"],
            "precision": s["precision"],
            "recall": s["recall"],
        }
    return out


def evaluate_variant(
    variant: str, train: pd.DataFrame, test: pd.DataFrame, info: dict[str, Any], mdir: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Évalue baselines et modèles d'une variante ; retourne (métriques, probabilités)."""
    y_tr = train[TARGET_CLASSIF].to_numpy(int)
    y = test[TARGET_CLASSIF].to_numpy(int)
    base_val = info["baselines_val"]
    rows: dict[str, Any] = {}
    probas: dict[str, np.ndarray] = {}

    majority = MajorityBaseline().fit(train, y_tr)
    probas["majority"] = majority.predict(test).astype(float)
    rows["majority"] = {"operational": full_scores(y, probas["majority"], 0.5)}
    rate = RateByModeMarketBaseline().fit(train, y_tr)
    probas["rate_mode_market"] = rate.predict_proba(test)[:, 1]
    rm = base_val["rate_mode_market"]
    rows["rate_mode_market"] = {
        "operational": full_scores(y, probas["rate_mode_market"], rm["threshold"]),
        "reference": full_scores(y, probas["rate_mode_market"], rm["threshold_reference"]),
    }
    rows["rate_mode_market_t050"] = {
        "operational": full_scores(y, probas["rate_mode_market"], 0.5)
    }
    if variant == "B":
        rule = PrepTimeRuleBaseline().fit(train)
        probas["prep_time_rule"] = rule.predict_proba(test)[:, 1]
        rows["prep_time_rule"] = {"operational": full_scores(y, probas["prep_time_rule"], 0.5)}

    X_test = test[features_for(variant)]  # type: ignore[arg-type]
    for family, entry in info["best_per_family"].items():
        pipe = joblib.load(mdir / entry["file"])
        probas[family] = pipe.predict_proba(X_test)[:, 1]
        rows[family] = {
            "operational": full_scores(y, probas[family], entry["threshold"]),
            "reference": full_scores(y, probas[family], entry["threshold_reference"]),
        }
    chosen = info["family"]
    result = {
        "chosen": chosen,
        "threshold": info["threshold"],
        "threshold_reference": info["threshold_reference"],
        "n_test": int(len(test)),
        "real_late_rate": round(float(y.mean()), 4),
        "models": rows,
        "per_market": {
            chosen: per_market(test, probas[chosen], info["threshold"]),
            "rate_mode_market": per_market(test, probas["rate_mode_market"], rm["threshold"]),
        },
    }
    if "warning" in info:
        result["warning"] = info["warning"]
    return result, probas


def evaluate_regression(
    train: pd.DataFrame, test: pd.DataFrame, info: dict[str, Any], mdir: Path
) -> dict[str, Any]:
    """MAE de la baseline et du meilleur modèle de chaque famille ; MAE par marché."""
    y = test[TARGET_REGRESSION].to_numpy(float)
    baseline = MeanDelayByModeBaseline().fit(train, train[TARGET_REGRESSION])
    rows = {"mean_delay_by_mode": regression_scores(y, baseline.predict(test))}
    X_test = test[info["features"]]
    preds = {}
    for family, entry in info["best_per_family"].items():
        pipe = joblib.load(mdir / entry["file"])
        preds[family] = pipe.predict(X_test)
        rows[family] = regression_scores(y, preds[family])
    chosen = info["family"]
    by_market = {}
    for market, idx in test.groupby("market").groups.items():
        r = test.index.get_indexer(idx)
        by_market[str(market)] = {
            "n": int(len(r)),
            "mae": regression_scores(y[r], preds[chosen][r])["mae"],
        }
    return {"chosen": chosen, "n_test": int(len(test)), "models": rows, "per_market": by_market}


def check_acceptance(metrics: dict[str, Any]) -> dict[str, Any]:
    """Vérifie les critères de ``params.yaml`` (définition de l'étude : seuil de référence)."""
    acc = get_params().acceptance
    a, b, reg = metrics["variant_A"], metrics["variant_B"], metrics["regression"]
    f1 = lambda v, name, kind: v["models"][name][kind]["f1"]  # noqa: E731
    a_ref, a_op = f1(a, a["chosen"], "reference"), f1(a, a["chosen"], "operational")
    base_ref = f1(a, "rate_mode_market", "reference")
    base_op = f1(a, "rate_mode_market", "operational")
    b_ref, b_op = f1(b, b["chosen"], "reference"), f1(b, b["chosen"], "operational")
    mae = reg["models"][reg["chosen"]]["mae"]
    mae_base = reg["models"]["mean_delay_by_mode"]["mae"]
    criteria = {
        "variant_a_f1_min": {
            "description": f"Variante A : F1(retard) ≥ {acc.f1_variant_a_min} sur le test",
            "value": a_ref,
            "value_operational_threshold": a_op,
            "target": acc.f1_variant_a_min,
            "passed": a_ref >= acc.f1_variant_a_min,
        },
        "variant_a_gain_vs_baseline": {
            "description": (
                f"Variante A : F1 supérieur d'au moins +{acc.f1_variant_a_gain_vs_baseline} à la "
                "baseline « taux historique mode × marché »"
            ),
            "value": round(a_ref - base_ref, 4),
            "value_operational_threshold": round(a_op - base_op, 4),
            "baseline_f1": base_ref,
            "target": acc.f1_variant_a_gain_vs_baseline,
            "passed": round(a_ref - base_ref, 4) >= acc.f1_variant_a_gain_vs_baseline,
        },
        "regression_mae": {
            "description": (
                f"Régression : MAE ≤ {acc.mae_regression_max_days} jour et inférieure à la "
                "baseline « moyenne par mode »"
            ),
            "value": mae,
            "baseline_mae": mae_base,
            "target": acc.mae_regression_max_days,
            "passed": mae <= acc.mae_regression_max_days and mae < mae_base,
        },
        "variant_b_f1_min": {
            "description": (
                f"Variante B : F1(retard) ≥ {acc.f1_variant_b_min} sur le test et supérieur "
                "à la variante A"
            ),
            "value": b_ref,
            "value_operational_threshold": b_op,
            "variant_a_f1": a_ref,
            "target": acc.f1_variant_b_min,
            "passed": b_ref >= acc.f1_variant_b_min and b_ref > a_ref,
            "valid": False,
            "note": "Résultat non significatif : fuite de la cible dans la variante B (ADR 001).",
        },
    }
    return {
        "definition": "Critères de l'étude, évalués au seuil de référence (meilleur F1 sur la "
        "validation) ; valeurs au seuil opérationnel données à titre d'information.",
        "criteria": criteria,
        "all_passed": all(c["passed"] for c in criteria.values()),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

LABELS = {
    "majority": "Baseline « tout en retard »",
    "rate_mode_market": "Baseline taux mode × marché",
    "prep_time_rule": "Règle préparation > 2 j",
    "logreg": "Régression logistique",
    "random_forest": "Forêt aléatoire",
    "xgboost": "XGBoost",
}


def plot_confusions(metrics: dict[str, Any], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, variant in zip(axes, ("A", "B"), strict=True):
        m = metrics[f"variant_{variant}"]
        c = m["models"][m["chosen"]]["operational"]["confusion"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v}", ha="center", va="center",
                    color="white" if v > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pas d'alerte", "Alerte"])
        ax.set_yticks([0, 1], ["À l'heure", "En retard"])
        ax.set_title(f"Variante {variant} — {LABELS[m['chosen']]}\nseuil {m['threshold']:.2f}")
    fig.suptitle("Matrices de confusion sur le test (seuil opérationnel)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_roc(
    y: dict[str, np.ndarray], probas: dict[str, dict[str, np.ndarray]], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, variant in zip(axes, ("A", "B"), strict=True):
        for name, p in probas[variant].items():
            if name == "majority":
                continue
            fpr, tpr, _ = roc_curve(y[variant], p)
            ax.plot(fpr, tpr, label=LABELS.get(name, name))
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
        ax.set_title(f"Courbes ROC — variante {variant} (test)")
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_market(metrics: dict[str, Any], path: Path) -> Path:
    rows = []
    for variant in ("A", "B"):
        m = metrics[f"variant_{variant}"]
        for market, s in m["per_market"][m["chosen"]].items():
            rows.append({"market": market, "série": f"Variante {variant}", "f1": s["f1"]})
    for market, s in metrics["variant_A"]["per_market"]["rate_mode_market"].items():
        rows.append({"market": market, "série": "Baseline mode × marché", "f1": s["f1"]})
    table = pd.DataFrame(rows).pivot(index="market", columns="série", values="f1")
    ax = table.plot.bar(figsize=(9, 4), rot=0)
    ax.set_ylabel("F1 (classe retard)")
    ax.set_ylim(0, 1)
    ax.set_title("F1 par marché sur le test (seuil opérationnel)")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=110)
    plt.close(ax.figure)
    return path


def plot_importance(importance: pd.Series, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Contribution absolue moyenne")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------


def run(
    processed_dir: Path | None = None,
    mdir: Path | None = None,
    rdir: Path | None = None,
    track: bool = True,
) -> dict[str, Any]:
    """Évalue tout sur le test, écrit métriques, critères et figures."""
    mdir = Path(mdir or models_dir())
    rdir = Path(rdir or reports_dir())
    figures = rdir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    train, test = load_split("train", processed_dir), load_split("test", processed_dir)
    cls_info = read_json(mdir / CLASSIFIER_INFO_FILE)
    reg_info = read_json(mdir / REGRESSOR_INFO_FILE)
    if cls_info is None or reg_info is None:
        raise FileNotFoundError("Fiches d'entraînement absentes : lancer l'entraînement.")

    metrics: dict[str, Any] = {"data_md5": cls_info["data_md5"]}
    probas: dict[str, dict[str, np.ndarray]] = {}
    y = {}
    paths: list[Path] = []
    for variant in ("A", "B"):
        info = cls_info["variants"][variant]
        metrics[f"variant_{variant}"], probas[variant] = evaluate_variant(
            variant, train, test, info, mdir
        )
        y[variant] = test[TARGET_CLASSIF].to_numpy(int)
        pipe = joblib.load(mdir / info["model"])
        explainer = Explainer(pipe, train[features_for(variant)])  # type: ignore[arg-type]
        sample = test[features_for(variant)].sample(  # type: ignore[arg-type]
            min(IMPORTANCE_ROWS, len(test)), random_state=get_params().seed
        )
        importance = explainer.global_importance(sample)
        importance.rename("importance").to_csv(rdir / f"importance_{variant}.csv")
        metrics[f"variant_{variant}"]["global_importance"] = importance.round(4).to_dict()
        paths.append(plot_importance(
            importance, f"Importance des variables — variante {variant} ({info['family']})",
            figures / f"importance_{variant}.png",
        ))
    metrics["regression"] = evaluate_regression(train, test, reg_info, mdir)
    acceptance = check_acceptance(metrics)

    paths += [
        plot_confusions(metrics, figures / "confusion_matrices.png"),
        plot_roc(y, probas, figures / "roc_curves.png"),
        plot_market(metrics, figures / "f1_by_market.png"),
    ]
    write_json(rdir / METRICS_FILE, metrics)
    write_json(rdir / ACCEPTANCE_FILE, acceptance)
    if track:
        with start_run("evaluate_test", {"n_test": len(test)}):
            for variant in ("A", "B"):
                m = metrics[f"variant_{variant}"]
                log_metrics(
                    {k: v for k, v in m["models"][m["chosen"]]["operational"].items()
                     if isinstance(v, int | float)},
                    prefix=f"test_{variant}",
                )
            log_metrics(metrics["regression"]["models"], prefix="test_reg")
            log_artifacts([rdir / METRICS_FILE, rdir / ACCEPTANCE_FILE, *paths])
    return {"metrics": metrics, "acceptance": acceptance}


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Évaluation unique sur le test temporel.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="Sans suivi MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    out = run(args.processed_dir, args.models_dir, args.reports_dir, track=not args.no_mlflow)
    summary = {k: {"value": c["value"], "passed": c["passed"]}
               for k, c in out["acceptance"]["criteria"].items()}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
