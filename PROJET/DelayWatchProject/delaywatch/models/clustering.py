"""Segmentation non supervisée des flux (étude §3 : « segmenter les flux »).

K-means sur les couples marché × mode d'expédition, décrits par leur taux de retard, leur
retard moyen (jours) et leur volume (log). Calculé sur l'**entraînement**. Le nombre de
groupes k est choisi dans ``clustering.k_range`` par le score de silhouette.

Sorties : ``reports/segments.csv``, ``reports/figures/segments.png``.

Usage : ``python -m delaywatch.models.clustering``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from delaywatch.config import TARGET_CLASSIF, TARGET_REGRESSION, get_params  # noqa: E402
from delaywatch.data.split import load_split  # noqa: E402
from delaywatch.tracking import reports_dir, write_json  # noqa: E402

logger = logging.getLogger(__name__)

SEGMENT_FEATURES = ["late_rate", "mean_delay", "log_volume"]


def segment_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par couple (marché, mode) : taux de retard, retard moyen, volume."""
    seg = (
        orders.groupby(["market", "shipping_mode"])
        .agg(
            late_rate=(TARGET_CLASSIF, "mean"),
            mean_delay=(TARGET_REGRESSION, "mean"),
            volume=(TARGET_CLASSIF, "size"),
        )
        .reset_index()
    )
    seg["log_volume"] = np.log1p(seg["volume"])
    return seg


def cluster_segments(seg: pd.DataFrame, seed: int | None = None) -> tuple[pd.DataFrame, dict]:
    """K-means avec k choisi par silhouette ; retourne (segments, scores par k)."""
    params = get_params()
    seed = params.seed if seed is None else seed
    X = StandardScaler().fit_transform(seg[SEGMENT_FEATURES])
    k_min, k_max = params.clustering.k_range
    k_max = min(k_max, len(seg) - 1)
    scores: dict[int, float] = {}
    labels: dict[int, np.ndarray] = {}
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        if len(set(km.labels_)) < 2:
            continue
        scores[k] = round(float(silhouette_score(X, km.labels_)), 4)
        labels[k] = km.labels_
    best_k = max(scores, key=scores.get)  # type: ignore[arg-type]
    out = seg.copy()
    out["cluster"] = labels[best_k]
    return out, {"k": best_k, "silhouette_by_k": scores}


def plot_segments(seg: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(seg["mean_delay"], seg["late_rate"], s=seg["volume"] / seg["volume"].max()
                    * 600 + 30, c=seg["cluster"], cmap="tab10", alpha=0.75)
    for _, r in seg.iterrows():
        ax.annotate(f"{r['market']} · {r['shipping_mode']}", (r["mean_delay"], r["late_rate"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("Retard moyen (jours)")
    ax.set_ylabel("Taux de retard")
    ax.set_title("Segments marché × mode (K-means, entraînement ; taille = volume)")
    fig.colorbar(sc, ax=ax, label="Groupe")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def run(processed_dir: Path | None = None, rdir: Path | None = None) -> dict[str, Any]:
    """Calcule les segments sur l'entraînement et écrit tableau, scores et figure."""
    rdir = Path(rdir or reports_dir())
    (rdir / "figures").mkdir(parents=True, exist_ok=True)
    seg, info = cluster_segments(segment_table(load_split("train", processed_dir)))
    seg.round(4).to_csv(rdir / "segments.csv", index=False)
    plot_segments(seg, rdir / "figures" / "segments.png")
    summary = (
        seg.groupby("cluster")
        .agg(n_segments=("market", "size"), late_rate=("late_rate", "mean"),
             mean_delay=("mean_delay", "mean"), modes=("shipping_mode", lambda s: sorted(set(s))))
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    info["clusters"] = summary
    write_json(rdir / "segments.json", info)
    return info


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Segmentation K-means marché × mode.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    print(json.dumps(run(args.processed_dir, args.reports_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
