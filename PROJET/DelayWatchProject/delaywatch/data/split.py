"""Découpage temporel des commandes (étude §5).

Entraînement ≤ ``train_end`` ; validation entre ``val_start`` et ``val_end`` ;
test ≥ ``test_start`` (dates de ``params.yaml``, sur la date de commande, journées incluses).
Pas de découpage aléatoire : il cacherait la dérive dans le temps.

Usage : ``python -m delaywatch.data.split [--processed-dir dossier]``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from delaywatch.config import TARGET_CLASSIF, TARGET_REGRESSION, SplitParams, get_params
from delaywatch.data.preprocess import ORDERS_FILE

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")
SPLIT_REPORT_FILE = "split_report.json"
ONE_DAY = pd.Timedelta(days=1)


def split_labels(dates: pd.Series, split: SplitParams | None = None) -> pd.Series:
    """Étiquette chaque date avec ``train``, ``val`` ou ``test`` ; erreur si une date tombe
    dans un trou entre deux périodes."""
    split = split or get_params().split
    dates = pd.to_datetime(dates)
    train = dates < pd.Timestamp(split.train_end) + ONE_DAY
    val = (dates >= pd.Timestamp(split.val_start)) & (dates < pd.Timestamp(split.val_end) + ONE_DAY)
    test = dates >= pd.Timestamp(split.test_start)
    labels = pd.Series(pd.NA, index=dates.index, dtype="object")
    labels[train] = "train"
    labels[val] = "val"
    labels[test] = "test"
    unassigned = int(labels.isna().sum())
    if unassigned:
        raise ValueError(f"{unassigned} commande(s) hors de toute période de découpage.")
    if int(train.astype(int).add(val.astype(int)).add(test.astype(int)).max()) > 1:
        raise ValueError("Périodes de découpage qui se chevauchent.")
    return labels


def temporal_split(
    df: pd.DataFrame, date_col: str = "order_date", split: SplitParams | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retourne (train, val, test) selon la date de commande."""
    labels = split_labels(df[date_col], split)
    parts = tuple(df[labels == name].reset_index(drop=True) for name in SPLIT_NAMES)
    return parts  # type: ignore[return-value]


def describe_split(parts: dict[str, pd.DataFrame], date_col: str = "order_date") -> dict:
    """Taille, période et taux de retard de chaque partie."""
    report: dict[str, dict] = {}
    for name, part in parts.items():
        entry: dict = {"n_orders": int(len(part))}
        if len(part):
            entry.update(
                date_min=str(part[date_col].min()),
                date_max=str(part[date_col].max()),
                late_rate=round(float(part[TARGET_CLASSIF].mean()), 4),
                mean_delay_days=round(float(part[TARGET_REGRESSION].mean()), 4),
            )
        report[name] = entry
    return report


def load_split(name: str, processed_dir: Path | None = None) -> pd.DataFrame:
    """Charge une partie (``train``, ``val`` ou ``test``) écrite par :func:`run`."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"Partie inconnue : {name}")
    params = get_params()
    processed_dir = Path(processed_dir or params.resolve(params.data.processed_dir))
    return pd.read_parquet(processed_dir / f"{name}.parquet")


def run(processed_dir: Path | None = None) -> dict:
    """Lit ``orders.parquet`` et écrit ``train/val/test.parquet`` + ``split_report.json``."""
    params = get_params()
    processed_dir = Path(processed_dir or params.resolve(params.data.processed_dir))
    orders = pd.read_parquet(processed_dir / ORDERS_FILE)
    parts = dict(zip(SPLIT_NAMES, temporal_split(orders), strict=True))
    for name, part in parts.items():
        part.to_parquet(processed_dir / f"{name}.parquet", index=False)
    report = {"split": params.split.model_dump(), "parts": describe_split(parts)}
    (processed_dir / SPLIT_REPORT_FILE).write_text(json.dumps(report, indent=2), "utf-8")
    for name, entry in report["parts"].items():
        logger.info("%s : %s", name, entry)
    return report


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Découpage temporel des commandes.")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Dossier des parquet.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    print(json.dumps(run(args.processed_dir), indent=2))


if __name__ == "__main__":
    main()
