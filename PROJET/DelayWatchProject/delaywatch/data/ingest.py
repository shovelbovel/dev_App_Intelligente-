"""Ingestion du CSV brut DataCo.

Étapes : lecture (latin-1) et contrôle des 53 colonnes → suppression des données personnelles
et de la géographie fine → retrait des commandes annulées → ``clean_items.parquet``.
Rien n'est écrit sur disque avant la suppression des colonnes personnelles.

Usage : ``python -m delaywatch.data.ingest [--raw-path chemin.csv] [--processed-dir dossier]``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from delaywatch.config import (
    CANCELLED_DELIVERY_STATUS,
    CANCELLED_ORDER_STATUS,
    COL_DELIVERY_STATUS,
    COL_ORDER_ID,
    COL_ORDER_STATUS,
    DROPPED_AT_INGESTION,
    RAW_COLUMNS,
    get_params,
)

logger = logging.getLogger(__name__)

CLEAN_ITEMS_FILE = "clean_items.parquet"
INGEST_REPORT_FILE = "ingest_report.json"


class MissingColumnsError(ValueError):
    """Le CSV brut ne contient pas toutes les colonnes attendues."""


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Lit le CSV brut (encodage de ``params.yaml``) et vérifie les 53 colonnes attendues."""
    params = get_params()
    path = Path(path) if path is not None else params.resolve(params.data.raw_path)
    df = pd.read_csv(path, encoding=params.data.encoding, low_memory=False)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise MissingColumnsError(
            f"{len(missing)} colonne(s) attendue(s) absente(s) de {path.name} : {missing}"
        )
    logger.info("CSV brut lu : %d lignes × %d colonnes (%s)", len(df), df.shape[1], path.name)
    return df


def drop_personal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les colonnes personnelles et de géographie fine, puis vérifie leur absence."""
    out = df.drop(columns=[c for c in DROPPED_AT_INGESTION if c in df.columns])
    remaining = [c for c in DROPPED_AT_INGESTION if c in out.columns]
    assert not remaining, f"Colonnes personnelles encore présentes : {remaining}"
    logger.info("Colonnes personnelles supprimées : %d", df.shape[1] - out.shape[1])
    return out


def cancelled_mask(df: pd.DataFrame) -> pd.Series:
    """Lignes d'une commande annulée ou suspectée de fraude (étude §4.2)."""
    return df[COL_DELIVERY_STATUS].isin(CANCELLED_DELIVERY_STATUS) | df[COL_ORDER_STATUS].isin(
        CANCELLED_ORDER_STATUS
    )


def filter_cancelled(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les commandes annulées : sans livraison, leur étiquette de retard n'a pas de sens.

    Une commande est retirée entièrement dès qu'une de ses lignes est annulée.
    """
    cancelled_orders = df.loc[cancelled_mask(df), COL_ORDER_ID].unique()
    out = df[~df[COL_ORDER_ID].isin(cancelled_orders)].copy()
    logger.info(
        "Commandes annulées retirées : %d commandes (%d lignes)",
        len(cancelled_orders),
        len(df) - len(out),
    )
    return out


def run(raw_path: Path | None = None, processed_dir: Path | None = None) -> dict:
    """Exécute l'ingestion complète et retourne le rapport (aussi écrit en JSON)."""
    params = get_params()
    processed_dir = Path(processed_dir or params.resolve(params.data.processed_dir))
    raw = load_raw(raw_path)
    clean = drop_personal_columns(raw)
    n_orders_before = int(clean[COL_ORDER_ID].nunique())
    clean = filter_cancelled(clean)
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(processed_dir / CLEAN_ITEMS_FILE, index=False)
    report = {
        "rows_raw": int(len(raw)),
        "columns_raw": int(raw.shape[1]),
        "columns_dropped_personal": int(raw.shape[1] - clean.shape[1]),
        "orders_raw": n_orders_before,
        "rows_clean": int(len(clean)),
        "orders_clean": int(clean[COL_ORDER_ID].nunique()),
        "orders_cancelled_removed": n_orders_before - int(clean[COL_ORDER_ID].nunique()),
        "rows_cancelled_removed": int(len(raw) - len(clean)),
    }
    (processed_dir / INGEST_REPORT_FILE).write_text(json.dumps(report, indent=2), "utf-8")
    logger.info("Écrit : %s", processed_dir / CLEAN_ITEMS_FILE)
    return report


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Ingestion du CSV DataCo.")
    parser.add_argument("--raw-path", type=Path, default=None, help="CSV brut (défaut : params).")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Dossier de sortie.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    print(json.dumps(run(args.raw_path, args.processed_dir), indent=2))


if __name__ == "__main__":
    main()
