"""Passage du niveau article au niveau commande.

Une ligne du CSV = un article ; la prédiction se fait par commande (``Order Id``).
Étapes : conversion des dates (format explicite) → agrégation par commande (avec contrôle
des colonnes constantes) → cibles (``late``, ``delay_days``) → variables calendaires et
délai de préparation → ``orders.parquet``.

Usage : ``python -m delaywatch.data.preprocess [--processed-dir dossier]``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from delaywatch.config import (
    COL_ORDER_DATE,
    COL_ORDER_ID,
    COL_SHIPPING_DATE,
    ORDER_LEVEL_COLUMNS,
    TARGET_CLASSIF,
    TARGET_REGRESSION,
    get_params,
)
from delaywatch.data.features import add_calendar_features, add_prep_time
from delaywatch.data.ingest import CLEAN_ITEMS_FILE

logger = logging.getLogger(__name__)

ORDERS_FILE = "orders.parquet"


class ConstancyError(ValueError):
    """Une colonne censée être constante varie au sein d'une commande."""


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les deux dates texte avec le format explicite de ``params.yaml``."""
    fmt = get_params().data.date_format
    out = df.copy()
    for col in (COL_ORDER_DATE, COL_SHIPPING_DATE):
        out[col] = pd.to_datetime(out[col], format=fmt)
    return out


def find_constancy_violations(df: pd.DataFrame) -> dict[str, int]:
    """Nombre de commandes où chaque colonne « par commande » prend plusieurs valeurs."""
    cols = [c for c in ORDER_LEVEL_COLUMNS if c in df.columns]
    nunique = df.groupby(COL_ORDER_ID)[cols].nunique(dropna=False)
    return {col: int((nunique[col] > 1).sum()) for col in cols}


def _main_category(df: pd.DataFrame) -> pd.DataFrame:
    """Catégorie (et son département) de plus forte valeur par commande ; égalité → ordre alpha."""
    by_cat = (
        df.groupby([COL_ORDER_ID, "Category Name", "Department Name"], as_index=False)[
            "Order Item Total"
        ]
        .sum()
        .sort_values(
            [COL_ORDER_ID, "Order Item Total", "Category Name"], ascending=[True, False, True]
        )
        .drop_duplicates(COL_ORDER_ID)
    )
    return by_cat.rename(
        columns={"Category Name": "category_name", "Department Name": "department_name"}
    )[[COL_ORDER_ID, "category_name", "department_name"]]


def aggregate_orders(df: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Agrège les articles en une ligne par commande.

    - sommes : quantité (``quantity_total``), valeur (``order_total``), ventes (``sales``) ;
      nombre d'articles (``n_items``) ;
    - catégorie et département principaux : ceux de plus forte valeur totale ;
    - colonnes constantes par commande (dates, mode, marché, cibles…) : première valeur,
      après vérification de leur constance (erreur si ``strict``, sinon avertissement).
    """
    violations = find_constancy_violations(df)
    n_bad = sum(violations.values())
    if n_bad:
        detail = {k: v for k, v in violations.items() if v}
        msg = f"Colonnes non constantes au sein d'une commande : {detail}"
        if strict:
            raise ConstancyError(msg)
        logger.warning(msg)
    else:
        logger.info("Constance par commande vérifiée : 0 violation.")

    grouped = df.groupby(COL_ORDER_ID, sort=True)
    constant_cols = [c for c in ORDER_LEVEL_COLUMNS if c in df.columns]
    orders = grouped[constant_cols].first().rename(columns=ORDER_LEVEL_COLUMNS)
    orders["quantity_total"] = grouped["Order Item Quantity"].sum()
    orders["order_total"] = grouped["Order Item Total"].sum()
    orders["sales"] = grouped["Sales"].sum()
    orders["n_items"] = grouped.size()
    orders = orders.reset_index().merge(_main_category(df), on=COL_ORDER_ID, how="left")
    return orders.rename(columns={COL_ORDER_ID: "order_id"})


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ``late`` (0/1, depuis ``Late_delivery_risk``) et ``delay_days`` (réel − promis)."""
    out = df.copy()
    out[TARGET_CLASSIF] = out["late_delivery_risk"].astype(int)
    out[TARGET_REGRESSION] = (out["days_real"] - out["scheduled_days"]).astype(int)
    return out


def run(processed_dir: Path | None = None) -> pd.DataFrame:
    """Lit ``clean_items.parquet``, écrit ``orders.parquet`` et le retourne."""
    params = get_params()
    processed_dir = Path(processed_dir or params.resolve(params.data.processed_dir))
    items = pd.read_parquet(processed_dir / CLEAN_ITEMS_FILE)
    orders = aggregate_orders(parse_dates(items))
    orders = add_prep_time(add_calendar_features(build_targets(orders)))
    orders = orders.sort_values("order_date").reset_index(drop=True)
    orders.to_parquet(processed_dir / ORDERS_FILE, index=False)
    logger.info(
        "Commandes : %d ; taux de retard : %.3f ; écrit : %s",
        len(orders),
        orders[TARGET_CLASSIF].mean(),
        processed_dir / ORDERS_FILE,
    )
    return orders


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Agrégation des articles par commande.")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Dossier des parquet.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    orders = run(args.processed_dir)
    print(json.dumps({"orders": len(orders), "late_rate": round(orders["late"].mean(), 4)}))


if __name__ == "__main__":
    main()
