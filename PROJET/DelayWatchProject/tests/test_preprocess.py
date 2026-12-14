"""Tests de l'agrégation par commande, des cibles et du préprocesseur."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delaywatch.config import FEATURES_A, FEATURES_B, PREP_FEATURE
from delaywatch.data import preprocess
from delaywatch.data.features import (
    FrequencyEncoder,
    add_calendar_features,
    add_prep_time,
    build_preprocessor,
)


def _two_orders() -> pd.DataFrame:
    """Deux commandes faites à la main : la 10 a trois articles, la 20 un seul."""
    common = {
        "shipping date (DateOrders)": ["1/03/2016 10:00"] * 3 + ["2/05/2017 08:30"],
        "order date (DateOrders)": ["1/01/2016 10:00"] * 3 + ["2/01/2017 08:30"],
        "Shipping Mode": ["Second Class"] * 3 + ["Standard Class"],
        "Market": ["Europe"] * 3 + ["LATAM"],
        "Order Region": ["Western Europe"] * 3 + ["South America"],
        "Order Country": ["Francia"] * 3 + ["Brasil"],
        "Customer Segment": ["Consumer"] * 3 + ["Corporate"],
        "Type": ["DEBIT"] * 3 + ["CASH"],
        "Days for shipment (scheduled)": [2, 2, 2, 4],
        "Days for shipping (real)": [5, 5, 5, 4],
        "Late_delivery_risk": [1, 1, 1, 0],
        "Delivery Status": ["Late delivery"] * 3 + ["Shipping on time"],
    }
    return pd.DataFrame(
        {
            "Order Id": [10, 10, 10, 20],
            "Order Item Quantity": [1, 2, 3, 4],
            "Order Item Total": [100.0, 50.0, 100.0, 30.0],
            "Sales": [110.0, 60.0, 120.0, 35.0],
            # commande 10 : Cleats = 100 + 50 = 150 > Fishing = 100
            "Category Name": ["Cleats", "Cleats", "Fishing", "Golf Bags"],
            "Department Name": ["Apparel", "Apparel", "Fan Shop", "Golf"],
            **common,
        }
    )


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    return preprocess.build_targets(preprocess.aggregate_orders(preprocess.parse_dates(df)))


def test_one_row_per_order(orders_df: pd.DataFrame) -> None:
    assert orders_df["order_id"].is_unique


def test_sums_on_handmade_orders() -> None:
    orders = _aggregate(_two_orders()).set_index("order_id")
    assert orders.loc[10, "quantity_total"] == 6
    assert orders.loc[10, "order_total"] == pytest.approx(250.0)
    assert orders.loc[10, "sales"] == pytest.approx(290.0)
    assert orders.loc[10, "n_items"] == 3
    assert orders.loc[10, "category_name"] == "Cleats"
    assert orders.loc[10, "department_name"] == "Apparel"
    assert orders.loc[20, "n_items"] == 1
    assert orders.loc[20, "shipping_mode"] == "Standard Class"


def test_main_category_tie_goes_to_alphabetical_order() -> None:
    df = _two_orders()
    df.loc[1, "Order Item Total"] = 0.0  # Cleats = 100 = Fishing → Cleats (ordre alphabétique)
    df.loc[1, "Category Name"] = "Cleats"
    orders = _aggregate(df).set_index("order_id")
    assert orders.loc[10, "category_name"] == "Cleats"


def test_delay_days_and_late() -> None:
    orders = _aggregate(_two_orders()).set_index("order_id")
    assert orders.loc[10, "delay_days"] == 3
    assert orders.loc[20, "delay_days"] == 0
    assert orders.loc[10, "late"] == 1 and orders.loc[20, "late"] == 0


def test_constancy_violation_detected() -> None:
    df = _two_orders()
    df.loc[2, "Shipping Mode"] = "First Class"
    parsed = preprocess.parse_dates(df)
    assert preprocess.find_constancy_violations(parsed)["Shipping Mode"] == 1
    with pytest.raises(preprocess.ConstancyError, match="Shipping Mode"):
        preprocess.aggregate_orders(parsed)
    assert len(preprocess.aggregate_orders(parsed, strict=False)) == 2


def test_dates_use_explicit_format() -> None:
    parsed = preprocess.parse_dates(_two_orders())
    assert parsed["order date (DateOrders)"].iloc[3] == pd.Timestamp("2017-02-01 08:30")
    bad = _two_orders()
    bad.loc[0, "order date (DateOrders)"] = "2016-01-01T10:00"
    with pytest.raises(ValueError):
        preprocess.parse_dates(bad)


def test_calendar_and_prep_time() -> None:
    df = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2016-01-04 10:00"]),  # un lundi
            "shipping_date": pd.to_datetime(["2016-01-06 22:00"]),
        }
    )
    out = add_prep_time(add_calendar_features(df))
    assert out.loc[0, "order_weekday"] == 0 and out.loc[0, "order_month"] == 1
    assert out.loc[0, PREP_FEATURE] == pytest.approx(2.5)
    assert np.isnan(add_prep_time(df.drop(columns="shipping_date")).loc[0, PREP_FEATURE])


def test_frequency_encoder_fit_on_train_only() -> None:
    enc = FrequencyEncoder().fit(pd.DataFrame({"order_country": ["A", "A", "B", "C"]}))
    out = enc.transform(pd.DataFrame({"order_country": ["A", "C", "Inconnu"]}))
    assert out[:, 0].tolist() == [0.5, 0.25, 0.0]


@pytest.mark.parametrize("variant, features", [("A", FEATURES_A), ("B", FEATURES_B)])
def test_preprocessor_uses_only_variant_features(
    orders_df: pd.DataFrame, variant: str, features: list[str]
) -> None:
    pre = build_preprocessor(variant).fit(orders_df)
    assert set(pre.feature_names_in_) == set(orders_df.columns)  # colonnes vues…
    used = {c for name, _, cols in pre.transformers_ if name != "remainder" for c in cols}
    assert used == set(features)  # …mais seules les variables de la variante sont utilisées
    out = pre.transform(orders_df)
    assert out.shape[0] == len(orders_df) and not np.isnan(out).any()


def test_preprocessor_ignores_unknown_category(orders_df: pd.DataFrame) -> None:
    pre = build_preprocessor("A").fit(orders_df)
    row = orders_df.head(1).copy()
    row["category_name"] = "Catégorie jamais vue"
    row["order_country"] = "Pays jamais vu"
    assert pre.transform(row).shape[0] == 1
