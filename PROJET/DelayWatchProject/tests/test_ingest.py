"""Tests de l'ingestion : données personnelles, annulations, colonnes, encodage latin-1."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from delaywatch.config import COL_ORDER_ID, DROPPED_AT_INGESTION, PERSONAL_COLUMNS
from delaywatch.data import ingest
from delaywatch.data.sample import write_sample


def test_personal_columns_removed(raw_sample_df: pd.DataFrame) -> None:
    out = ingest.drop_personal_columns(raw_sample_df)
    assert not set(PERSONAL_COLUMNS) & set(out.columns)
    assert not set(DROPPED_AT_INGESTION) & set(out.columns)
    assert len(out) == len(raw_sample_df)


def test_cancelled_and_fraud_removed(raw_sample_df: pd.DataFrame) -> None:
    assert ingest.cancelled_mask(raw_sample_df).any(), "l'échantillon doit contenir des annulées"
    out = ingest.filter_cancelled(raw_sample_df)
    assert not out["Delivery Status"].eq("Shipping canceled").any()
    assert not out["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"]).any()
    kept = set(out[COL_ORDER_ID])
    cancelled = set(raw_sample_df.loc[ingest.cancelled_mask(raw_sample_df), COL_ORDER_ID])
    assert not kept & cancelled


def test_whole_order_removed_if_one_item_cancelled() -> None:
    df = pd.DataFrame(
        {
            COL_ORDER_ID: [1, 1, 2],
            "Delivery Status": ["Shipping canceled", "Late delivery", "Late delivery"],
            "Order Status": ["COMPLETE", "COMPLETE", "COMPLETE"],
        }
    )
    assert ingest.filter_cancelled(df)[COL_ORDER_ID].tolist() == [2]


def test_missing_columns_error(tmp_project, raw_sample_df: pd.DataFrame) -> None:
    path = tmp_project.raw_dir / "broken.csv"
    raw_sample_df.drop(columns=["Market", "Order Id"]).to_csv(path, index=False)
    with pytest.raises(ingest.MissingColumnsError) as exc:
        ingest.load_raw(path)
    assert "Market" in str(exc.value) and "Order Id" in str(exc.value)


def test_latin1_read(tmp_project, raw_sample_df: pd.DataFrame) -> None:
    df = raw_sample_df.copy()
    df.loc[0, "Order Country"] = "Lyon, Rhône"
    path = tmp_project.raw_dir / "accents.csv"
    df.to_csv(path, index=False, encoding="latin-1")
    with pytest.raises(UnicodeDecodeError):
        path.read_text(encoding="utf-8")
    assert ingest.load_raw(path).loc[0, "Order Country"] == "Lyon, Rhône"


def test_run_writes_clean_items_without_personal_data(tmp_project) -> None:
    raw = write_sample(tmp_project.raw_dir / "sample.csv", n_orders=200, seed=1)
    report = ingest.run(raw, tmp_project.processed_dir)
    clean = pd.read_parquet(tmp_project.processed_dir / ingest.CLEAN_ITEMS_FILE)
    assert not set(DROPPED_AT_INGESTION) & set(clean.columns)
    assert report["orders_clean"] + report["orders_cancelled_removed"] == report["orders_raw"]
    saved = json.loads((tmp_project.processed_dir / ingest.INGEST_REPORT_FILE).read_text("utf-8"))
    assert saved == report


@pytest.mark.needs_data
def test_real_csv_structure() -> None:
    """Sur le vrai CSV : 53 colonnes, encodage latin-1, catégories attendues."""
    raw = ingest.load_raw()
    assert raw.shape[1] == 53
    modes = {"Standard Class", "Second Class", "First Class", "Same Day"}
    assert set(raw["Shipping Mode"]) == modes
    assert set(raw["Market"]) == {"Africa", "Europe", "LATAM", "Pacific Asia", "USCA"}
    assert set(raw["Type"]) == {"DEBIT", "TRANSFER", "CASH", "PAYMENT"}
    assert set(raw["Customer Segment"]) == {"Consumer", "Corporate", "Home Office"}
