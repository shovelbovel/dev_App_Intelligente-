"""Tests du découpage temporel."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from delaywatch.config import SplitParams, get_params
from delaywatch.data import split as split_mod
from delaywatch.data.ingest import run as run_ingest
from delaywatch.data.preprocess import run as run_preprocess
from delaywatch.data.sample import write_sample


def test_no_overlap_and_order(orders_df: pd.DataFrame) -> None:
    train, val, test = split_mod.temporal_split(orders_df)
    assert len(train) and len(val) and len(test)
    assert train["order_date"].max() < val["order_date"].min()
    assert val["order_date"].max() < test["order_date"].min()
    ids = [set(p["order_id"]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(orders_df)
    assert set().union(*ids) == set(orders_df["order_id"])


def test_boundaries_come_from_params(orders_df: pd.DataFrame) -> None:
    split = get_params().split
    train, val, test = split_mod.temporal_split(orders_df)
    assert train["order_date"].max() < pd.Timestamp(split.val_start)
    assert val["order_date"].min() >= pd.Timestamp(split.val_start)
    assert val["order_date"].max() < pd.Timestamp(split.test_start)
    assert test["order_date"].min() >= pd.Timestamp(split.test_start)


def test_boundary_days_are_inclusive() -> None:
    split = SplitParams(
        train_end="2016-12-31", val_start="2017-01-01", val_end="2017-06-30",
        test_start="2017-07-01",
    )
    dates = pd.Series(pd.to_datetime(
        ["2016-12-31 23:59", "2017-01-01 00:00", "2017-06-30 23:59", "2017-07-01 00:00"]
    ))
    assert split_mod.split_labels(dates, split).tolist() == ["train", "val", "val", "test"]


def test_other_params_change_the_split(orders_df: pd.DataFrame) -> None:
    split = SplitParams(
        train_end="2015-12-31", val_start="2016-01-01", val_end="2016-12-31",
        test_start="2017-01-01",
    )
    train, _, _ = split_mod.temporal_split(orders_df, split=split)
    assert train["order_date"].max() < pd.Timestamp("2016-01-01")


def test_gap_between_periods_is_an_error() -> None:
    split = SplitParams(
        train_end="2016-06-30", val_start="2017-01-01", val_end="2017-06-30",
        test_start="2017-07-01",
    )
    with pytest.raises(ValueError, match="hors de toute période"):
        split_mod.split_labels(pd.Series(pd.to_datetime(["2016-09-01"])), split)


def test_run_writes_parts_and_report(tmp_project) -> None:
    raw = write_sample(tmp_project.raw_dir / "sample.csv", n_orders=300, seed=2)
    run_ingest(raw, tmp_project.processed_dir)
    orders = run_preprocess(tmp_project.processed_dir)
    report = split_mod.run(tmp_project.processed_dir)
    sizes = {name: report["parts"][name]["n_orders"] for name in split_mod.SPLIT_NAMES}
    assert sum(sizes.values()) == len(orders)
    for name in split_mod.SPLIT_NAMES:
        part = pd.read_parquet(tmp_project.processed_dir / f"{name}.parquet")
        assert len(part) == sizes[name]
        assert 0.0 <= report["parts"][name]["late_rate"] <= 1.0
    saved = json.loads((tmp_project.processed_dir / split_mod.SPLIT_REPORT_FILE).read_text("utf-8"))
    assert saved["split"]["test_start"] == get_params().split.test_start
