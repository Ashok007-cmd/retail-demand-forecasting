"""Tests for data ingestion and dtype optimization."""

import numpy as np
import pandas as pd

from src.data.ingest import ingest_data, optimize_dtypes


def test_optimize_dtypes_downcasts_boundary_values():
    # Regression test: values exactly at a dtype's min/max used to be
    # excluded from downcasting by a strict `>`/`<` bounds check.
    df = pd.DataFrame(
        {"col": np.array([np.iinfo(np.int8).min, np.iinfo(np.int8).max], dtype="int64")}
    )
    result = optimize_dtypes(df)
    assert str(result["col"].dtype) in ("int8", "int8[pyarrow]")


def test_optimize_dtypes_respects_wider_range():
    df = pd.DataFrame({"col": np.array([-1, 40000], dtype="int64")})
    result = optimize_dtypes(df)
    assert str(result["col"].dtype) in ("int32", "int32[pyarrow]")


def _write_raw_csvs(raw_dir):
    pd.DataFrame(
        {
            "date": ["2015-01-01", "2015-01-02"],
            "store_nbr": [1, 2],
            "item_nbr": [1, 2],
            "unit_sales": [5.0, 10.0],
            "onpromotion": [0, 1],
        }
    ).to_csv(raw_dir / "train.csv", index=False)
    pd.DataFrame({"store_nbr": [1, 2], "cluster": [1, 2]}).to_csv(
        raw_dir / "stores.csv", index=False
    )
    pd.DataFrame({"item_nbr": [1, 2], "family": ["GROCERIES", "BEVERAGES"]}).to_csv(
        raw_dir / "items.csv", index=False
    )
    pd.DataFrame(
        {"date": ["2015-01-01", "2015-01-02"], "dcoilwtico": [45.0, 46.0]}
    ).to_csv(raw_dir / "oil.csv", index=False)
    pd.DataFrame(
        {
            "date": ["2015-01-01"],
            "type": ["Holiday"],
            "locale": ["National"],
            "locale_name": ["Ecuador"],
            "transferred": [False],
        }
    ).to_csv(raw_dir / "holidays_events.csv", index=False)


def test_ingest_data_applies_config_dtypes(tmp_path):
    _write_raw_csvs(tmp_path)
    df = ingest_data(tmp_path, dtypes={"store_nbr": "int8", "cluster": "int8"})
    assert str(df["store_nbr"].dtype) in ("int8", "int8[pyarrow]")
    assert str(df["cluster"].dtype) in ("int8", "int8[pyarrow]")
    assert df["family"].dtype.name == "category"


def test_ingest_data_without_dtypes_still_works(tmp_path):
    _write_raw_csvs(tmp_path)
    df = ingest_data(tmp_path)
    assert len(df) == 2
    assert df["family"].dtype.name == "category"
