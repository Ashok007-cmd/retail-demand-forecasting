"""Load, merge, and validate the Corporación Favorita dataset."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        col_type = str(df[col].dtype)
        is_pyarrow = "pyarrow" in col_type
        if col_type in ["float64", "float64[pyarrow]"]:
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                if is_pyarrow:
                    df[col] = df[col].astype("float32[pyarrow]")
                else:
                    df[col] = df[col].astype(np.float32)
        elif col_type in ["int64", "int64[pyarrow]"]:
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                if is_pyarrow:
                    df[col] = df[col].astype("int8[pyarrow]")
                else:
                    df[col] = df[col].astype(np.int8)
            elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                if is_pyarrow:
                    df[col] = df[col].astype("int16[pyarrow]")
                else:
                    df[col] = df[col].astype(np.int16)
            elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                if is_pyarrow:
                    df[col] = df[col].astype("int32[pyarrow]")
                else:
                    df[col] = df[col].astype(np.int32)
    logger.info("Memory-optimized dtypes for %d columns", len(df.columns))
    return df


def load_csv(path: Path, dtype: dict | None = None) -> pd.DataFrame:
    logger.info("Loading %s...", path)
    has_date = "date" in pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(
        path,
        dtype=dtype,
        parse_dates=["date"] if has_date else None,
        engine="pyarrow",
        dtype_backend="pyarrow",
    )
    return df


def ingest_data(raw_dir: Path, dtypes: dict[str, str] | None = None) -> pd.DataFrame:
    """Load, merge, and optimize the raw CSVs.

    `dtypes` (from `DataConfig.dtypes`) lets config declare exact dtypes for
    known columns; it takes precedence over `optimize_dtypes`'s generic
    min/max-based inference for those specific columns. Anything not listed
    still gets the automatic treatment.
    """
    train = load_csv(raw_dir / "train.csv")
    stores = load_csv(raw_dir / "stores.csv")
    items = load_csv(raw_dir / "items.csv")
    oil = load_csv(raw_dir / "oil.csv")
    holidays = load_csv(raw_dir / "holidays_events.csv")

    train["date"] = pd.to_datetime(train["date"])
    oil["date"] = pd.to_datetime(oil["date"])
    holidays["date"] = pd.to_datetime(holidays["date"])

    logger.info("Train shape: %s", train.shape)
    logger.info("Stores: %d unique", stores["store_nbr"].nunique())
    logger.info(
        "Items: %d unique (families: %s)",
        items["item_nbr"].nunique(),
        items["family"].nunique(),
    )

    df = train.merge(stores, on="store_nbr", how="left")
    df = df.merge(items, on="item_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(holidays, on="date", how="left", suffixes=("", "_holiday"))

    df = optimize_dtypes(df)

    applicable_dtypes = {
        col: dt for col, dt in (dtypes or {}).items() if col in df.columns
    }
    if applicable_dtypes:
        df = df.astype(applicable_dtypes)
        logger.info(
            "Applied %d explicit dtypes from config: %s",
            len(applicable_dtypes),
            sorted(applicable_dtypes),
        )

    if df["family"].dtype.name != "category":
        df["family"] = df["family"].astype("category")

    logger.info("Merged shape: %s", df.shape)
    logger.info("Date range: %s to %s", df["date"].min(), df["date"].max())
    return df


def load_processed_static(raw_dir: Path) -> dict[str, pd.DataFrame]:
    stores = load_csv(raw_dir / "stores.csv")
    items = load_csv(raw_dir / "items.csv")
    return {"stores": stores, "items": items}
