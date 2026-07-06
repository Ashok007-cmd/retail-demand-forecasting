"""Download the Corporación Favorita dataset from Kaggle."""

import logging
import shutil
from pathlib import Path

import kagglehub
from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def generate_dummy_data(dest: Path):
    logger.info("Generating dummy data for testing...")
    dest.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2015-01-01", periods=100)
    train = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "store_nbr": [1, 2] * 100,
            "item_nbr": [1, 2] * 100,
            "unit_sales": np.random.rand(200) * 100,
            "onpromotion": [False, True] * 100,
        }
    )
    train.to_csv(dest / "train.csv", index=False)

    stores = pd.DataFrame({"store_nbr": [1, 2], "cluster": [1, 1]})
    stores.to_csv(dest / "stores.csv", index=False)

    items = pd.DataFrame({"item_nbr": [1, 2], "family": ["BEVERAGES", "PRODUCE"]})
    items.to_csv(dest / "items.csv", index=False)

    oil = pd.DataFrame({"date": dates, "dcoilwtico": np.random.rand(100) * 50 + 40})
    oil.to_csv(dest / "oil.csv", index=False)

    holidays = pd.DataFrame(
        {
            "date": dates[:5],
            "type": ["Holiday"] * 5,
            "locale": ["National"] * 5,
            "locale_name": ["Ecuador"] * 5,
            "description": ["Desc"] * 5,
            "transferred": [False] * 5,
        }
    )
    holidays.to_csv(dest / "holidays_events.csv", index=False)


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(
        1
    ),  # Don't retry auth errors multiple times for dummy fallback
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _attempt_kaggle_download(competition: str):
    return kagglehub.competition_download(competition)


_REQUIRED_FILES = (
    "train.csv",
    "stores.csv",
    "items.csv",
    "oil.csv",
    "holidays_events.csv",
)

_DUMMY_MARKER = ".dummy_data"


def is_dummy_data(destination: str | Path) -> bool:
    """Whether the data in `destination` is synthetic fallback data.

    Set by `download_dataset` whenever Kaggle download failed and it fell
    back to `generate_dummy_data`, so callers (e.g. the training pipeline)
    can loudly flag runs that trained on fake data instead of silently
    treating them like a real result.
    """
    return (Path(destination) / _DUMMY_MARKER).exists()


def download_dataset(
    competition: str = "store-sales-time-series-forecasting",
    destination: str | Path = "data/raw",
    force: bool = False,
) -> Path:
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)

    if not force and all((dest / f).exists() for f in _REQUIRED_FILES):
        logger.info(
            "All required files already present in %s, skipping download.", dest
        )
        return dest

    logger.info("Downloading dataset %s via kagglehub...", competition)
    try:
        path = _attempt_kaggle_download(competition)
    except Exception as e:
        logger.warning(
            f"Failed to download dataset from Kaggle: {e}. Falling back to dummy data."
        )
        generate_dummy_data(dest)
        (dest / _DUMMY_MARKER).touch()
        return dest

    downloaded_path = Path(path)

    for f in downloaded_path.iterdir():
        target = dest / f.name
        if not target.exists():
            shutil.copy2(f, target)
            logger.info("Copied %s -> %s", f.name, target)
        else:
            logger.info("Already exists: %s", target)

    (dest / _DUMMY_MARKER).unlink(missing_ok=True)
    logger.info("Download complete. Files in %s", dest)
    return dest
