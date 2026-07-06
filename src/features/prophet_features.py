"""Prophet feature extraction for hybrid Prophet + Boosting architecture."""

import logging
from pathlib import Path

import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json

logger = logging.getLogger(__name__)


def _prepare_prophet_df(
    df: pd.DataFrame, family: str | None = None, store_nbr: int | None = None
) -> pd.DataFrame:
    subset = df.copy()
    if family:
        subset = subset[subset["family"] == family]
    if store_nbr:
        subset = subset[subset["store_nbr"] == store_nbr]

    prophet_df = (
        subset.groupby("date")["unit_sales"]
        .sum()
        .reset_index()
        .rename(columns={"date": "ds", "unit_sales": "y"})
    )
    prophet_df["y"] = prophet_df["y"].clip(lower=0)
    return prophet_df


def _add_ecuador_holidays(model: Prophet) -> Prophet:
    model.add_country_holidays(country_name="EC")
    return model


def _forecast_to_features(forecast: pd.DataFrame) -> pd.DataFrame:
    base = forecast[["ds", "trend", "yhat", "yhat_lower", "yhat_upper"]].copy()
    base = base.rename(columns={"ds": "date"})
    base["date"] = pd.to_datetime(base["date"])

    components = forecast.columns[
        forecast.columns.str.contains("_yearly|_weekly|_daily|_holidays")
    ]
    for comp in components:
        base[comp] = forecast[comp].values

    return base


def fit_prophet_family(
    df: pd.DataFrame,
    family: str,
    seasonality_mode: str = "multiplicative",
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = False,
    include_holidays: bool = True,
    confidence_interval: float = 0.95,
    save_path: str | Path | None = None,
) -> tuple[Prophet, pd.DataFrame]:
    prophet_df = _prepare_prophet_df(df, family=family)

    model = Prophet(
        seasonality_mode=seasonality_mode,
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        interval_width=confidence_interval,
    )

    if include_holidays:
        _add_ecuador_holidays(model)

    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=0)
    forecast = model.predict(future)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(model_to_json(model))
        logger.info("Saved Prophet model for family '%s' to %s", family, save_path)

    logger.info("Prophet model fitted for family '%s'", family)
    return model, forecast


def extract_prophet_features(
    df: pd.DataFrame,
    forecast: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    prophet_features = _forecast_to_features(forecast)
    df = df.merge(prophet_features, on="date", how="left")

    logger.info("Extracted %d Prophet features", len(prophet_features.columns) - 1)
    return df


def extract_all_prophet_features(
    df: pd.DataFrame,
    families: list[str],
    seasonality_mode: str = "multiplicative",
    model_dir: str | Path = "data/processed/prophet_models",
) -> pd.DataFrame:
    df = df.copy()
    result_dfs = []

    for family in families:
        family_df = df[df["family"] == family]
        if family_df.empty:
            continue

        save_path = Path(model_dir) / f"prophet_{family.lower().replace(' ', '_')}.json"
        _, forecast = fit_prophet_family(
            family_df, family, seasonality_mode=seasonality_mode, save_path=save_path
        )

        prophet_features = _forecast_to_features(forecast)
        prophet_features.columns = [
            f"prophet_{c}" if c != "date" else c for c in prophet_features.columns
        ]
        family_df = family_df.merge(prophet_features, on="date", how="left")
        result_dfs.append(family_df)

    logger.info("Extracted Prophet features for %d families", len(result_dfs))
    return pd.concat(result_dfs, ignore_index=True) if result_dfs else df
