"""Configuration management using Pydantic."""

from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    kaggle_competition: str = "store-sales-time-series-forecasting"
    files: dict[str, str] = Field(
        default_factory=lambda: {
            "train": "train.csv",
            "test": "test.csv",
            "stores": "stores.csv",
            "items": "items.csv",
            "transactions": "transactions.csv",
            "oil": "oil.csv",
            "holidays": "holidays_events.csv",
        }
    )
    dtypes: dict[str, str] = Field(
        default_factory=lambda: {
            "store_nbr": "int8",
            "item_nbr": "int16",
            "onpromotion": "float32",
            "unit_sales": "float32",
            "transactions": "int32",
            "dcoilwtico": "float32",
            "cluster": "int8",
            "family": "category",
        }
    )


class FeaturesConfig(BaseModel):
    lags: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "short": [1, 2, 3, 7, 14],
            "medium": [21, 28, 35, 42, 49, 56, 63],
            "annual": [364, 371, 728],
        }
    )
    rolling_windows: list[int] = Field(default_factory=lambda: [7, 14, 28, 60])
    rolling_aggs: list[str] = Field(
        default_factory=lambda: ["mean", "std", "min", "max"]
    )
    date_features: list[str] = Field(
        default_factory=lambda: [
            "dayofweek",
            "month",
            "weekofyear",
            "day",
            "is_weekend",
            "is_month_start",
            "is_month_end",
            "quarter",
        ]
    )
    cyclical_encoding: list[str] = Field(
        default_factory=lambda: ["dayofweek", "month", "weekofyear", "day"]
    )
    exogenous: dict[str, Any] = Field(
        default_factory=lambda: {
            "oil_rolling_windows": [7, 28],
            "include_holidays": True,
            "include_paydays": True,
            "include_earthquake": True,
        }
    )


class ProphetConfig(BaseModel):
    seasonality_mode: str = "multiplicative"
    yearly_seasonality: bool = True
    weekly_seasonality: bool = True
    daily_seasonality: bool = False
    include_holidays: bool = True
    confidence_interval: float = 0.95


class ModelParamsConfig(BaseModel):
    n_estimators: int = 1000
    learning_rate: float = 0.05
    max_depth: int = 8
    num_leaves: int | None = 64
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    min_child_weight: float = 5.0
    random_state: int = 42
    n_jobs: int = -1
    device_type: str | None = None  # cpu or gpu


class GlobalModelConfig(BaseModel):
    enabled: bool = True
    type: str = "lightgbm"
    params: ModelParamsConfig = Field(default_factory=ModelParamsConfig)


class FamilyModelConfig(BaseModel):
    enabled: bool = True
    type: str = "lightgbm"
    params: ModelParamsConfig = Field(
        default_factory=lambda: ModelParamsConfig(
            n_estimators=800,
            learning_rate=0.1,
            max_depth=7,
            num_leaves=32,
            reg_alpha=0.01,
            reg_lambda=0.01,
            min_child_weight=3.0,
        )
    )


class XGBoostModelConfig(BaseModel):
    enabled: bool = True
    params: ModelParamsConfig = Field(
        default_factory=lambda: ModelParamsConfig(num_leaves=None)
    )


class ModelConfig(BaseModel):
    global_config: GlobalModelConfig = Field(
        alias="global", default_factory=GlobalModelConfig
    )
    per_family: FamilyModelConfig = Field(default_factory=FamilyModelConfig)
    xgboost: XGBoostModelConfig = Field(default_factory=XGBoostModelConfig)


class ForecastConfig(BaseModel):
    horizon: int = 16
    strategy: str = "recursive"
    min_lag_for_direct: int = 16


class EvaluationConfig(BaseModel):
    metric: str = "rmsle"
    holdout_days: int = 30
    early_stopping_days: int = 15
    perishable_weight: float = 1.25
    cv_folds: int = 5


class OptunaConfig(BaseModel):
    n_trials: int = 50
    timeout: int = 3600
    direction: str = "minimize"
    sampler: str = "tpe"


class MLFlowConfig(BaseModel):
    experiment_name: str = "favorita_forecasting"
    tracking_uri: str = "sqlite:///mlflow.db"
    nested_runs: bool = True


class AppConfig(BaseSettings):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    prophet: ProphetConfig = Field(default_factory=ProphetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    optuna: OptunaConfig = Field(default_factory=OptunaConfig)
    mlflow: MLFlowConfig = Field(default_factory=MLFlowConfig)

    model_config = SettingsConfigDict(
        env_file=".env", env_nested_delimiter="__", extra="ignore"
    )


def load_config(config_path: str = "config/config.yaml") -> AppConfig:
    import yaml

    try:
        with open(config_path) as f:
            yaml_data = yaml.safe_load(f)
    except FileNotFoundError:
        yaml_data = {}

    return AppConfig(**yaml_data)
