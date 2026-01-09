from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

@dataclass
class SarimaConfig:
    order: Tuple[int, int, int] = (1, 1, 1)
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)
    enforce_stationarity: bool = False
    enforce_invertibility: bool = False

def fit_sarima(train: pd.Series, config: SarimaConfig = SarimaConfig()):
    model = SARIMAX(
        train,
        order=config.order,
        seasonal_order=config.seasonal_order,
        enforce_stationarity=config.enforce_stationarity,
        enforce_invertibility=config.enforce_invertibility,
    )
    return model.fit(disp=False)

@dataclass
class ProphetConfig:
    yearly_seasonality: str | bool | int = "auto"
    weekly_seasonality: str | bool | int = "auto"
    daily_seasonality: str | bool | int = False
    seasonality_mode: str = "additive"

def fit_prophet(train: pd.Series, config: ProphetConfig = ProphetConfig()):
    from prophet import Prophet  # lazy import
    df = train.reset_index()
    df.columns = ["ds", "y"]
    m = Prophet(
        yearly_seasonality=config.yearly_seasonality,
        weekly_seasonality=config.weekly_seasonality,
        daily_seasonality=config.daily_seasonality,
        seasonality_mode=config.seasonality_mode,
    )
    m.fit(df)
    return m
