from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import pandas as pd

@dataclass
class SplitConfig:
    test_days: int = 90

def prepare_series(df: pd.DataFrame, value_col: str = "sales", date_col: str = "date") -> pd.Series:
    if date_col not in df.columns or value_col not in df.columns:
        raise ValueError(f"Missing required columns: {date_col}, {value_col}")
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values(date_col)
    s = d.set_index(date_col)[value_col].asfreq("D")
    if s.isna().any():
        s = s.interpolate("time")
    return s

def time_train_test_split(series: pd.Series, config: SplitConfig = SplitConfig()) -> Tuple[pd.Series, pd.Series]:
    if len(series) <= config.test_days + 30:
        raise ValueError("Series too short for requested split.")
    return series.iloc[:-config.test_days], series.iloc[-config.test_days:]
