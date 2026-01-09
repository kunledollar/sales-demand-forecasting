from __future__ import annotations
from pathlib import Path
from typing import Optional
import pandas as pd

def project_root() -> Path:
    return Path(__file__).resolve().parents[1]

def raw_data_dir() -> Path:
    return project_root() / "data" / "raw"

def processed_data_dir() -> Path:
    return project_root() / "data" / "processed"

def load_sales_daily(path: Optional[str | Path] = None) -> pd.DataFrame:
    p = Path(path) if path else raw_data_dir() / "sales_daily.csv"
    return pd.read_csv(p, parse_dates=["date"])
