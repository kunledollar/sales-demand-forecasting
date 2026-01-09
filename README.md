# 📈 Sales Demand Forecasting (ARIMA/SARIMA + Prophet)

Portfolio-ready time series forecasting project using:
- **SARIMA** via `statsmodels`
- **Prophet**
- Metrics: **RMSE**, **MAPE**
- EDA: trend/seasonality + decomposition

## Dataset
Included CSV: `data/raw/sales_daily.csv` (daily sales 2021–2024 with promo + holiday flags)

## Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Notebooks
- `01_time_series_eda.ipynb`
- `02_sarima_model.ipynb`
- `03_prophet_model.ipynb`
