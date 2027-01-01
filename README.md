# Demand Forecasting: Weekly SKU-store demand and profit forecasting (M5 Walmart)

**Problem:** Forecast weekly demand per SKU-store, 4 weeks ahead, to cut stockouts and overstock.

**Metric:** WAPE, forecast bias, pinball loss and simulated inventory cost..

**Data:** Kaggle M5 Walmart Store Sales https://www.kaggle.com/competitions/m5-forecasting-accuracy/data (not included in this repo).

## Run
    pip install -r requirements.txt
    python -m forecast.data       # daily files -> weekly table
    python -m forecast.eda        # reports/eda.png, outliers.csv
    python -m forecast.backtest   # baselines + LightGBM, rolling origin, MLflow
    python -m forecast.neural     # optional, needs requirements-neural.txt and ideally a GPU
    python -m forecast.advanced   # conformal intervals, reconciliation
    python -m forecast.report     # reports/results.md, chart
    python -m forecast.train      # final models + hashes
    python -m forecast.drift      # PSI/KS and retrain decision
    uvicorn forecast.api:app      # /health, /forecast?store_id=CA_1&item_id=...
    pytest -q

## Design
- Direct multi-horizon LightGBM (horizon is a feature): Tweedie for the mean, plus quantiles.
- 6 non-overlapping windows: 2 for calibration, 4 reported.
- Decision rule: order up to the q75 forecast (margin 0.30, weekly holding 0.10 of price).

## Retraining rule
Check weekly. Retrain if any of:
1. PSI > 0.2 on a monitored feature (last 4 weeks against the same weeks a year earlier)
2. latest 4-week WAPE more than 15% worse than the backtest WAPE
3. absolute bias above 10%
4. otherwise on schedule, every 4 weeks

Thresholds are common starting points, not tuned values. KS is reported for information only.

## Assumptions and limits
- Planned price, events and SNAP days for target weeks are known at forecast time.
- "Promo" is inferred from a price at least 5% below the 13-week high; M5 has no promo flag.
- M5 has no cost data, so profit and inventory costs use assumed margins.
- Zero sales may be stockouts, so demand is censored and may be underestimated.
- The inventory simulation has zero lead time and starts each window empty.
- Default run is a sample: 3 stores, 500 items. `STORES=all N_ITEMS=0` runs all 30,490 series.

## Scale
Polars builds the weekly table and features. LightGBM trains on the last 156 weeks, sampled to
at most 6 million rows. MinT solves a system sized by the number of aggregates, not series.