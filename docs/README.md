# Weekly SKU-store demand and profit forecasting (M5 Walmart)

Forecasts weekly unit demand for **30,490 item-store series**, 4 weeks ahead, and turns the forecast
into a suggested order-up-to level.

**Documents:** [Business summary](docs/BUSINESS_SUMMARY.md) ·
[Talking points](docs/TALKING_POINTS.md) · [Full results](reports/results.md) ·
[Step-by-step guide](docs/GUIDE.md)

## Results
Four rolling 4-week windows, 487,796 forecasts, all series. Negative bias means under-forecasting.

| Model | WAPE | Bias | Fill rate (no buffer) |
|---|---|---|---|
| Seasonal naive | 0.625 | -12.2% | 63.8% |
| 4-week average | 0.391 | -3.0% | 80.6% |
| ETS | 0.381 | -4.1% | 81.3% |
| **LightGBM** | **0.370** | **-3.2%** | **82.1%** |
| LSTM (500 steps, untuned) | 0.401 | -12.5% | 76.5% |
| N-BEATS (500 steps, untuned) | 0.369 | -10.8% | 78.8% |

Ordering up to the LightGBM q75 forecast gave a 90.3% fill rate and about **6% lower simulated
inventory cost than ETS with a tuned safety buffer**.

![Inventory cost with and without a safety buffer](reports/linkedin_chart.png)

## How it works
```mermaid
flowchart TD
    A["M5 files: daily sales, prices, calendar"] --> B["Weekly table (Polars)"]
    B --> C["EDA"]
    B --> D["Features known at forecast time"]
    D --> E["LightGBM: mean and quantiles"]
    B --> F["Baselines: seasonal naive, average, ETS"]
    B --> G["LSTM and N-BEATS"]
    E --> H["Rolling-origin backtest"]
    F --> H
    G --> H
    H --> I["Conformal intervals, reconciliation, report"]
    D --> J["Final models + data and model hashes"]
    J --> K["FastAPI: forecast and order-up-to"]
    B --> L["Drift check: PSI, KS"]
    H --> L
    L -->|"rule triggered"| J
```

## Backtest design
```mermaid
flowchart LR
    T["Train: history up to the origin<br/>(last 156 weeks)"] --> O(["Forecast origin"]) --> P["Predict next 4 weeks"]
    P --> W["Repeat for 6 windows, moving forward 4 weeks<br/>1-2: calibration, 3-6: reported"]
```

## Data
[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) on Kaggle.
Data is not stored in this repo; accept the competition rules and attach it in Kaggle.

## Run
Easiest: import `notebooks/run_on_kaggle.ipynb` into Kaggle. `FULL = False` runs a sample
(3 stores, 500 items); `FULL = True` runs everything.

```bash
pip install -r requirements.txt
python -m forecast.data            # weekly table
python -m forecast.eda             # EDA chart, outliers
python -m forecast.backtest        # baselines + LightGBM, MLflow, resumable
python -m forecast.neural          # optional: requirements-neural.txt, GPU
python -m forecast.advanced        # conformal, reconciliation
python -m forecast.report          # results.md
python -m forecast.fair_inventory  # buffered comparison and chart
python -m forecast.train           # final models + hashes
python -m forecast.drift           # retraining check
uvicorn forecast.api:app           # /health, /forecast, /docs
pytest -q
```

Backtest time in my runs: about 13 minutes on the sample, 83 minutes on all series.

## API
`GET /forecast?store_id=CA_1&item_id=<item>` returns four weeks of mean and quantile forecasts,
order-up-to level and expected gross profit. An optional `price` gives a what-if. The price
response is what the model learned from history, not a measured causal effect.

## Repository
| Path | Contents |
|---|---|
| `forecast/` | pipeline, features, API, drift |
| `tests/` | feature, metric and reconciliation tests |
| `notebooks/` | Kaggle runner |
| `docs/` | guide and write-ups |
| `reports/` | results and charts |

## MLOps
MLflow tracking, SHA-256 hashes for data and models, unit tests in GitHub Actions.

**Retraining rule** (check weekly): retrain if PSI > 0.2 on a monitored feature, recent 4-week WAPE
is more than 15% worse than backtest, absolute bias exceeds 10%, or every 4 weeks.

## Limitations
- Costs and profit use assumed margin (30%) and weekly holding cost (10%); M5 has no cost data.
- Simulation has no lead time, pack sizes or shelf limits, and starts each window empty.
- Future prices and events are assumed known. "Promo" is inferred from price cuts.
- Stockouts hide true demand, so forecasts may be low.
- Slow sellers are weak (WAPE 0.78). Items with no sales history are not covered.
- Four windows span 16 consecutive weeks, so not every season is tested.
