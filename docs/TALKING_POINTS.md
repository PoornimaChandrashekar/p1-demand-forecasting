# Talking points (fill brackets from reports/results.md)

**Why did GBM beat (or lose to) the NN?** GBM WAPE [x] vs LSTM [y], N-BEATS [z], in [segments].
Likely factors to test, not assume: one pooled model using price and calendar features; short weekly
histories; intermittency; untuned nets; loss function differences.

**How did you avoid leakage?** Features stop at the forecast origin. Training uses only targets
observed by then. Prices are forward-filled only. Calibration uses earlier windows only. A unit test
changes the future and checks the features. Stated assumption: future price is planned and known.

**Why rolling-origin CV?** Random splits train on the future. Rolling origin copies production and
shows how stable the error is across periods.

**New products?** Category, department, store and price let the pooled model borrow from similar
items. Lags are missing at first. Before the first sale there is no row to forecast from, so that
needs an analog rule (median launch curve of the same department and store), which is NOT built yet.

**When to retrain?** See the README rule: drift, accuracy, bias, or every 4 weeks.

**How do forecasts feed a decision?** Order-up-to = q75 forecast;
order = max(0, level - stock). q75 comes from margin / (margin + holding). Change the costs and the
quantile changes. Real use needs lead time, pack sizes and shelf capacity.
