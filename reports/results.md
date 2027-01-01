# Backtest results

4 rolling windows of 4 weeks, 487,796 forecasts. Negative bias = under-forecast.

## Overall

| model   |   WAPE |   bias |   RMSE |   profit_fcst_error |    inv_cost |   fill_rate |
|:--------|-------:|-------:|-------:|--------------------:|------------:|------------:|
| snaive  |  0.625 | -0.122 | 15.055 |              -0.125 | 2112451.852 |       0.638 |
| ma4     |  0.391 | -0.030 |  9.298 |              -0.032 | 1210882.212 |       0.806 |
| ets     |  0.381 | -0.041 |  8.971 |              -0.045 | 1172637.551 |       0.813 |
| gbm     |  0.370 | -0.032 |  8.813 |              -0.035 | 1133032.584 |       0.821 |
| lstm    |  0.401 | -0.125 |  9.520 |              -0.138 | 1354529.543 |       0.765 |
| nbeats  |  0.369 | -0.108 |  8.820 |              -0.116 | 1220589.484 |       0.788 |

## Order-up-to GBM quantile (the recommended decision rule)

| model   |   WAPE |   bias |   RMSE |   profit_fcst_error |    inv_cost |   fill_rate |
|:--------|-------:|-------:|-------:|--------------------:|------------:|------------:|
| q50     |  0.369 | -0.106 |  9.122 |              -0.104 | 1207478.283 |       0.788 |
| q75     |  0.432 |  0.212 |  9.303 |               0.230 | 1020441.163 |       0.903 |
| q90     |  0.642 |  0.548 | 12.394 |               0.579 | 1218890.789 |       0.958 |

## WAPE by window

|   fold |   snaive |   ma4 |   ets |   gbm |   lstm |   nbeats |
|-------:|---------:|------:|------:|------:|-------:|---------:|
|  3.000 |    0.637 | 0.401 | 0.392 | 0.387 |  0.423 |    0.387 |
|  4.000 |    0.640 | 0.397 | 0.386 | 0.376 |  0.409 |    0.372 |
|  5.000 |    0.630 | 0.387 | 0.376 | 0.363 |  0.393 |    0.361 |
|  6.000 |    0.593 | 0.379 | 0.368 | 0.356 |  0.382 |    0.357 |

## Segments

| segment            |   rows |   snaive_wape |   ma4_wape |   ets_wape |   gbm_wape |   lstm_wape |   nbeats_wape |   gbm_bias |
|:-------------------|-------:|--------------:|-----------:|-----------:|-----------:|------------:|--------------:|-----------:|
| all                | 487796 |         0.625 |      0.391 |      0.381 |      0.370 |       0.401 |         0.369 |     -0.032 |
| slow movers        | 149588 |         1.223 |      0.829 |      0.813 |      0.783 |       0.842 |         0.789 |     -0.151 |
| fast movers        | 338208 |         0.590 |      0.365 |      0.355 |      0.346 |       0.376 |         0.345 |     -0.025 |
| new items (<26 wk) |   1448 |         0.421 |      0.421 |      0.428 |      0.417 |       0.450 |         0.425 |     -0.097 |
| promo (price cut)  |  12423 |         0.825 |      0.469 |      0.462 |      0.420 |       0.582 |         0.469 |     -0.101 |
| event weeks        | 213408 |         0.624 |      0.398 |      0.388 |      0.377 |       0.404 |         0.376 |     -0.034 |

## Pinball loss

|   quantile |   pinball |   share_of_actuals_at_or_below |
|-----------:|----------:|-------------------------------:|
|      0.100 |     0.755 |                          0.199 |
|      0.500 |     1.800 |                          0.497 |
|      0.750 |     1.592 |                          0.733 |
|      0.900 |     0.995 |                          0.884 |

## 80% interval coverage

| segment            |   raw_coverage |   conformal_coverage |   raw_width |   conformal_width |
|:-------------------|---------------:|---------------------:|------------:|------------------:|
| all                |          0.808 |                0.809 |      11.984 |            11.984 |
| slow movers        |          0.796 |                0.796 |       3.520 |             3.520 |
| fast movers        |          0.814 |                0.814 |      15.727 |            15.728 |
| new items (<26 wk) |          0.807 |                0.809 |      10.263 |            10.264 |
| promo (price cut)  |          0.799 |                0.799 |      14.791 |            14.791 |
| event weeks        |          0.805 |                0.806 |      12.037 |            12.038 |

## Hierarchical reconciliation

| level      | method       |   wape |   bias |
|:-----------|:-------------|-------:|-------:|
| total      | unreconciled |  0.057 | -0.047 |
| store      | unreconciled |  0.066 | -0.050 |
| category   | unreconciled |  0.062 | -0.050 |
| department | unreconciled |  0.063 | -0.040 |
| store_dept | unreconciled |  0.085 | -0.048 |
| item_store | unreconciled |  0.370 | -0.032 |
| total      | bottom_up    |  0.033 | -0.032 |
| store      | bottom_up    |  0.046 | -0.032 |
| category   | bottom_up    |  0.039 | -0.032 |
| department | bottom_up    |  0.046 | -0.032 |
| store_dept | bottom_up    |  0.067 | -0.032 |
| item_store | bottom_up    |  0.370 | -0.032 |
| total      | mint_diag    |  0.036 | -0.035 |
| store      | mint_diag    |  0.048 | -0.035 |
| category   | mint_diag    |  0.041 | -0.035 |
| department | mint_diag    |  0.047 | -0.035 |
| store_dept | mint_diag    |  0.067 | -0.035 |
| item_store | mint_diag    |  0.370 | -0.035 |