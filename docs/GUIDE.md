# Step-by-step guide (browser only)

Tools: **GitHub** (code), **GitHub Codespaces** (editing, API demo), **Kaggle Notebooks** (data, compute).
Colab is not needed.

## Step 0. Accounts and repo
1. Create a GitHub account and a Kaggle account. Phone-verify Kaggle (needed for internet and GPU).
2. On Kaggle, open the competition "M5 Forecasting - Accuracy" and accept its rules.
3. On GitHub: New repository `m5-demand-forecasting`, public, tick "Add a README".
4. Code button -> Codespaces -> Create codespace.
5. Drag `m5_project.zip` into the file explorer, then in the terminal:

       unzip -o m5_project.zip && rm m5_project.zip
       pip install -r requirements.txt && pytest -q
       git add -A && git commit -m "Project scaffold" && git push

Done when the Actions tab shows a green test run.

## Step 1. Run on Kaggle
1. Create a new notebook, then File -> Import Notebook -> `notebooks/run_on_kaggle.ipynb`.
2. Add Input -> Competitions -> M5 Forecasting - Accuracy.
3. Settings: Internet on. Turn the GPU on only for the neural step.
4. Put your GitHub username in the first cell and run cells one at a time.

Use "Save Version" to keep outputs. Working files can be lost when a session ends.

## Step 2. EDA (`forecast/eda.py`)
Answer these in your own words, from `reports/eda.png` and `outliers.csv`:
- Is there a trend? Is part of it new items being launched?
- Which weeks peak in each category?
- What share of series is intermittent or lumpy? This is why RMSE alone misleads.
- Are the spikes events, price cuts, or data problems? We keep them and do not delete real demand.

## Step 3. Baselines (`forecast/backtest.py`)
Seasonal naive, 4-week moving average and ETS. ETS is non-seasonal here because a 52-week
season is too long for it. Any model you ship must beat the best of these, not the weakest.

## Step 4. Features (`forecast/features.py`)
Every row is (forecast origin, horizon). Sales features stop at the origin; `lag_52` is the
target week one year earlier. Read `tests/test_features.py`: it changes future sales and
checks that features do not move.

## Step 5. LightGBM and rolling-origin CV
Each window trains only on targets known at its origin and predicts the next 4 weeks.
If you tune parameters, compare on folds 1-2 only, so folds 3-6 stay an honest test.
Experiments to try: remove price features; drop `lag_52`; change Tweedie power (1.05 to 1.5).
View MLflow runs in the notebook with `mlflow.search_runs`.

## Step 6. Quantiles and segments (`forecast/report.py`)
Check that about 75% of actuals fall at or below q75. With many zeros, shares at low quantiles
run high, which is expected. Compare slow movers, new items and promo weeks. Check row counts
before drawing conclusions from a small segment.

## Step 7. LSTM and N-BEATS, 90-minute box (`forecast/neural.py`)
GPU on. First try `--max-steps 50` to confirm it runs, then `--max-steps 500 --budget-min 90`.
Note: this script has not been test-run (PyTorch would not fit in the build sandbox).
If it errors, paste the traceback into the chat.

Keep the comparison honest: same folds, series and rows. Also state the differences:
the nets use an MAE loss (tends to under-forecast skewed demand), the GBM uses Tweedie and
has more features, N-BEATS uses no price or events, and neither side was tuned.
Also compare the nets with GBM `q50` WAPE, which is the closer like-for-like.

## Step 8. Conformal and reconciliation (`forecast/advanced.py`)
Conformal adjusts the q10-q90 band using earlier windows' errors. Time series break its
formal guarantee, so report the coverage you measured.
MinT here is the diagonal (variance-weighted) version, not full-covariance MinT.

## Step 9. API and MLOps
After the notebook, download `m5_outputs.zip`, upload it to the Codespace, then:

    unzip -o m5_outputs.zip
    uvicorn forecast.api:app --port 8000

Open the forwarded port and add `/docs`. Take a screenshot for the README.
Commit `reports/` but not data or models (`.gitignore` covers this).
After the download: `git add reports && git commit -m Results && git push`.

## Step 10. Write up
Fill in `docs/BUSINESS_SUMMARY.md`, `docs/LINKEDIN_POST.md` and `docs/TALKING_POINTS.md`.

## Running all 30,490 series
1. Run the sample first (`FULL = False`) so that errors show up quickly.
2. Set `FULL = True`, then use Save Version -> Save & Run All so it runs without your browser open.
   For the first full run, remove or skip the neural cells.
3. Each finished fold is saved in `artifacts/folds/`. An interrupted interactive session can rerun
   the backtest cell and continue. A new session starts empty unless you saved those files.
   A failed Save Version may not keep them, so you can also run fold by fold interactively and
   download the folder.
4. Out of memory: lower `MAX_TRAIN_ROWS` (try 3000000). Too slow: lower `LGB_ROUNDS` (try 250).
   Checkpoints are only reused when data and these settings are unchanged.

What changes at full scale, and belongs in your write-up:
- Training uses the last 156 weeks, sampled to at most 6 million rows. ETS uses the same 156 weeks.
- Tables of predictions and the API still use pandas, because they are small.
- The neural step is the least tested. Consider running it on the sample only, and compare it
  with GBM from that same sample run.
