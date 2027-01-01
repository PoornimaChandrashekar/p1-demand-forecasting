"""LSTM and N-BEATS on the same folds and series as LightGBM, inside a wall-clock budget."""
import argparse
import time

import pandas as pd
import polars as pl

from . import config as C
from .backtest import origins
from .data import get_weekly
from .features import add_base
from .metrics import bias, wape

EXOG = ["price_rel", "n_event", "snap_days"]


def run(max_steps=500, budget_min=90):
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MAE
    from neuralforecast.models import LSTM, NBEATS

    t0 = time.time()
    weekly = get_weekly()
    panel = add_base(weekly).select(
        unique_id=pl.col("store_id").cast(pl.String) + "|" + pl.col("item_id").cast(pl.String),
        ds="ds", y="sales", week_idx="week_idx",
        **{c: pl.col(c).cast(pl.Float32) for c in EXOG}).to_pandas()
    out, done = [], []
    for fold, origin in enumerate(origins(weekly), 1):
        if fold <= C.CAL_FOLDS:
            continue
        if (time.time() - t0) / 60 > budget_min:
            print("Time box reached; stopping. Report only the folds that finished.")
            break
        train = panel[(panel.week_idx <= origin) & (panel.week_idx > origin - C.TRAIN_WEEKS)].drop(columns="week_idx")
        future = panel[(panel.week_idx > origin) & (panel.week_idx <= origin + C.H)
                       & panel.unique_id.isin(train.unique_id)]
        common = dict(h=C.H, input_size=52, loss=MAE(), max_steps=max_steps, scaler_type="robust",
                      start_padding_enabled=True, random_seed=C.SEED, enable_progress_bar=False,
                      logger=False)
        nf = NeuralForecast(models=[
            LSTM(encoder_hidden_size=64, encoder_n_layers=2, futr_exog_list=EXOG, **common),
            NBEATS(**common)], freq="W-SAT")
        nf.fit(df=train)
        fc = nf.predict(futr_df=future[["unique_id", "ds"] + EXOG])
        fc = fc if "unique_id" in fc.columns else fc.reset_index()
        fc = fc.rename(columns={"LSTM": "lstm", "NBEATS": "nbeats"})
        fc["fold"] = fold
        out.append(fc[["fold", "unique_id", "ds", "lstm", "nbeats"]])
        done.append(fold)
        pd.concat(out).to_parquet(C.ART / "neural_predictions.parquet", index=False)
        print(f"fold {fold} done at {(time.time() - t0) / 60:.1f} min")
    if out:
        import mlflow
        fc = pd.concat(out)
        act = panel[["unique_id", "ds", "y"]].merge(fc, on=["unique_id", "ds"])
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("m5-demand")
        for m in ["lstm", "nbeats"]:
            with mlflow.start_run(run_name=m):
                mlflow.log_params({"model": m, "max_steps": max_steps, "folds": str(done)})
                mlflow.log_metrics({"wape": wape(act.y, act[m].clip(lower=0)),
                                    "bias": bias(act.y, act[m].clip(lower=0)),
                                    "minutes_both_nets": (time.time() - t0) / 60})
    print(f"Neural folds completed: {done}, {(time.time() - t0) / 60:.1f} min, max_steps={max_steps}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--budget-min", type=float, default=90)
    a = ap.parse_args()
    run(a.max_steps, a.budget_min)
