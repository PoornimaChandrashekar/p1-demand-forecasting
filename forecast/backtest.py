"""Rolling-origin backtest. Each fold is saved, so an interrupted run resumes."""
import gc
import hashlib
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, Naive

from . import config as C
from .data import file_hash, get_weekly
from .features import CATS, FEATURES, add_base, matrix, test_frame, train_frame
from .metrics import bias, pinball, wape

BASE_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=C.SEED,
                   deterministic=True, verbosity=-1)


def origins(df: pl.DataFrame):
    """Last training week of each fold, oldest first, non-overlapping windows."""
    last = df.filter(pl.col("sales").is_not_null())["week_idx"].max()
    n = C.EVAL_FOLDS + C.CAL_FOLDS
    return [last - C.H * k for k in range(n, 0, -1)]


def ets_forecast(series: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """series: unique_id, ds, y. Non-seasonal: ETS cannot fit a 52-week season well."""
    sf = StatsForecast(models=[AutoETS(season_length=1, alias="ets")], freq="W-SAT",
                       n_jobs=-1 if series.unique_id.nunique() > 200 else 1,
                       fallback_model=Naive())
    out = sf.forecast(df=series, h=horizon)
    return out if "unique_id" in out.columns else out.reset_index()


def lgb_dataset(train: pl.DataFrame) -> lgb.Dataset:
    """Binned once, then reused by all objectives."""
    data = lgb.Dataset(matrix(train), train["y"].to_numpy(), feature_name=FEATURES,
                       categorical_feature=CATS, params={"feature_pre_filter": False,
                                                         "verbosity": -1})
    return data.construct()


def train_lgb(data, objective, **extra):
    return lgb.train({**BASE_PARAMS, "objective": objective, "feature_pre_filter": False, **extra},
                     data, num_boost_round=C.LGB_ROUNDS)


def predict_gbm(data, x):
    out = {"gbm": train_lgb(data, "tweedie", tweedie_variance_power=1.1).predict(x)}
    q = np.column_stack([train_lgb(data, "quantile", alpha=a).predict(x) for a in C.QUANTILES])
    q = np.sort(np.clip(q, 0, None), axis=1)          # stop quantiles crossing
    for i, a in enumerate(C.QUANTILES):
        out[f"q{int(a * 100)}"] = q[:, i]
    return out


def segments(test):
    test["velocity"] = np.where(test.mean_13 < 2, "slow", "fast")
    test["is_new"] = test.age < 26
    test["is_promo"] = test.price_rel < 0.95
    test["is_event"] = test.n_event > 0
    return test


def run_fold(df, base, fold, origin):
    train = train_frame(base, origin)
    assert train["week_idx"].max() <= origin
    data = lgb_dataset(train)
    del train
    gc.collect()

    cols = ["store_id", "item_id", "dept_id", "cat_id", "state_id", "origin", "h", "week_idx",
            "ds", "y", "sell_price", "price_rel", "mean_13", "mean_4", "lag_52", "age", "n_event"]
    test_pl = test_frame(base, origin).filter(pl.col("y").is_not_null())
    assert test_pl["week_idx"].min() > origin
    x = matrix(test_pl)
    test = test_pl.select(cols).to_pandas()
    for c in ["store_id", "item_id", "dept_id", "cat_id", "state_id"]:
        test[c] = test[c].astype(str)
    for name, values in predict_gbm(data, x).items():
        test[name] = values
    del data, x, test_pl
    gc.collect()

    test["snaive"] = test.lag_52.fillna(test.mean_4)           # short history fallback
    test["ma4"] = test.mean_4
    series = (df.filter((pl.col("week_idx") <= origin) & (pl.col("week_idx") > origin - C.TRAIN_WEEKS))
              .select(unique_id=pl.col("store_id").cast(pl.String) + "|"
                      + pl.col("item_id").cast(pl.String), ds="ds", y="sales").to_pandas())
    ets = ets_forecast(series, C.H)
    test["unique_id"] = test.store_id + "|" + test.item_id
    test = test.merge(ets[["unique_id", "ds", "ets"]], on=["unique_id", "ds"], how="left")
    test["ets"] = test.ets.fillna(test.ma4).clip(lower=0)
    test["fold"] = fold
    test["is_eval"] = fold > C.CAL_FOLDS
    return segments(test)


def run():
    t0 = time.time()
    df = get_weekly()
    base = add_base(df)
    data_hash = file_hash(C.ART / "weekly.parquet")
    # checkpoints are only reused if the data and settings are unchanged
    tag = hashlib.sha256(f"{data_hash}{C.TRAIN_WEEKS}{C.MAX_TRAIN_ROWS}{C.LGB_ROUNDS}{C.H}"
                         .encode()).hexdigest()[:10]
    ckpt = C.ART / "folds" / tag
    ckpt.mkdir(parents=True, exist_ok=True)
    preds = []
    for fold, origin in enumerate(origins(df), 1):
        path = ckpt / f"fold{fold}.parquet"
        if path.exists():
            test = pd.read_parquet(path)
            print(f"fold {fold}: loaded checkpoint")
        else:
            test = run_fold(df, base, fold, origin)
            test.to_parquet(path, index=False)
        preds.append(test)
        print(f"fold {fold} origin {origin}: "
              + " ".join(f"{m}={wape(test.y, test[m]):.3f}" for m in ["snaive", "ma4", "ets", "gbm"])
              + f" ({time.time() - t0:.0f}s)", flush=True)

    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(C.ART / "predictions.parquet", index=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("m5-demand")
    ev = pred[pred.is_eval]
    for model in ["snaive", "ma4", "ets", "gbm"]:
        with mlflow.start_run(run_name=model):
            mlflow.log_params({"model": model, "horizon": C.H, "n_items": C.N_ITEMS,
                               "stores": ",".join(C.STORES), "lgb_rounds": C.LGB_ROUNDS,
                               "train_weeks": C.TRAIN_WEEKS, "max_train_rows": C.MAX_TRAIN_ROWS,
                               "data_hash": data_hash})
            mlflow.log_metrics({"wape": wape(ev.y, ev[model]), "bias": bias(ev.y, ev[model])})
            if model == "gbm":
                mlflow.log_metrics({f"pinball_q{int(a*100)}": pinball(ev.y, ev[f"q{int(a*100)}"], a)
                                    for a in C.QUANTILES})


if __name__ == "__main__":
    run()
