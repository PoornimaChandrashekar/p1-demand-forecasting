"""Rolling-origin backtest: seasonal naive, moving average, ETS, LightGBM point and quantiles."""
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, Naive

from . import config as C
from .data import file_hash, get_weekly
from .features import CATS, FEATURES, IDS, make_supervised
from .metrics import bias, pinball, wape

BASE_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=C.SEED,
                   deterministic=True, verbosity=-1)


def origins(df):
    """Last training week of each fold, oldest first, non-overlapping windows."""
    last = int(df.loc[df.sales.notna(), "week_idx"].max())
    n = C.EVAL_FOLDS + C.CAL_FOLDS
    return [last - C.H * k for k in range(n, 0, -1)]


def ets_forecast(series: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """series: unique_id, ds, y. Non-seasonal: ETS cannot fit a 52-week season well."""
    sf = StatsForecast(models=[AutoETS(season_length=1, alias="ets")], freq="W-SAT",
                       n_jobs=1, fallback_model=Naive())
    out = sf.forecast(df=series, h=horizon)
    return out if "unique_id" in out.columns else out.reset_index()


def train_lgb(train, objective, **extra):
    data = lgb.Dataset(train[FEATURES], train.y, categorical_feature=CATS)
    return lgb.train({**BASE_PARAMS, "objective": objective, **extra}, data,
                     num_boost_round=C.LGB_ROUNDS)


def predict_gbm(train, test):
    out = {}
    out["gbm"] = train_lgb(train, "tweedie", tweedie_variance_power=1.1).predict(test[FEATURES])
    q = np.column_stack([train_lgb(train, "quantile", alpha=a).predict(test[FEATURES])
                         for a in C.QUANTILES])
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


def run():
    t0 = time.time()
    df = get_weekly()
    sup = make_supervised(df)
    preds = []
    for fold, origin in enumerate(origins(df), 1):
        train = sup[(sup.week_idx <= origin) & sup.y.notna()]      # targets known at origin
        test = sup[(sup.origin == origin) & sup.y.notna()].copy()
        assert train.week_idx.max() <= origin < test.week_idx.min()

        test["snaive"] = test.lag_52.fillna(test.mean_4)           # short history fallback
        test["ma4"] = test.mean_4

        hist = df[(df.week_idx <= origin)]
        series = pd.DataFrame({"unique_id": hist.store_id.astype(str) + "|" + hist.item_id.astype(str),
                               "ds": hist.ds, "y": hist.sales})
        ets = ets_forecast(series, C.H)
        test["unique_id"] = test.store_id.astype(str) + "|" + test.item_id.astype(str)
        test = test.merge(ets[["unique_id", "ds", "ets"]], on=["unique_id", "ds"], how="left")
        test["ets"] = test.ets.fillna(test.ma4).clip(lower=0)

        for name, values in predict_gbm(train, test).items():
            test[name] = values
        test["fold"] = fold
        test["is_eval"] = fold > C.CAL_FOLDS
        preds.append(segments(test))
        print(f"fold {fold} origin {origin}: "
              + " ".join(f"{m}={wape(test.y, test[m]):.3f}" for m in ["snaive", "ma4", "ets", "gbm"])
              + f" ({time.time() - t0:.0f}s)")

    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(C.ART / "predictions.parquet", index=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("m5-demand")
    ev = pred[pred.is_eval]
    for model in ["snaive", "ma4", "ets", "gbm"]:
        with mlflow.start_run(run_name=model):
            mlflow.log_params({"model": model, "horizon": C.H, "n_items": C.N_ITEMS,
                               "stores": ",".join(C.STORES), "lgb_rounds": C.LGB_ROUNDS,
                               "data_hash": file_hash(C.ART / "weekly.parquet")})
            mlflow.log_metrics({"wape": wape(ev.y, ev[model]), "bias": bias(ev.y, ev[model])})
            if model == "gbm":
                mlflow.log_metrics({f"pinball_q{int(a*100)}": pinball(ev.y, ev[f"q{int(a*100)}"], a)
                                    for a in C.QUANTILES})


if __name__ == "__main__":
    run()
