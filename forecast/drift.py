"""PSI and KS drift check plus the retraining rule. Writes reports/drift.json."""
import json

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import ks_2samp

from . import config as C
from .data import get_weekly
from .features import add_base
from .metrics import bias, wape


def psi(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def run():
    df = add_base(get_weekly()).filter(pl.col("sales").is_not_null())
    last = df["week_idx"].max()
    cur = df.filter(pl.col("week_idx") > last - 4)
    ref = df.filter((pl.col("week_idx") > last - 56)          # same season a year ago
                    & (pl.col("week_idx") <= last - 52))
    report = {"features": {}}
    for f in ["sales", "mean_13", "zero_share_13", "price_rel", "sell_price"]:
        a, b = ref[f].drop_nulls().to_numpy(), cur[f].drop_nulls().to_numpy()
        report["features"][f] = {"psi": round(psi(a, b), 4), "ks": round(float(ks_2samp(a, b).statistic), 4)}
    reasons = [f"PSI > 0.2 on {f}" for f, v in report["features"].items() if v["psi"] > 0.2]
    ppath = C.ART / "predictions.parquet"
    if ppath.exists():                       # stands in for live monitoring
        p = pd.read_parquet(ppath)
        p = p[p.is_eval]
        recent = p[p.fold == p.fold.max()]
        report["recent_wape"], report["recent_bias"] = wape(recent.y, recent.gbm), bias(recent.y, recent.gbm)
        report["backtest_wape"] = wape(p.y, p.gbm)
        if report["recent_wape"] > 1.15 * report["backtest_wape"]:
            reasons.append("recent WAPE more than 15% worse than backtest")
        if abs(report["recent_bias"]) > 0.10:
            reasons.append("recent absolute bias above 10%")
    report["retrain"], report["reasons"] = bool(reasons), reasons
    C.REPORTS.mkdir(exist_ok=True)
    (C.REPORTS / "drift.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
