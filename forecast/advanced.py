"""Conformal intervals (CQR) and hierarchical reconciliation (bottom-up and MinT-diagonal).

Both are calibrated only on folds earlier than the fold being scored.
"""
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse

from . import config as C
from .backtest import ets_forecast, origins
from .data import get_weekly
from .metrics import bias, wape

LEVELS = {"total": [], "store": ["store_id"], "category": ["cat_id"],
          "department": ["dept_id"], "store_dept": ["store_id", "dept_id"]}


def conformal(pred, alpha=0.2):
    """Widen or shrink [q10, q90] using past errors, separately for slow and fast movers."""
    pred = pred.copy()
    pred["lo"], pred["hi"] = pred.q10, pred.q90
    for fold in range(2, pred.fold.max() + 1):
        for seg in ["slow", "fast"]:
            cal = pred[(pred.fold < fold) & (pred.velocity == seg)]
            if cal.empty:
                continue
            score = np.maximum(cal.q10 - cal.y, cal.y - cal.q90)
            level = min(1.0, np.ceil((len(cal) + 1) * (1 - alpha)) / len(cal))
            adj = np.quantile(score, level, method="higher")
            m = (pred.fold == fold) & (pred.velocity == seg)
            pred.loc[m, "lo"] = (pred.loc[m, "q10"] - adj).clip(lower=0)
            pred.loc[m, "hi"] = np.maximum(pred.loc[m, "q90"] + adj, pred.loc[m, "lo"])
    return pred


def node_expr(cols, level):
    if not cols:        # one node; built from a column so that it has one value per row
        return pl.col("store_id").is_not_null().replace_strict(
            True, level, return_dtype=pl.String).alias("unique_id")
    parts = [pl.lit(level)] + [pl.col(c).cast(pl.String) for c in cols]
    return pl.concat_str(parts, separator="|").alias("unique_id")


def mint_diag(yhat_agg, yhat_bottom, S_agg, w_agg, w_bottom):
    """MinT with diagonal W, written so that only an (n_aggregates)^2 system is solved.

    Same answer as S (S'W^-1 S)^-1 S'W^-1 yhat, but that form needs a dense
    30,490 x 30,490 matrix when there is a "total" node. Returns the bottom level.
    """
    gap = yhat_agg - S_agg @ yhat_bottom                       # incoherence
    M = (S_agg @ sparse.diags(w_bottom) @ S_agg.T).toarray() + np.diag(w_agg)
    lam = np.linalg.solve(M, gap)
    return yhat_bottom + w_bottom * (S_agg.T @ lam)


def reconcile(pred, df):
    folds = origins(df)
    parts, resid = [], {}
    for fold, origin in enumerate(folds, 1):
        cur = pred[pred.fold == fold].copy()
        cur["uid"] = cur.store_id + "|" + cur.item_id
        ids = cur[cur.h == 1][["uid", "store_id", "item_id", "dept_id", "cat_id"]].reset_index(drop=True)
        bottom = ids.uid.to_numpy()
        n = len(bottom)
        ids_pl = pl.from_pandas(ids)
        names, blocks = [], []
        for level, cols in LEVELS.items():
            key = ids_pl.select(node_expr(cols, level))["unique_id"].to_numpy()
            codes, uniq = pd.factorize(key)
            blocks.append(sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(len(uniq), n)))
            names += list(uniq)
        S_agg = sparse.vstack(blocks).tocsr()

        # Independent base forecasts for the aggregates (ETS on aggregated history)
        hist = df.filter((pl.col("week_idx") <= origin) & (pl.col("week_idx") > origin - C.TRAIN_WEEKS))
        agg = pl.concat([hist.group_by(node_expr(cols, level), "ds").agg(y=pl.col("sales").sum())
                         for level, cols in LEVELS.items()]).sort("unique_id", "ds").to_pandas()
        base_agg = ets_forecast(agg, C.H).set_index(["unique_id", "ds"]).ets

        # Error variance per node from earlier folds, else the number of series under the node
        def weights(keys, structural):
            w = [np.mean(resid[k]) if k in resid else v for k, v in zip(keys, structural)]
            return np.maximum(np.array(w, float), 0.1)
        w_agg = weights(names, np.asarray(S_agg.sum(axis=1)).ravel())
        w_bot = weights(bottom, np.ones(n))

        for h, wk in cur.groupby("h"):
            wk = wk.set_index("uid").loc[bottom]
            ds = wk.ds.iloc[0]
            agg_hat = base_agg.reindex([(k, ds) for k in names]).fillna(0).to_numpy()
            bot_hat, y = wk.gbm.to_numpy(), wk.y.to_numpy(float)
            adj = np.clip(mint_diag(agg_hat, bot_hat, S_agg, w_agg, w_bot), 0, None)
            actual = np.r_[S_agg @ y, y]
            yhat = np.r_[agg_hat, bot_hat]
            methods = {"unreconciled": yhat, "bottom_up": np.r_[S_agg @ bot_hat, bot_hat],
                       "mint_diag": np.r_[S_agg @ adj, adj]}
            levels = [k.split("|")[0] for k in names] + ["item_store"] * n
            for m, f in methods.items():
                parts.append(pd.DataFrame({"fold": fold, "level": pd.Categorical(levels),
                                           "method": m, "y": actual, "f": f}))
            for k, e in zip(list(names) + list(bottom), (actual - yhat) ** 2):
                resid.setdefault(k, []).append(e)
    res = pd.concat(parts)
    res = res[res.fold > C.CAL_FOLDS]
    return pd.DataFrame([{"level": lv, "method": m, "wape": wape(g.y, g.f), "bias": bias(g.y, g.f)}
                         for (lv, m), g in res.groupby(["level", "method"], sort=False, observed=True)])


def run():
    df = get_weekly()
    pred = pd.read_parquet(C.ART / "predictions.parquet")
    conformal(pred).to_parquet(C.ART / "predictions_conformal.parquet", index=False)
    table = reconcile(pred, df)
    table.to_csv(C.ART / "reconciliation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run()
