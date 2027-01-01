"""Conformal intervals (CQR) and hierarchical reconciliation (bottom-up and MinT-diagonal).

Both are calibrated only on folds earlier than the fold being scored.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu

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


def node_key(frame, cols, level):
    if not cols:
        return pd.Series(level, index=frame.index)
    key = pd.Series(level, index=frame.index)
    for c in cols:
        key = key + "|" + frame[c].astype(str)
    return key


def reconcile(pred, df):
    folds = origins(df)
    parts, resid = [], {}
    for fold, origin in enumerate(folds, 1):
        cur = pred[pred.fold == fold].copy()
        series_ids = cur[cur.h == 1][["store_id", "item_id", "dept_id", "cat_id"]].reset_index(drop=True)
        bottom = series_ids.store_id.astype(str) + "|" + series_ids.item_id.astype(str)
        n = len(bottom)
        # Summing matrix for the aggregate nodes
        names, blocks = [], []
        for level, cols in LEVELS.items():
            codes, uniq = pd.factorize(node_key(series_ids, cols, level))
            blocks.append(sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(len(uniq), n)))
            names += list(uniq)
        S_agg = sparse.vstack(blocks).tocsr()

        # Independent base forecasts for the aggregates (ETS on aggregated history)
        hist = df[df.week_idx <= origin]
        agg = pd.concat([hist.assign(unique_id=node_key(hist, cols, level))
                         .groupby(["unique_id", "ds"], as_index=False).sales.sum()
                         for level, cols in LEVELS.items()]).rename(columns={"sales": "y"})
        base_agg = ets_forecast(agg, C.H).set_index(["unique_id", "ds"]).ets

        S = sparse.vstack([S_agg, sparse.identity(n)]).tocsr()
        all_names = names + list(bottom)
        # Error variance per node from earlier folds, else the number of series under the node
        structural = np.asarray(S.sum(axis=1)).ravel()
        w = np.array([np.mean(resid[k]) if k in resid else s for k, s in zip(all_names, structural)])
        w = np.maximum(w, 0.1)
        Winv = sparse.diags(1 / w)
        solver = splu((S.T @ Winv @ S).tocsc())

        cur["uid"] = cur.store_id.astype(str) + "|" + cur.item_id.astype(str)
        for h, wk in cur.groupby("h"):
            wk = wk.set_index("uid").loc[bottom]
            ds = wk.ds.iloc[0]
            yhat = np.concatenate([
                base_agg.reindex([(k, ds) for k in names]).fillna(0).to_numpy(), wk.gbm.to_numpy()])
            actual = np.asarray(S @ wk.y.to_numpy()).ravel()
            mint = np.clip(solver.solve(S.T @ (Winv @ yhat)), 0, None)
            methods = {"unreconciled": yhat, "bottom_up": S @ wk.gbm.to_numpy(), "mint_diag": S @ mint}
            levels = [k.split("|")[0] for k in names] + ["item_store"] * n
            for m, f in methods.items():
                parts.append(pd.DataFrame({"fold": fold, "level": levels, "method": m,
                                           "y": actual, "f": np.asarray(f).ravel()}))
            for k, e in zip(all_names, (actual - yhat) ** 2):
                resid.setdefault(k, []).append(e)
    res = pd.concat(parts)
    res = res[res.fold > C.CAL_FOLDS]
    return pd.DataFrame([{"level": lv, "method": m, "wape": wape(g.y, g.f), "bias": bias(g.y, g.f)}
                         for (lv, m), g in res.groupby(["level", "method"], sort=False)])


def run():
    df = get_weekly()
    pred = pd.read_parquet(C.ART / "predictions.parquet")
    conformal(pred).to_parquet(C.ART / "predictions_conformal.parquet", index=False)
    table = reconcile(pred, df)
    table.to_csv(C.ART / "reconciliation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run()
