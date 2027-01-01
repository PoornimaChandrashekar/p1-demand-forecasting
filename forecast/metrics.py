import numpy as np
import pandas as pd

from . import config as C


def wape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return np.abs(y - f).sum() / max(y.sum(), 1e-9)


def bias(y, f):
    """Positive = over-forecast."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return (f - y).sum() / max(y.sum(), 1e-9)


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(f, float)) ** 2)))


def pinball(y, f, q):
    d = np.asarray(y, float) - np.asarray(f, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def inventory_cost(pred: pd.DataFrame, col: str, margin=C.MARGIN, holding=C.HOLDING):
    """Weekly order-up-to simulation with lost sales and carry-over stock.

    Simplifications: zero lead time, starts empty in each window, order-up-to = `col`.
    """
    keys = ["fold", "store_id", "item_id"]
    stock, rows = {}, []
    for h, wk in pred.sort_values("h").groupby("h", sort=True):
        idx = pd.MultiIndex.from_frame(wk[keys].astype(str))
        prev = stock.get("s", pd.Series(dtype=float))
        on_hand = prev.reindex(idx).fillna(0).to_numpy() if len(prev) else np.zeros(len(wk))
        level = np.ceil(np.clip(wk[col].to_numpy(float), 0, None))
        avail = np.maximum(on_hand, level)
        demand, price = wk.y.to_numpy(float), wk.sell_price.to_numpy(float)
        left = np.maximum(avail - demand, 0)
        lost = np.maximum(demand - avail, 0)
        stock["s"] = pd.Series(left, index=idx)
        rows.append(((left * price * holding).sum(), (lost * price * margin).sum(),
                     lost.sum(), demand.sum()))
    hold, short, lost, demand = np.sum(rows, axis=0)
    return {"holding_cost": hold, "lost_margin": short, "total_cost": hold + short,
            "fill_rate": 1 - lost / max(demand, 1e-9)}
