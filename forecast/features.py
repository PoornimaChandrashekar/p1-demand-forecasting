"""Leakage-safe features for direct multi-horizon forecasting.

A row means: standing at the end of week `origin`, forecast week `origin + h`.
Sales-based features use weeks <= origin only. Calendar and price for the target
week are used because a retailer plans them in advance (an assumption to state).
"""
import numpy as np
import pandas as pd

from . import config as C

IDS = ["store_id", "item_id"]
CATS = ["store_id", "item_id", "dept_id", "cat_id", "state_id"]
HISTORY = ["lag_0", "lag_1", "lag_2", "lag_3", "mean_4", "mean_13", "mean_26", "std_13",
           "max_13", "zero_share_13", "age", "price_origin"]
TARGET_WEEK = ["lag_52", "sell_price", "price_rel", "price_change", "n_event", "snap_days",
               "weekofyear", "month"]
FEATURES = CATS + ["h"] + HISTORY + TARGET_WEEK


def add_base(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(IDS + ["week_idx"]).reset_index(drop=True)
    g = df.groupby(IDS, observed=True)
    for k in range(4):
        df[f"lag_{k}"] = g.sales.shift(k)

    def roll(col, w, fn):
        return col.groupby([df.store_id, df.item_id], observed=True).transform(
            lambda s: getattr(s.rolling(w, min_periods=1), fn)())

    for w in (4, 13, 26):
        df[f"mean_{w}"] = roll(df.sales, w, "mean")
    df["std_13"] = roll(df.sales, 13, "std")
    df["max_13"] = roll(df.sales, 13, "max")
    df["zero_share_13"] = roll((df.sales == 0).astype(float), 13, "mean")
    df["age"] = g.cumcount()
    df["price_origin"] = df.sell_price
    # Promo proxy: price against the highest price of the last 13 weeks
    df["price_rel"] = df.sell_price / roll(df.sell_price, 13, "max")
    return df


def make_supervised(df: pd.DataFrame, horizon: int = C.H) -> pd.DataFrame:
    base = add_base(df)
    g = base.groupby(IDS, observed=True)
    frames = []
    for h in range(1, horizon + 1):
        x = base[CATS + HISTORY].copy()
        x["origin"] = base.week_idx
        x["h"] = h
        for c in ["week_idx", "ds", "sales", "sell_price", "price_rel", "n_event",
                  "snap_days", "weekofyear", "month"]:
            x[c] = g[c].shift(-h)
        x["lag_52"] = g.sales.shift(52 - h)
        x["price_change"] = x.sell_price / x.price_origin - 1
        frames.append(x[x.week_idx.notna()])
    out = pd.concat(frames, ignore_index=True)
    out["week_idx"] = out.week_idx.astype(int)
    return out.rename(columns={"sales": "y"})
