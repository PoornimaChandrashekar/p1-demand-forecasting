"""Turn raw M5 daily files into one tidy weekly table (one row per store, item, week)."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

FILES = ["calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv"]
IDS = ["store_id", "item_id"]


def find_data_dir() -> Path:
    roots = [C.DATA_DIR] if C.DATA_DIR else ["data", "/kaggle/input"]
    for root in roots:
        for hit in Path(root).rglob("sales_train_evaluation.csv"):
            return hit.parent
    raise FileNotFoundError("M5 files not found. Attach the competition data or set DATA_DIR.")


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_weekly(data_dir=None) -> pd.DataFrame:
    d = Path(data_dir) if data_dir else find_data_dir()
    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"])
    sales = pd.read_csv(d / "sales_train_evaluation.csv")
    prices = pd.read_csv(d / "sell_prices.csv")

    sales = sales[sales.store_id.isin(C.STORES)]
    if C.N_ITEMS:
        items = np.sort(sales.item_id.unique())
        rng = np.random.default_rng(C.SEED)
        keep = rng.choice(items, min(C.N_ITEMS, len(items)), replace=False)
        sales = sales[sales.item_id.isin(keep)]

    # Daily wide to weekly wide. A week with fewer than 7 observed days is not an actual.
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    wk_of_day = cal.set_index("d").loc[day_cols, "wm_yr_wk"]
    full = wk_of_day.value_counts()
    full = sorted(full[full == 7].index)
    weekly = sales[day_cols].T.groupby(wk_of_day).sum().T[full]
    meta = sales[["item_id", "dept_id", "cat_id", "store_id", "state_id"]]
    long = pd.concat([meta, weekly], axis=1).melt(
        id_vars=list(meta.columns), var_name="wm_yr_wk", value_name="sales")
    long["wm_yr_wk"] = long.wm_yr_wk.astype(int)

    # Calendar at week level, including future weeks (known in advance)
    cal["n_event"] = cal.event_name_1.notna().astype(int) + cal.event_name_2.notna().astype(int)
    wk = cal.groupby("wm_yr_wk").agg(
        ds=("date", "min"), n_days=("date", "size"), n_event=("n_event", "sum"),
        snap_CA=("snap_CA", "sum"), snap_TX=("snap_TX", "sum"), snap_WI=("snap_WI", "sum")).reset_index()
    wk = wk[wk.n_days == 7].sort_values("ds").reset_index(drop=True)
    wk["week_idx"] = np.arange(len(wk))

    last = wk.loc[wk.wm_yr_wk == full[-1], "week_idx"].item()
    future = wk[(wk.week_idx > last) & (wk.week_idx <= last + C.H)].wm_yr_wk
    fut = meta.merge(pd.DataFrame({"wm_yr_wk": future}), how="cross")
    fut["sales"] = np.nan
    df = pd.concat([long, fut], ignore_index=True)

    df = df.merge(wk.drop(columns="n_days"), on="wm_yr_wk")
    df["snap_days"] = 0
    for s in ["CA", "TX", "WI"]:
        df.loc[df.state_id == s, "snap_days"] = df.loc[df.state_id == s, f"snap_{s}"]
    df = df.drop(columns=["snap_CA", "snap_TX", "snap_WI"])

    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df = df.sort_values(IDS + ["week_idx"]).reset_index(drop=True)
    # Launch = first week with a price. Earlier zeros mean "not on shelf", not "no demand".
    launched = df.sell_price.notna().groupby([df.store_id, df.item_id]).cummax()
    df = df[launched].copy()
    # Forward-fill only: a missing price must not reveal that nothing sold that week.
    df["sell_price"] = df.groupby(IDS).sell_price.ffill()
    df["weekofyear"] = df.ds.dt.isocalendar().week.astype(int)
    df["month"] = df.ds.dt.month
    for c in ["store_id", "item_id", "dept_id", "cat_id", "state_id"]:
        df[c] = df[c].astype("category")
    return df.reset_index(drop=True)


def get_weekly(rebuild=False) -> pd.DataFrame:
    C.ART.mkdir(parents=True, exist_ok=True)
    path = C.ART / "weekly.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    df = load_weekly()
    df.to_parquet(path, index=False)
    return df


if __name__ == "__main__":
    out = get_weekly(rebuild=True)
    print(out.shape, out.ds.min(), out.ds.max())
    print(out.head())
