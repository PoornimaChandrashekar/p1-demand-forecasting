"""Turn raw M5 daily files into one tidy weekly table (one row per store, item, week). Polars."""
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from . import config as C

IDS = ["store_id", "item_id"]
# integer codes used as model categoricals
CODES = {"store_id": "store_code", "item_id": "item_code", "dept_id": "dept_code",
         "cat_id": "cat_code", "state_id": "state_code"}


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


def load_weekly(data_dir=None) -> pl.DataFrame:
    d = Path(data_dir) if data_dir else find_data_dir()
    cal = pl.read_csv(d / "calendar.csv", try_parse_dates=True,
                      schema_overrides={"event_name_1": pl.String, "event_name_2": pl.String})
    meta_cols = list(CODES)
    header = pl.read_csv(d / "sales_train_evaluation.csv", n_rows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    sales = pl.read_csv(d / "sales_train_evaluation.csv", columns=meta_cols + day_cols,
                        schema_overrides={c: pl.Int32 for c in day_cols})
    if C.STORES != ["all"]:
        sales = sales.filter(pl.col("store_id").is_in(C.STORES))
    if C.N_ITEMS:
        items = sales["item_id"].unique().sort().to_numpy()
        keep = np.random.default_rng(C.SEED).choice(items, min(C.N_ITEMS, len(items)), replace=False)
        sales = sales.filter(pl.col("item_id").is_in(keep.tolist()))

    # Sum the days of each week side by side BEFORE going long (59M rows -> 8.5M).
    wk_days = (cal.filter(pl.col("d").is_in(day_cols)).group_by("wm_yr_wk", maintain_order=True)
               .agg("d").filter(pl.col("d").list.len() == 7))   # partial weeks are not actuals
    full = wk_days["wm_yr_wk"].to_list()
    weekly = sales.select(meta_cols + [
        pl.sum_horizontal(days).cast(pl.Float32).alias(str(wk))
        for wk, days in wk_days.iter_rows()])
    del sales
    codes = [pl.col(c).rank("dense").sub(1).cast(pl.Int32).alias(n) for c, n in CODES.items()]
    meta = weekly.select(meta_cols).with_columns(codes).with_row_index("sid")

    # Calendar at week level, including future weeks (known in advance)
    wk = (cal.group_by("wm_yr_wk").agg(
        ds=pl.col("date").min(), n_days=pl.len(),
        n_event=(pl.col("event_name_1").is_not_null().sum()
                 + pl.col("event_name_2").is_not_null().sum()),
        CA=pl.col("snap_CA").sum(), TX=pl.col("snap_TX").sum(), WI=pl.col("snap_WI").sum())
        .filter(pl.col("n_days") == 7).sort("ds").drop("n_days")
        .with_row_index("week_idx")
        .with_columns(pl.col("week_idx").cast(pl.Int32), pl.col("wm_yr_wk").cast(pl.Int32),
                      pl.col("ds").cast(pl.Datetime("ns"))))
    last = wk.filter(pl.col("wm_yr_wk") == full[-1])["week_idx"].item()
    future = wk.filter((pl.col("week_idx") > last) & (pl.col("week_idx") <= last + C.H))["wm_yr_wk"]

    long = (weekly.with_row_index("sid").drop(meta_cols)
            .unpivot(index="sid", variable_name="wm_yr_wk", value_name="sales")
            .with_columns(pl.col("wm_yr_wk").cast(pl.Int32)))
    fut = meta.select("sid").join(pl.DataFrame({"wm_yr_wk": future}), how="cross")
    long = pl.concat([long, fut.with_columns(sales=pl.lit(None, dtype=pl.Float32))])

    prices = pl.read_csv(d / "sell_prices.csv",
                         schema_overrides={"sell_price": pl.Float32, "wm_yr_wk": pl.Int32})
    prices = prices.join(meta.select("sid", *IDS), on=IDS).drop(IDS)

    df = (long.join(prices, on=["sid", "wm_yr_wk"], how="left")
          .join(wk, on="wm_yr_wk")
          .sort("sid", "week_idx")
          # Launch = first week with a price. Earlier zeros mean "not on shelf".
          .filter(pl.col("sell_price").is_not_null().cast(pl.Int8).cum_max().over("sid") == 1)
          # Forward-fill only: a missing price must not reveal that nothing sold that week.
          .with_columns(pl.col("sell_price").forward_fill().over("sid"))
          .join(meta, on="sid", how="left")
          .with_columns(
              snap_days=pl.when(pl.col("state_id") == "CA").then("CA")
                          .when(pl.col("state_id") == "TX").then("TX").otherwise("WI").cast(pl.Int8),
              n_event=pl.col("n_event").cast(pl.Int8),
              weekofyear=pl.col("ds").dt.week().cast(pl.Int8),
              month=pl.col("ds").dt.month().cast(pl.Int8))
          .drop("CA", "TX", "WI")
          # repeated strings are stored once as categoricals
          .with_columns(pl.col(meta_cols).cast(pl.Categorical))
          .sort("sid", "week_idx"))
    return df


def get_weekly(rebuild=False) -> pl.DataFrame:
    C.ART.mkdir(parents=True, exist_ok=True)
    path = C.ART / "weekly.parquet"
    if path.exists() and not rebuild:
        return pl.read_parquet(path)
    df = load_weekly()
    df.write_parquet(path)
    return df


if __name__ == "__main__":
    out = get_weekly(rebuild=True)
    print(out.shape, out["sid"].n_unique(), "series", out["ds"].min(), out["ds"].max())
    print(f"{out.estimated_size('mb'):,.0f} MB in memory")
