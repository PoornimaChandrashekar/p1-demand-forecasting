"""Leakage-safe features for direct multi-horizon forecasting (Polars).

A row means: standing at the end of week `origin`, forecast week `origin + h`.
Sales-based features use weeks <= origin only. Calendar and price for the target
week are used because a retailer plans them in advance (an assumption to state).
"""
import numpy as np
import polars as pl

from . import config as C
from .data import CODES

CATS = list(CODES.values())
HISTORY = ["lag_0", "lag_1", "lag_2", "lag_3", "mean_4", "mean_13", "mean_26", "std_13",
           "max_13", "zero_share_13", "age", "price_origin"]
TARGET_WEEK = ["lag_52", "sell_price", "price_rel", "price_change", "n_event", "snap_days",
               "weekofyear", "month"]
FEATURES = CATS + ["h"] + HISTORY + TARGET_WEEK
KEEP = ["sid", "store_id", "item_id", "dept_id", "cat_id", "state_id", *CATS]


def add_base(df: pl.DataFrame) -> pl.DataFrame:
    """Features known at each week. Input must have one row per series per week."""
    s = pl.col("sales")
    f32 = pl.Float32
    return df.sort("sid", "week_idx").with_columns(
        [s.shift(k).over("sid").alias(f"lag_{k}") for k in range(4)]
        + [s.rolling_mean(w, min_samples=1).over("sid").cast(f32).alias(f"mean_{w}")
           for w in (4, 13, 26)]
        + [s.rolling_std(13, min_samples=1).over("sid").cast(f32).alias("std_13"),
           s.rolling_max(13, min_samples=1).over("sid").alias("max_13"),
           (s == 0).cast(f32).rolling_mean(13, min_samples=1).over("sid").cast(f32)
           .alias("zero_share_13"),
           pl.int_range(pl.len()).over("sid").cast(pl.Int32).alias("age"),
           pl.col("sell_price").alias("price_origin"),
           # Promo proxy: price against the highest price of the last 13 weeks
           (pl.col("sell_price") / pl.col("sell_price").rolling_max(13, min_samples=1).over("sid"))
           .cast(f32).alias("price_rel")])


def horizon_frame(base: pl.DataFrame, h: int) -> pl.DataFrame:
    """One row per (series, origin) for horizon h. Built on demand to save memory."""
    target = ["week_idx", "ds", "sales", "sell_price", "price_rel", "n_event", "snap_days",
              "weekofyear", "month"]
    return (base.select(
        KEEP + [c for c in HISTORY]
        + [pl.col("week_idx").alias("origin"), pl.lit(h, dtype=pl.Int8).alias("h")]
        + [pl.col(c).shift(-h).over("sid").alias(c) for c in target]
        + [pl.col("sales").shift(52 - h).over("sid").alias("lag_52")])
        .filter(pl.col("week_idx").is_not_null())
        .with_columns(price_change=pl.col("sell_price") / pl.col("price_origin") - 1)
        .rename({"sales": "y"}))


def make_supervised(df: pl.DataFrame, horizon: int = C.H) -> pl.DataFrame:
    """All horizons at once. Fine for tests and samples; the pipeline avoids it at full scale."""
    base = add_base(df)
    return pl.concat([horizon_frame(base, h) for h in range(1, horizon + 1)])


def train_frame(base: pl.DataFrame, origin: int) -> pl.DataFrame:
    """Rows whose target was already observed at `origin`, recent history only, sampled."""
    per_h = C.MAX_TRAIN_ROWS // C.H
    parts = []
    for h in range(1, C.H + 1):
        part = horizon_frame(base, h).filter(
            pl.col("y").is_not_null() & (pl.col("week_idx") <= origin)
            & (pl.col("week_idx") > origin - C.TRAIN_WEEKS))
        if part.height > per_h:
            part = part.sample(per_h, seed=C.SEED + h)
        parts.append(part.select(FEATURES + ["y", "week_idx"]))
    return pl.concat(parts)


def test_frame(base: pl.DataFrame, origin: int) -> pl.DataFrame:
    return pl.concat([horizon_frame(base, h).filter(pl.col("origin") == origin)
                      for h in range(1, C.H + 1)])


def matrix(frame) -> np.ndarray:
    """float32 feature matrix. Accepts Polars or pandas; missing values become NaN."""
    if isinstance(frame, pl.DataFrame):
        return frame.select(pl.col(FEATURES).cast(pl.Float32)).to_numpy()
    return frame[FEATURES].to_numpy(np.float32)
