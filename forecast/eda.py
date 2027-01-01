"""Seasonality, trend, intermittency and outliers, saved to reports/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from . import config as C
from .data import get_weekly


def demand_classes(df: pl.DataFrame) -> pl.DataFrame:
    """Syntetos-Boylan classes from demand interval (ADI) and size variability (CV squared)."""
    nz = pl.col("sales").filter(pl.col("sales") > 0)
    stats = df.group_by("sid").agg(weeks=pl.len(), n=nz.len(), cv2=(nz.std() / nz.mean()) ** 2,
                                   zero_share=(pl.col("sales") == 0).mean())
    adi = pl.col("weeks") / pl.col("n")
    low_cv = pl.col("cv2") < 0.49
    return stats.with_columns(
        demand=pl.when(pl.col("n") < 2).then(pl.lit("too_sparse"))
        .when((adi < 1.32) & low_cv).then(pl.lit("smooth"))
        .when(adi < 1.32).then(pl.lit("erratic"))
        .when(low_cv).then(pl.lit("intermittent"))
        .otherwise(pl.lit("lumpy")))


def run():
    C.REPORTS.mkdir(exist_ok=True)
    df = get_weekly().filter(pl.col("sales").is_not_null())
    total = df.group_by("ds").agg(pl.col("sales").sum()).sort("ds").to_pandas().set_index("ds").sales

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax[0, 0].plot(total, label="weekly")
    ax[0, 0].plot(total.rolling(52, center=True).mean(), label="52-week mean")
    ax[0, 0].set_title("Trend")
    ax[0, 0].legend()
    season = (df.group_by("ds", "cat_id").agg(pl.col("sales").sum())
              .with_columns(week=pl.col("ds").dt.week(),
                            idx=pl.col("sales") / pl.col("sales").mean().over("cat_id")).to_pandas())
    season["cat_id"] = season.cat_id.astype(str)
    season.pivot_table(index="week", columns="cat_id", values="idx").plot(ax=ax[0, 1])
    ax[0, 1].set_title("Seasonal index by category")
    classes = demand_classes(df)
    counts = classes["demand"].value_counts(sort=True)
    ax[1, 0].bar(counts["demand"].to_list(), counts["count"].to_list())
    ax[1, 0].set_title("Demand classes (series count)")

    # Outliers: robust z-score against a trailing window (past data only)
    def trailing_median(col):
        return pl.col(col).shift().rolling_median(13, min_samples=8).over("sid")

    out = (df.sort("sid", "week_idx")
           .with_columns(med=trailing_median("sales"))
           .with_columns(dev=(pl.col("sales") - pl.col("med")).abs())
           .with_columns(mad=trailing_median("dev"))
           .with_columns(z=(pl.col("sales") - pl.col("med")) / (1.4826 * pl.col("mad") + 1))
           .filter(pl.col("z") > 5))
    (out.sort("z", descending=True).head(100)
     .select("store_id", "item_id", "ds", "sales", "med", "sell_price", "n_event", "z")
     .write_csv(C.REPORTS / "outliers.csv"))
    ax[1, 1].hist(classes["zero_share"].to_numpy(), bins=20)
    ax[1, 1].set_title("Share of zero weeks per series")
    plt.tight_layout()
    plt.savefig(C.REPORTS / "eda.png", dpi=150)
    print(counts.with_columns(share=(pl.col("count") / classes.height).round(3)))
    print(f"Outlier weeks flagged: {out.height:,} ({out.height / df.height:.2%})")


if __name__ == "__main__":
    run()
