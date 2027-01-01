"""Seasonality, trend, intermittency and outliers, saved to reports/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data import get_weekly


def demand_class(s: pd.Series) -> str:
    """Syntetos-Boylan classes from demand interval (ADI) and size variability (CV squared)."""
    nz = s[s > 0]
    if len(nz) < 2:
        return "too_sparse"
    adi, cv2 = len(s) / len(nz), (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def run():
    C.REPORTS.mkdir(exist_ok=True)
    df = get_weekly()
    df = df[df.sales.notna()]
    total = df.groupby("ds").sales.sum()

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax[0, 0].plot(total, label="weekly")
    ax[0, 0].plot(total.rolling(52, center=True).mean(), label="52-week mean")
    ax[0, 0].set_title("Trend")
    ax[0, 0].legend()
    season = df.groupby(["ds", "cat_id"], observed=True).sales.sum().reset_index()
    season["week"] = season.ds.dt.isocalendar().week.astype(int)
    season["idx"] = season.sales / season.groupby("cat_id", observed=True).sales.transform("mean")
    season.pivot_table(index="week", columns="cat_id", values="idx", observed=True).plot(ax=ax[0, 1])
    ax[0, 1].set_title("Seasonal index by category")
    classes = df.groupby(["store_id", "item_id"], observed=True).sales.apply(demand_class)
    classes.value_counts().plot.bar(ax=ax[1, 0], title="Demand classes (series count)")

    # Outliers: robust z-score against a trailing window (past data only)
    g = df.groupby(["store_id", "item_id"], observed=True).sales
    med = g.transform(lambda s: s.shift().rolling(13, min_periods=8).median())
    mad = (df.sales - med).abs().groupby([df.store_id, df.item_id], observed=True).transform(
        lambda s: s.shift().rolling(13, min_periods=8).median())
    z = (df.sales - med) / (1.4826 * mad + 1)
    out = df.assign(z=z)[z > 5]
    out.sort_values("z", ascending=False).head(100).to_csv(C.REPORTS / "outliers.csv", index=False)
    ax[1, 1].hist(g.apply(lambda s: np.mean(s == 0)), bins=20)
    ax[1, 1].set_title("Share of zero weeks per series")
    plt.tight_layout()
    plt.savefig(C.REPORTS / "eda.png", dpi=150)
    print(classes.value_counts(normalize=True).round(3))
    print(f"Outlier weeks flagged: {len(out):,} ({len(out) / len(df):.2%})")


if __name__ == "__main__":
    run()
