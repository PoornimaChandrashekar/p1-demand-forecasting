"""Fit final models on recent history and save what the API needs."""
import json

import polars as pl

from . import config as C
from .backtest import lgb_dataset, train_lgb
from .data import file_hash, get_weekly
from .features import add_base, test_frame, train_frame


def run():
    df = get_weekly()
    base = add_base(df)
    last = df.filter(pl.col("sales").is_not_null())["week_idx"].max()
    data = lgb_dataset(train_frame(base, last))
    mdir = C.ART / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    models = {"mean": train_lgb(data, "tweedie", tweedie_variance_power=1.1)}
    for a in C.QUANTILES:
        models[f"q{int(a * 100)}"] = train_lgb(data, "quantile", alpha=a)
    for name, m in models.items():
        m.save_model(str(mdir / f"{name}.txt"))
    test_frame(base, last).write_parquet(mdir / "inference.parquet")
    manifest = {"data_hash": file_hash(C.ART / "weekly.parquet"),
                "model_hashes": {n: file_hash(mdir / f"{n}.txt") for n in models},
                "last_actual_week": str(df.filter(pl.col("week_idx") == last)["ds"][0].date()),
                "stores": C.STORES, "n_items": C.N_ITEMS, "train_weeks": C.TRAIN_WEEKS,
                "max_train_rows": C.MAX_TRAIN_ROWS}
    (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    run()
