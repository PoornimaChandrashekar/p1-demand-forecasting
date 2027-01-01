"""Fit final models on all history and save what the API needs."""
import json

from . import config as C
from .backtest import train_lgb
from .data import file_hash, get_weekly
from .features import make_supervised


def run():
    df = get_weekly()
    sup = make_supervised(df)
    last = int(df.loc[df.sales.notna(), "week_idx"].max())
    train = sup[(sup.week_idx <= last) & sup.y.notna()]
    mdir = C.ART / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    models = {"mean": train_lgb(train, "tweedie", tweedie_variance_power=1.1)}
    for a in C.QUANTILES:
        models[f"q{int(a * 100)}"] = train_lgb(train, "quantile", alpha=a)
    for name, m in models.items():
        m.save_model(str(mdir / f"{name}.txt"))
    sup[sup.origin == last].to_parquet(mdir / "inference.parquet", index=False)
    manifest = {"data_hash": file_hash(C.ART / "weekly.parquet"),
                "model_hashes": {n: file_hash(mdir / f"{n}.txt") for n in models},
                "last_actual_week": str(df.loc[df.week_idx == last, "ds"].iloc[0].date()),
                "stores": C.STORES, "n_items": C.N_ITEMS}
    (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    run()
