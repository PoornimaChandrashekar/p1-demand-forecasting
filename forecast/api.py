"""uvicorn forecast.api:app --port 8000"""
import json
from functools import lru_cache
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from . import config as C
from .features import FEATURES

app = FastAPI(title="SKU-store weekly demand forecast")


@lru_cache
def load():
    mdir = C.ART / "models"
    names = ["mean"] + [f"q{int(a * 100)}" for a in C.QUANTILES]
    return ({n: lgb.Booster(model_file=str(mdir / f"{n}.txt")) for n in names},
            pd.read_parquet(mdir / "inference.parquet"),
            json.loads((mdir / "manifest.json").read_text()))


@app.get("/health")
def health():
    return {"status": "ok", **load()[2]}


@app.get("/forecast")
def forecast(store_id: str, item_id: str, price: Optional[float] = Query(None, gt=0)):
    """`price` is an optional what-if price applied to all forecast weeks."""
    models, data, _ = load()
    x = data[(data.store_id.astype(str) == store_id) & (data.item_id.astype(str) == item_id)]
    x = x.sort_values("h").copy()
    if x.empty:
        raise HTTPException(404, "Unknown store/item")
    if price is not None:
        ref = x.sell_price / x.price_rel
        x["sell_price"] = price
        x["price_rel"] = np.minimum(price / ref, 1.0)
        x["price_change"] = price / x.price_origin - 1
    mean = np.clip(models["mean"].predict(x[FEATURES]), 0, None)
    q = np.sort(np.clip(np.column_stack(
        [models[f"q{int(a * 100)}"].predict(x[FEATURES]) for a in C.QUANTILES]), 0, None), axis=1)
    weeks = []
    for i, row in enumerate(x.itertuples()):
        quant = {f"q{int(a * 100)}": round(float(q[i, j]), 2) for j, a in enumerate(C.QUANTILES)}
        weeks.append({"week_start": str(row.ds.date()), "forecast": round(float(mean[i]), 2),
                      **quant, "order_up_to": int(np.ceil(q[i, C.QUANTILES.index(C.SERVICE_Q)])),
                      "expected_gross_profit": round(float(mean[i] * row.sell_price * C.MARGIN), 2)})
    return {"store_id": store_id, "item_id": item_id, "weeks": weeks}
