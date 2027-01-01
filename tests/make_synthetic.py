"""Small fake dataset with the M5 file layout, for tests and CI only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make(out, n_items=30, n_days=900, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2011-01-29", periods=n_days + 28)
    cal = pd.DataFrame({"date": dates, "d": [f"d_{i+1}" for i in range(len(dates))],
                        "wm_yr_wk": 11101 + np.arange(len(dates)) // 7})
    cal["event_name_1"] = np.where(rng.random(len(cal)) < 0.08, "Event", None)
    cal["event_name_2"] = None
    for s in ["CA", "TX", "WI"]:
        cal[f"snap_{s}"] = (dates.day <= 10).astype(int)
    cal.to_csv(out / "calendar.csv", index=False)
    sales, prices = [], []
    weeks = np.sort(cal.wm_yr_wk.unique())
    for state in ["CA", "TX", "WI"]:
        for i in range(n_items):
            cat = ["FOODS", "HOBBIES"][i % 2]
            item, store = f"{cat}_1_{i:03d}", f"{state}_1"
            start = 0 if i % 10 else len(weeks) - 30
            base = rng.gamma(1.0, 2.0)
            price = rng.uniform(1, 10)
            wp = np.where(rng.random(len(weeks)) < 0.08, price * 0.8, price)
            prices.append(pd.DataFrame({"store_id": store, "item_id": item,
                                        "wm_yr_wk": weeks[start:], "sell_price": wp[start:]}))
            wi = np.arange(n_days) // 7
            lam = base * (1 + 0.3 * np.sin(2 * np.pi * np.arange(n_days) / 365)) * (wp[wi] / price) ** -2
            y = rng.poisson(lam / 3) * (wi >= start)
            sales.append({"id": f"{item}_{store}", "item_id": item, "dept_id": f"{cat}_1",
                          "cat_id": cat, "store_id": store, "state_id": state,
                          **{f"d_{d+1}": int(v) for d, v in enumerate(y)}})
    pd.DataFrame(sales).to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.concat(prices).to_csv(out / "sell_prices.csv", index=False)


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "data")
