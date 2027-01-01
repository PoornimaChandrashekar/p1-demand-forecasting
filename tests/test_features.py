import numpy as np
import pandas as pd

from forecast.data import load_weekly
from forecast.features import HISTORY, make_supervised
from forecast.metrics import bias, pinball, wape
from tests.make_synthetic import make


def frame(n=80):
    return pd.DataFrame({
        "store_id": "CA_1", "item_id": "A", "dept_id": "D", "cat_id": "C", "state_id": "CA",
        "week_idx": np.arange(n), "ds": pd.date_range("2011-01-29", periods=n, freq="W-SAT"),
        "sales": np.arange(n, dtype=float), "sell_price": 2.0, "n_event": 0, "snap_days": 3,
        "weekofyear": 1, "month": 1})


def test_future_sales_do_not_change_features_at_origin():
    a, b = frame(), frame()
    b.loc[b.week_idx > 60, "sales"] = 9999
    fa, fb = make_supervised(a), make_supervised(b)
    cols = HISTORY + ["lag_52", "price_rel"]
    pd.testing.assert_frame_equal(fa[fa.origin == 60][cols], fb[fb.origin == 60][cols])


def test_alignment_of_target_and_lags():
    s = make_supervised(frame())
    row = s[(s.origin == 60) & (s.h == 3)].iloc[0]
    assert row.y == 63 and row.lag_0 == 60 and row.lag_1 == 59 and row.lag_52 == 11
    assert row.mean_4 == np.mean([57, 58, 59, 60])


def test_metrics():
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [12, 12]) == 0.2
    assert pinball([10], [8], 0.9) == 1.8


def test_weekly_build(tmp_path):
    make(tmp_path, n_items=12, n_days=500)
    df = load_weekly(tmp_path)
    assert not df.duplicated(["store_id", "item_id", "week_idx"]).any()
    assert df.sell_price.notna().all()
    assert df.sales.isna().any()          # future weeks present for inference
