import numpy as np
import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal
from scipy import sparse

from forecast.advanced import mint_diag
from forecast.data import load_weekly
from forecast.features import HISTORY, make_supervised
from forecast.metrics import bias, pinball, wape
from tests.make_synthetic import make


def frame(n=80):
    return pl.DataFrame({
        "sid": 0, "store_id": "CA_1", "item_id": "A", "dept_id": "D", "cat_id": "C",
        "state_id": "CA", "store_code": 0, "item_code": 0, "dept_code": 0, "cat_code": 0,
        "state_code": 0, "week_idx": np.arange(n),
        "ds": pd.date_range("2011-01-29", periods=n, freq="W-SAT"),
        "sales": np.arange(n, dtype=np.float32), "sell_price": 2.0, "n_event": 0, "snap_days": 3,
        "weekofyear": 1, "month": 1})


def test_future_sales_do_not_change_features_at_origin():
    a = frame()
    b = a.with_columns(sales=pl.when(pl.col("week_idx") > 60).then(9999.0).otherwise("sales"))
    cols = HISTORY + ["lag_52", "price_rel"]
    at_origin = [make_supervised(x).filter(pl.col("origin") == 60).select(cols) for x in (a, b)]
    assert_frame_equal(*at_origin)


def test_alignment_of_target_and_lags():
    s = make_supervised(frame())
    row = s.filter((pl.col("origin") == 60) & (pl.col("h") == 3)).row(0, named=True)
    assert row["y"] == 63 and row["lag_0"] == 60 and row["lag_1"] == 59 and row["lag_52"] == 11
    assert row["mean_4"] == np.mean([57, 58, 59, 60])


def test_series_do_not_mix():
    two = pl.concat([frame(), frame().with_columns(sid=pl.lit(1, dtype=frame().schema["sid"]),
                                                   sales=pl.col("sales") + 1000)])
    s = make_supervised(two).filter((pl.col("sid") == 1) & (pl.col("origin") == 0))
    assert s["lag_1"].null_count() == s.height and s["mean_13"].min() == 1000


def test_mint_matches_textbook_formula():
    rng = np.random.default_rng(0)
    S_agg = sparse.csr_matrix(np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], float))
    S = np.vstack([S_agg.toarray(), np.eye(4)])
    yhat, w = rng.uniform(1, 9, 7), rng.uniform(0.5, 3, 7)
    Wi = np.diag(1 / w)
    expected = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi @ yhat)
    got = mint_diag(yhat[:3], yhat[3:], S_agg, w[:3], w[3:])
    np.testing.assert_allclose(got, expected)


def test_metrics():
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [12, 12]) == 0.2
    assert pinball([10], [8], 0.9) == 1.8


def test_weekly_build(tmp_path):
    make(tmp_path, n_items=12, n_days=500)
    df = load_weekly(tmp_path)
    assert not df.select("sid", "week_idx").is_duplicated().any()
    assert df["sell_price"].null_count() == 0
    assert df["sales"].null_count() > 0      # future weeks present for inference
