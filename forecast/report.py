"""Write reports/results.md and the chart used in the LinkedIn post."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .metrics import bias, inventory_cost, pinball, rmse, wape


def table(frame, models):
    rows = []
    for m in models:
        inv = inventory_cost(frame, m)
        gp = (frame[m] * frame.sell_price).sum() / (frame.y * frame.sell_price).sum() - 1
        rows.append({"model": m, "WAPE": wape(frame.y, frame[m]), "bias": bias(frame.y, frame[m]),
                     "RMSE": rmse(frame.y, frame[m]), "profit_fcst_error": gp,
                     "inv_cost": inv["total_cost"], "fill_rate": inv["fill_rate"]})
    return pd.DataFrame(rows)


def run():
    C.REPORTS.mkdir(exist_ok=True)
    pred = pd.read_parquet(C.ART / "predictions_conformal.parquet")
    models = ["snaive", "ma4", "ets", "gbm"]
    npath = C.ART / "neural_predictions.parquet"
    if npath.exists():
        nn = pd.read_parquet(npath)
        pred["unique_id"] = pred.store_id.astype(str) + "|" + pred.item_id.astype(str)
        pred = pred.merge(nn, on=["fold", "unique_id", "ds"], how="left")
        models += ["lstm", "nbeats"]
    ev = pred[pred.is_eval].copy()
    if npath.exists():                                  # compare on identical rows only
        ev = ev.dropna(subset=["lstm", "nbeats"])
        ev[["lstm", "nbeats"]] = ev[["lstm", "nbeats"]].clip(lower=0)

    md = [f"# Backtest results\n\n{ev.fold.nunique()} rolling windows of {C.H} weeks, "
          f"{len(ev):,} forecasts. Negative bias = under-forecast.\n"]
    md += ["## Overall\n", table(ev, models).to_markdown(index=False, floatfmt=".3f")]
    md += ["\n## Order-up-to GBM quantile (the recommended decision rule)\n",
           table(ev, ["q50", "q75", "q90"]).to_markdown(index=False, floatfmt=".3f")]
    by_fold = pd.DataFrame([{"fold": f, **{m: wape(g.y, g[m]) for m in models}}
                            for f, g in ev.groupby("fold")])
    md += ["\n## WAPE by window\n", by_fold.to_markdown(index=False, floatfmt=".3f")]

    segs = {"all": ev, "slow movers": ev[ev.velocity == "slow"], "fast movers": ev[ev.velocity == "fast"],
            "new items (<26 wk)": ev[ev.is_new], "promo (price cut)": ev[ev.is_promo],
            "event weeks": ev[ev.is_event]}
    seg = pd.DataFrame([{"segment": k, "rows": len(g), **{f"{m}_wape": wape(g.y, g[m]) for m in models},
                         "gbm_bias": bias(g.y, g.gbm)} for k, g in segs.items() if len(g)])
    md += ["\n## Segments\n", seg.to_markdown(index=False, floatfmt=".3f")]

    pin = pd.DataFrame([{"quantile": a, "pinball": pinball(ev.y, ev[f"q{int(a*100)}"], a),
                         "share_of_actuals_at_or_below": (ev.y <= ev[f"q{int(a*100)}"]).mean()}
                        for a in C.QUANTILES])
    md += ["\n## Pinball loss\n", pin.to_markdown(index=False, floatfmt=".3f")]
    cov = pd.DataFrame([{"segment": k, "raw_coverage": ((g.y >= g.q10) & (g.y <= g.q90)).mean(),
                         "conformal_coverage": ((g.y >= g.lo) & (g.y <= g.hi)).mean(),
                         "raw_width": (g.q90 - g.q10).mean(), "conformal_width": (g.hi - g.lo).mean()}
                        for k, g in segs.items() if len(g)])
    md += ["\n## 80% interval coverage\n", cov.to_markdown(index=False, floatfmt=".3f")]
    rec = pd.read_csv(C.ART / "reconciliation.csv")
    md += ["\n## Hierarchical reconciliation\n", rec.to_markdown(index=False, floatfmt=".3f")]
    (C.REPORTS / "results.md").write_text("\n".join(md))

    ax = seg.set_index("segment")[[f"{m}_wape" for m in models]].rename(
        columns=lambda c: c.replace("_wape", "")).plot.bar(figsize=(10, 5), width=0.8)
    ax.set_ylabel("WAPE (lower is better)")
    ax.set_title("Weekly SKU-store forecast error by segment")
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(C.REPORTS / "wape_by_segment.png", dpi=160)
    print("\n".join(md))


if __name__ == "__main__":
    run()
