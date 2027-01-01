# Weekly demand forecasting for store ordering

Part 1 is the one-page summary. Part 2 gives the background.

## Part 1. Executive summary

**Problem.** Stores decide every week how much of each product to hold. Too little loses sales and
disappoints shoppers; too much ties up cash and leads to waste or markdowns.

**What was built.** A 4-week forecast for each of 30,490 product-store combinations, with a likely
range and a suggested order-up-to level.

**Test.** Four separate 4-week periods, each forecast using only data available at that time.

| Method | Forecast error (WAPE) | Bias | Fill rate, no buffer |
|---|---|---|---|
| Same week last year | 62.5% | -12.2% | 63.8% |
| 4-week average | 39.1% | -3.0% | 80.6% |
| ETS (best simple method) | 38.1% | -4.1% | 81.3% |
| **LightGBM (chosen)** | **37.0%** | **-3.2%** | **82.1%** |

**Result.** The model's error is about 3% lower than ETS (1.1 points), in all four periods. Ordering
to its upper estimate (q75) filled 90.3% of demand at about 6% lower simulated cost than ETS with a
tuned safety buffer (87.7% fill).

**Recommendation.** Pilot in one store for 8 weeks beside current ordering, with real lead times and
costs, before any rollout.

## Part 2. Background

### The data
The data comes from the M5 Forecasting competition, run on Kaggle from March to June 2020 using sales
data provided by Walmart.

- 3,049 products in 3 categories (Foods, Hobbies, Household) and 7 departments.
- 10 stores in 3 US states: California (4), Texas (3) and Wisconsin (3).
- Daily unit sales from January 2011; this project uses actuals to May 2016, added up to weeks.
- Weekly selling prices per store and product.
- A calendar of events (such as Super Bowl, Valentine's Day and Orthodox Easter) and SNAP days,
  when US food-assistance benefits can be used.

The data does **not** contain stock levels, deliveries, product costs, margins or a promotion flag.

### The hierarchy
Ordering happens at product-store level, while budgets and capacity are planned on totals.

```mermaid
flowchart TD
    T["Total: all 10 stores"] --> S["3 states"] --> ST["10 stores"] --> SD["Store and department"] --> SKU["30,490 product-store series"]
```

The competition scored 42,840 series across 12 levels of aggregation. This project forecasts the
30,490 lowest-level series and checks a smaller set of levels above them.

### How this differs from the competition
| | M5 competition | This project |
|---|---|---|
| Time step | Daily | Weekly |
| Horizon | 28 days | 4 weeks |
| Main measure | Weighted RMSSE | WAPE, bias, pinball loss, inventory cost |
| Goal | Rank forecast accuracy | Support an ordering decision |

The scores here therefore cannot be compared with the competition leaderboard.

### What the sales patterns show
- **Growth.** Total weekly units rose from under 200,000 in early 2011 to about 300,000 in 2016.
  New product launches were not separated from growth in existing products.
- **Seasonality.** All three categories dip around week 51.
- **Uneven demand.** 52% of series sell smoothly, 33% intermittently (many weeks with no sale),
  8% are lumpy and 7% erratic.
- **Unusual weeks.** About 1.1% of series-weeks were flagged as sharp spikes. They were kept.

### Why these measures
- **WAPE:** total miss as a share of units sold.
- **Bias:** whether ordering would run systematically low or high.
- **Fill rate:** share of demand met from stock.
- **Inventory cost:** lost margin on missed sales plus the cost of leftover stock.

### Where the model is weak
| Group | Error (WAPE) | Bias | Meaning |
|---|---|---|---|
| Slow sellers | 78% | -15% | 31% of forecasts, 6% of units; use with planner review |
| Price-cut weeks | 42% | -10% | Promotions would be under-ordered on average |
| Items under 26 weeks old | 42% | -10% | Small group (1,448 forecasts) |
| Items with no history | not tested | not tested | Needs a lookalike rule |

At higher levels errors are much smaller when item forecasts are added up: 3.3% for the total,
4.6% by store and 3.9% by category.

### Assumptions and risks
- Margin 30% of price and weekly holding cost 10% of price. Different values change the best order level.
- No lead time, pack sizes or shelf limits; each test period starts with empty stock.
- Future prices and events are known when forecasting.
- Recorded sales stand in for demand, so past stockouts may pull forecasts down.
- Costs are simulated. They are not observed savings.
- The data ends in 2016, so this shows a method and not current Walmart performance.

### Proposed pilot
| Question | Measure |
|---|---|
| Are shelves fuller? | Fill rate, stockout weeks |
| Is stock under control? | Leftover units, waste, markdowns |
| Can planners trust it? | Bias, number of manual overrides |
| Does it hold for hard cases? | Slow sellers and price-cut weeks, reported separately |

Agree the success thresholds with the store team before the pilot starts.

## Sources
- Competition and data: https://www.kaggle.com/competitions/m5-forecasting-accuracy
- University of Nicosia, M5 overview: https://www.unic.ac.cy/iff/research/forecasting/m5-competition/
- Makridakis, Spiliotis and Assimakopoulos, M5 Accuracy results:
  https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf
- Results in this document: the full run of this project (`reports/results.md`).
