# Battery Dispatch Optimization (CAISO SP15)

Portfolio project for energy data science roles. Forecast California (CAISO) day-ahead
electricity prices, optimize a battery's charge/discharge schedule around each forecast,
and measure how much revenue each forecast would earn.

## Version 1 scope

- **Data:** CAISO day-ahead (DA) hourly prices for the SP15 trading hub, pulled with
  the `gridstatus` Python library, Pacific time. **2025 is the test year**
  (all results are reported on it). **2024 is history only**, so forecasts in early
  2025 have a full year behind them (`config.HISTORY_YEARS`; the backtest's
  `score_from` skips scoring those days).
- **Battery:** 1 MW power, 4 MWh energy (a 4-hour battery), 85% round-trip efficiency,
  cannot charge and discharge in the same hour.
- **Wear (degradation) cost:** $20 per MWh discharged (`config.WEAR_COST_PER_MWH`),
  in the optimizer's objective, not a constraint. Charged on discharge only, so each
  cycle counts once. No cycle cap. Fixed up front, not tuned on 2025. Basis: ~$150k/MWh
  to replace cells over ~6,000 cycles is ~$27/MWh; studies use ~$10-40. (User chose
  to bring this into Version 1, before LightGBM.)
- **Optimizer:** a mixed-integer linear program (MILP: an LP plus one yes/no
  charge-or-discharge switch per hour) that picks the best hourly schedule for a
  given price forecast, maximizing revenue minus wear. Each day starts and ends empty.
- **Forecasts compared:**
  1. Perfect foresight: uses actual prices. This is the ceiling.
  2. Naive: tomorrow's prices = today's prices.
  3. Classic time series model (statsmodels, e.g. SARIMA).
  4. LightGBM using lagged prices and calendar features.
- **Evaluation:** each schedule is chosen using its forecast, then paid at **actual**
  prices, minus wear on what it actually discharged.
- **Headline metric:** % of perfect-foresight **profit** (revenue minus wear) each
  forecast captures. Gross revenue is kept as a column too.

## Progress

Run everything from the project folder with `.venv/bin/python -m src.<script>`
(fetch/clean take `--year`, default 2025; backtest takes `--method perfect_foresight|naive|sarima|lightgbm`; run perfect_foresight
first, since the others are scored against its CSV);
then `src.compare` for the table and charts; tests with `.venv/bin/python -m pytest`. uv lives at `~/.local/bin/uv`.

| Step | Status | Where |
|---|---|---|
| 1. Environment (Python 3.11 via uv, `.venv`) | done | `requirements.txt` |
| 2. Download 2025 prices | done | `src/fetch_data.py` (retries; CAISO often hangs up) |
| 3. Clean into one hourly table | done | `src/clean_data.py` → `data/processed/prices_<year>.parquet` (2024 + 2025) |
| 4. Explore (duck curve, heatmap, spreads) | done | `src/explore.py`, `results/figures/01-04` |
| 5. Battery optimizer (MILP, cvxpy + HiGHS) | done | `src/optimizer.py` |
| 6. Perfect-foresight backtest | done (rerun with wear) | `src/backtest.py`, `src/plots.py`, `results/` |
| 7. Naive forecast (tomorrow = today) | done | `src/forecasts.py`, `results/backtest_naive.csv` |
| 8. SARIMA forecast | done | `src/forecasts.py`, `results/backtest_sarima.csv` (~5 min run) |
| 9. LightGBM forecast | done | `src/forecasts.py`, `results/backtest_lightgbm.csv` (~1 min run) |
| 10. Results table: % of perfect foresight, plus MAE | done | `src/compare.py` → `results/summary.csv`, figures 07-09 |
| 11. README for employers | **next** | include the formal MILP: objective and every constraint, in math notation (user asked) |

Key results so far (2025, with $20/MWh wear; profit = revenue minus wear):
- 2025 has 8,760 hours, 976 of them with negative prices (mostly Feb–May middays).
  2024 history: 8,784 hours, 1,169 negative.

| Forecast | Profit | % of perfect | Revenue | Wear | MAE $/MWh | Cycles/day |
|---|---|---|---|---|---|---|
| Perfect foresight | $25,972 | 100% | $47,548 | $21,575 | 0 | 0.80 |
| SARIMA | $23,889 | 92.0% | $47,009 | $23,120 | 5.97 | 0.86 |
| Naive | $23,429 | 90.2% | $45,005 | $21,575 | 6.21 | 0.80 |
| LightGBM | $23,324 | 89.8% | $46,278 | $22,954 | 6.06 | 0.85 |

- Wear roughly halves profit and cuts cycling from 1.3 to 0.8/day; perfect foresight
  now sits idle on 53 days. Before wear: ceiling $52,019, naive 95.9%, SARIMA 96.6%.
- Naive's wear equals perfect's exactly: naive runs yesterday's perfect plan, so it
  discharges the same total MWh, just a day late (a useful sanity check).
- Both forecasts struggle Sep–Dec (naive 31% in Dec; SARIMA loses money in Dec,
  -19%), when spreads are thin and a wrong guess costs wear for little revenue.
  SARIMA cycles more than perfect (wear $23,120), so it pays for mistaken trades.
- LightGBM finishes just below naive despite a lower MAE: it wins Jul and Oct but
  loses badly in Aug and Dec (-49%). Its inputs are only past prices, so it has
  little that naive lacks; the Version 2 inputs (load, solar/wind, gas) are what
  could separate it. Settings stay as fixed up front (no tuning on 2025).
- Daylight saving in naive (user's choice): match by clock hour; an hour missing
  yesterday takes yesterday's previous hour; a repeated hour uses the first one.

## Forecasting decisions (settled; don't reopen unless the user asks)

- **Walk-forward:** each day of 2025 is forecast using only earlier data, then the
  plan is paid at actual prices. `run_backtest(prices, forecast_fn)` in
  `src/backtest.py` does this and already hides the target day's prices.
- **No validation set in Version 1.** Pick sensible model settings up front, write
  them here, and don't tune them on 2025 results.
- **LightGBM:** rolling 365-day training window, retrained monthly.
- **SARIMA** (the user's choice, kept over linear regression): SARIMA(1,0,1)(1,1,1)24,
  one hourly model per day (user chose this over 24 per-hour models, because it
  sees links between neighbouring hours), 4-week rolling window, refit daily. Counts
  hours, not clock hours, so it is off by one hour on the 2 daylight-saving days.
  A failed fit falls back to naive for that day and is counted.
- **LightGBM settings:** library defaults (100 rounds, learning rate 0.1, 31 leaves),
  seed 0, L2 loss, native `lgb.train` (no scikit-learn). Each month's model trains
  on the 365 days before the 1st of that month; rows without a full prior week are
  dropped.
- **LightGBM features** (confirmed by the user and built):
  - Prices: same hour on D-1, D-2, D-7; 7-day average for that hour; D-1 daily
    mean, min and max.
  - Calendar: hour of day, day of week, month, US holiday flag.
  - Match "same hour on D-1" by (date, hour), not by shifting 24 rows; row shifts
    break on 23- and 25-hour days.
  - Excluded (leak): any price from day D.
- Comparison dispatch chart (figure 09): the best forecast vs the perfect plan on a
  typical day (its share of perfect nearest its median) and its worst day. SARIMA's
  worst, 2025-11-14: it expected a midday solar dip that never came, cycled, and
  lost $78 while perfect foresight stayed idle.

## Version 2 ideas (not in scope now)

- Multiple markets: co-optimize day-ahead with real-time energy and ancillary
  services (regulation, reserves), which compete for the same MW.
- Wear-cost sensitivity: rerun at $10 and $30/MWh for the README.
- More LightGBM inputs that are known day-ahead: CAISO load and solar/wind
  forecasts (via gridstatus), natural gas prices.
- A validation year (download 2023, tune on 2024, test on 2025).
- Bid-based market participation instead of a fixed self-schedule.

## Rules

- Python 3.11, with a virtual environment in `.venv`.
- Libraries: pandas, gridstatus, lightgbm, statsmodels, cvxpy (or scipy if simpler),
  matplotlib, pytest.
- Plain `.py` scripts in `src/`. No notebooks.
- Raw data goes in `data/raw/` and is never edited. Processed data goes in
  `data/processed/`. Git ignores both folders; the scripts rebuild them
  (`src.fetch_data`, then `src.clean_data`).
- Write a short pytest test for each data-cleaning and optimization function
  (tests live in `tests/`).
- **No leakage:** never use future information in features. Flag anything that
  could leak (see below).
- Never commit secrets. API keys go in `.env`, which git ignores.
- Explain domain concepts and each step in plain English before doing it, and ask
  before running commands.

## Leakage and domain notes (things to watch)

- **Forecast timing:** the DA market for day D clears on the morning of day D-1.
  A forecast for day D may only use data published before that point, which is
  DA prices through day D-1 (those were published on D-2). It may not use any
  prices from day D itself.
- **Lag features:** the smallest safe lag for an hourly DA price is 24 hours, i.e.
  the same hour on the previous day. A lag of 1 hour would leak.
- **Rolling statistics** must be computed only on past days (shift before rolling).
- **Train/test splits** must be by time (walk-forward), never random shuffles.
- **Scaling or fitting** anything (models, normalizers) only on training-period data.
- **Time zones:** CAISO runs on Pacific time. Daylight saving produces 23-hour and
  25-hour days, so don't assume every day has exactly 24 rows.
- **Negative prices:** CAISO often has negative midday prices in spring because of
  solar. A plain LP can "cheat" by charging and discharging at once to burn energy.
  Enforcing no-simultaneous charge/discharge strictly needs a binary variable (a MILP)
  or a check that confirms the LP solution never does both.
- **End-of-day state of charge:** fix the battery's ending charge level so the
  optimizer can't drain it at the end of every day for free.
