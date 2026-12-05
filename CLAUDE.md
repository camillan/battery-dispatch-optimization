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
- **Optimizer:** a mixed-integer linear program (MILP: an LP plus one yes/no
  charge-or-discharge switch per hour) that picks the best hourly schedule for a
  given price forecast. Each day starts and ends empty.
- **Forecasts compared:**
  1. Perfect foresight: uses actual prices. This is the ceiling.
  2. Naive: tomorrow's prices = today's prices.
  3. Classic time series model (statsmodels, e.g. SARIMA).
  4. LightGBM using lagged prices and calendar features.
- **Evaluation:** each schedule is chosen using its forecast, then paid at **actual**
  prices.
- **Headline metric:** % of perfect-foresight revenue each forecast captures.

## Progress

Run everything from the project folder with `.venv/bin/python -m src.<script>`
(fetch/clean take `--year`, default 2025; backtest takes `--method perfect_foresight|naive|sarima`);
tests with `.venv/bin/python -m pytest`. uv lives at `~/.local/bin/uv`.

| Step | Status | Where |
|---|---|---|
| 1. Environment (Python 3.11 via uv, `.venv`) | done | `requirements.txt` |
| 2. Download 2025 prices | done | `src/fetch_data.py` (retries; CAISO often hangs up) |
| 3. Clean into one hourly table | done | `src/clean_data.py` → `data/processed/prices_<year>.parquet` (2024 + 2025) |
| 4. Explore (duck curve, heatmap, spreads) | done | `src/explore.py`, `results/figures/01-04` |
| 5. Battery optimizer (MILP, cvxpy + HiGHS) | done | `src/optimizer.py` |
| 6. Perfect-foresight backtest | done | `src/backtest.py`, `src/plots.py`, `results/` |
| 7. Naive forecast (tomorrow = today) | done | `src/forecasts.py`, `results/backtest_naive.csv` |
| 8. SARIMA forecast | done | `src/forecasts.py`, `results/backtest_sarima.csv` (~5 min run) |
| 9. LightGBM forecast | **next** | confirm features with the user first |
| 10. Results table: % of perfect foresight, plus MAE | to do | |
| 11. README for employers | to do | |

Key results so far:
- 2025 has 8,760 hours, 976 of them with negative prices (mostly Feb–May middays).
- Perfect-foresight ceiling: **$52,019** for 2025 ($52/kW-year), about 1.3 cycles/day.
  Best month March ($7,492), worst December ($1,509).
- 2024 history: 8,784 hours, 1,169 negative.
- Naive: **$49,881 = 95.9% of perfect foresight**, MAE $6.21/MWh. Weakest in
  Nov and Dec (89%); 7 losing days, worst 2025-12-31 (-$35).
- Daylight saving in naive (user's choice): match by clock hour; an hour missing
  yesterday takes yesterday's previous hour; a repeated hour uses the first one.
- SARIMA: **$50,248 = 96.6%**, MAE $5.97/MWh, 0 failed fits. Beats naive in 9 of
  12 months; biggest gain November (94% vs 89%). Wins 188 days, loses 154.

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
- **LightGBM features** (proposed; confirm with the user before building):
  - Prices: same hour on D-1, D-2, D-7; 7-day average for that hour; D-1 daily
    mean, min and max.
  - Calendar: hour of day, day of week, month, US holiday flag.
  - Match "same hour on D-1" by (date, hour), not by shifting 24 rows; row shifts
    break on 23- and 25-hour days.
  - Excluded (leak): any price from day D.
- Add a comparison dispatch chart (forecast plan vs perfect plan on the same day)
  using `src/plots.py`.

## Version 2 ideas (not in scope now)

- Battery wear cost per MWh cycled. Without it the optimizer makes tiny "swap" trades
  on negative-price afternoons (e.g. 2025-04-03 1–3 p.m.) that wear wouldn't justify.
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
