# Battery Dispatch Optimization (CAISO SP15)

Portfolio project for energy data science roles. Forecast California (CAISO) day-ahead
electricity prices, optimize a battery's charge/discharge schedule around each forecast,
and measure how much revenue each forecast would earn.

## Version 1 scope

- **Data:** 1 year of CAISO day-ahead (DA) hourly prices for the SP15 trading hub,
  pulled with the `gridstatus` Python library. Period: calendar year 2025
  (Jan 1 – Dec 31, Pacific time).
- **Battery:** 1 MW power, 4 MWh energy (a 4-hour battery), 85% round-trip efficiency,
  cannot charge and discharge in the same hour.
- **Optimizer:** a linear program that picks the best hourly schedule for a given
  price forecast.
- **Forecasts compared:**
  1. Perfect foresight: uses actual prices. This is the ceiling.
  2. Naive: tomorrow's prices = today's prices.
  3. Classic time series model (statsmodels, e.g. SARIMA).
  4. LightGBM using lagged prices and calendar features.
- **Evaluation:** each schedule is chosen using its forecast, then paid at **actual**
  prices.
- **Headline metric:** % of perfect-foresight revenue each forecast captures.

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
