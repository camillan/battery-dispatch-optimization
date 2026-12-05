"""Price forecasts for the backtest.

Each forecast has the shape run_backtest expects:

    forecast(history, target) -> one price per row of `target`

`history` holds every hour before the target day (with prices); `target` holds the
target day's hours with prices removed. See src/backtest.py.
"""

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

# SARIMA settings, fixed up front (no tuning on 2025 results).
# (p, d, q) = (1, 0, 1): one hour of short-term memory, plus one past forecast error.
# (P, D, Q, s) = (1, 1, 1, 24): compare each hour with the same hour yesterday.
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 24)
SARIMA_WINDOW_WEEKS = 4  # rolling training window, refit every day

# LightGBM settings, fixed up front: library defaults (100 trees, learning rate 0.1,
# 31 leaves), a fixed seed, a 365-day training window, a fresh model each month.
LGBM_PARAMS = {"objective": "regression", "seed": 0, "verbose": -1}
LGBM_ROUNDS = 100
LGBM_WINDOW_DAYS = 365
FEATURES = ["lag_1d", "lag_2d", "lag_7d", "avg_7d",
            "prev_day_mean", "prev_day_min", "prev_day_max",
            "hour", "day_of_week", "month", "is_holiday"]


def naive(history: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    """Tomorrow = today: each hour gets the price of the same hour on the last
    day in `history` (normally day D-1).

    Hours are matched by clock hour, not by counting back 24 rows, so daylight-
    saving days line up:
    - If yesterday had no such hour (the day after clocks spring forward has a
      2 a.m. that yesterday skipped), use yesterday's hour just before it.
    - If yesterday had an hour twice (the fall-back day has two 1 a.m. hours),
      use the first one.
    - On the fall-back day itself, both 1 a.m. hours get yesterday's 1 a.m. price.
    """
    if history.empty:
        raise ValueError("naive forecast needs at least one earlier day of prices")

    yesterday = history[history["date"] == history["date"].max()]
    by_hour = yesterday.groupby("hour")["lmp"].first()
    # Fill any missing clock hour from the hour before it (and hour 0 from the hour
    # after, in case a day ever starts late).
    by_hour = by_hour.reindex(range(24)).ffill().bfill()
    return by_hour.loc[target["hour"]].to_numpy()


def sarima(history: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    """Fit SARIMA on the last few weeks of hourly prices, then forecast the
    target day's hours one after another.

    The model treats prices as one continuous line of hours, so on daylight-
    saving days its "same hour yesterday" is off by one hour. That affects
    two days a year.

    If the fit fails outright, fall back to the naive forecast for that day
    (counted in `sarima.fallbacks`, so the run can report how often).
    """
    window = history["lmp"].iloc[-SARIMA_WINDOW_WEEKS * 7 * 24:].to_numpy()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            model = SARIMAX(window, order=SARIMA_ORDER,
                            seasonal_order=SARIMA_SEASONAL_ORDER).fit(disp=False)
        forecast = model.forecast(len(target))
        if not np.all(np.isfinite(forecast)):
            raise ValueError("non-finite forecast")
        return forecast
    except Exception:
        sarima.fallbacks.append(target["date"].iloc[0])
        return naive(history, target)


sarima.fallbacks = []


# --- LightGBM ---------------------------------------------------------------

def daily_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day, one column per clock hour 0-23.

    Daylight saving is handled as in `naive`: a missing clock hour takes the hour
    before it; a repeated hour keeps the first one. Days with no data are NaN.
    """
    m = prices.groupby(["date", "hour"])["lmp"].first().unstack("hour")
    m = m.reindex(columns=range(24)).ffill(axis=1).bfill(axis=1)
    m.index = pd.DatetimeIndex(m.index)
    full_range = pd.date_range(m.index.min(), m.index.max(), freq="D")
    return m.reindex(full_range)


def make_features(prices: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Features for each (date, hour) in `rows`, built only from days BEFORE that
    row's date. Prices from the row's own day are never used, so it is safe to
    pass prices that include that day (as when building training rows).
    """
    m = daily_matrix(prices)

    def lookup(day_table: pd.DataFrame) -> np.ndarray:
        """Value of day_table at each row's (date, hour); NaN if that day is missing."""
        stacked = day_table.stack(future_stack=True)
        keys = pd.MultiIndex.from_arrays([pd.DatetimeIndex(rows["date"]), rows["hour"]])
        return stacked.reindex(keys).to_numpy()

    # shift(k, freq="D") relabels each day k days later, so the value at day D
    # comes from day D-k.
    lags = {k: m.shift(k, freq="D") for k in range(1, 8)}
    daily = prices.groupby("date")["lmp"].agg(["mean", "min", "max"])
    daily.index = pd.DatetimeIndex(daily.index)
    prev_day = daily.shift(1, freq="D").reindex(pd.DatetimeIndex(rows["date"]))

    dates = pd.DatetimeIndex(rows["date"])
    holidays = USFederalHolidayCalendar().holidays(dates.min(), dates.max())
    return pd.DataFrame({
        "lag_1d": lookup(lags[1]),
        "lag_2d": lookup(lags[2]),
        "lag_7d": lookup(lags[7]),
        "avg_7d": pd.DataFrame([lookup(lags[k]) for k in range(1, 8)]).mean().to_numpy(),
        "prev_day_mean": prev_day["mean"].to_numpy(),
        "prev_day_min": prev_day["min"].to_numpy(),
        "prev_day_max": prev_day["max"].to_numpy(),
        "hour": rows["hour"].to_numpy(),
        "day_of_week": dates.day_of_week,
        "month": dates.month,
        "is_holiday": dates.isin(holidays).astype(int),
    }, index=rows.index)


class LightGBMForecaster:
    """forecast(history, target) for run_backtest, retraining once per month.

    The model used for any day in month M is trained on the 365 days before the
    1st of M, so it never sees month M itself, let alone the target day.
    """

    def __init__(self):
        self.models = {}  # month start -> fitted model

    def train(self, history: pd.DataFrame, month_start: pd.Timestamp):
        start = (month_start - pd.Timedelta(days=LGBM_WINDOW_DAYS)).date()
        in_window = (history["date"] >= start) & (history["date"] < month_start.date())
        rows = history[in_window]
        X = make_features(history, rows)
        keep = X["lag_7d"].notna()  # needs a full week of earlier days
        if keep.sum() < 24 * 28:
            raise ValueError(f"too little history to train for {month_start:%Y-%m}")
        data = lgb.Dataset(X.loc[keep, FEATURES], label=rows.loc[keep, "lmp"])
        return lgb.train(LGBM_PARAMS, data, num_boost_round=LGBM_ROUNDS)

    def __call__(self, history: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
        month_start = pd.Timestamp(target["date"].iloc[0]).replace(day=1)
        if month_start not in self.models:
            self.models[month_start] = self.train(history, month_start)
        X = make_features(history, target)
        return self.models[month_start].predict(X[FEATURES])
