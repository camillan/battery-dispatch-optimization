"""Price forecasts for the backtest.

Each forecast has the shape run_backtest expects:

    forecast(history, target) -> one price per row of `target`

`history` holds every hour before the target day (with prices); `target` holds the
target day's hours with prices removed. See src/backtest.py.
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

# SARIMA settings, fixed up front (no tuning on 2025 results).
# (p, d, q) = (1, 0, 1): one hour of short-term memory, plus one past forecast error.
# (P, D, Q, s) = (1, 1, 1, 24): compare each hour with the same hour yesterday.
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 24)
SARIMA_WINDOW_WEEKS = 4  # rolling training window, refit every day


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
