"""Price forecasts for the backtest.

Each forecast has the shape run_backtest expects:

    forecast(history, target) -> one price per row of `target`

`history` holds every hour before the target day (with prices); `target` holds the
target day's hours with prices removed. See src/backtest.py.
"""

import numpy as np
import pandas as pd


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
