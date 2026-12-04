"""Find the most profitable charge/discharge plan for one day of hourly prices.

Formulated as a mixed-integer linear program (MILP) in cvxpy, solved with HiGHS.

Each hour t the optimizer chooses:
    charge[t]       MW bought from the grid (0 to POWER_MW)
    discharge[t]    MW sold to the grid     (0 to POWER_MW)
    is_charging[t]  yes/no switch: 1 = may charge, 0 = may discharge
and tracks
    soc[t]          energy stored (MWh), 0 to ENERGY_MWH

Rules:
    - Can't charge and discharge in the same hour (the yes/no switch).
    - Energy bookkeeping, with the round-trip loss split evenly between
      charging and discharging (sqrt(0.85) ~= 92% each way):
          soc[t+1] = soc[t] + 0.92 * charge[t] - discharge[t] / 0.92
    - Start and end the day at fixed levels (empty by default), so the
      battery never sells energy it didn't buy that day.

Goal: maximize sum over hours of price[t] * (discharge[t] - charge[t]).
Hours are 1 hour long, so MW and MWh are the same number per hour.
"""

import cvxpy as cp
import numpy as np
import pandas as pd

from src import config


def optimize_day(
    prices,
    power_mw: float = config.POWER_MW,
    energy_mwh: float = config.ENERGY_MWH,
    round_trip_efficiency: float = config.ROUND_TRIP_EFFICIENCY,
    soc_start: float = 0.0,
    soc_end: float = 0.0,
) -> pd.DataFrame:
    """Best hourly plan for the given prices ($/MWh). Works for any number of
    hours, so 23- and 25-hour daylight-saving days are fine.

    Returns one row per hour: price, charge_mw, discharge_mw, net_mw
    (+ = selling), soc_mwh (energy stored at the END of that hour).
    """
    p = np.asarray(prices, dtype=float)
    n = len(p)
    eta = np.sqrt(round_trip_efficiency)  # one-way efficiency

    charge = cp.Variable(n, nonneg=True)
    discharge = cp.Variable(n, nonneg=True)
    is_charging = cp.Variable(n, boolean=True)
    soc = cp.Variable(n + 1)  # soc[0] = start of day, soc[t+1] = end of hour t

    constraints = [
        charge <= power_mw * is_charging,
        discharge <= power_mw * (1 - is_charging),
        soc[1:] == soc[:-1] + eta * charge - discharge / eta,
        soc >= 0,
        soc <= energy_mwh,
        soc[0] == soc_start,
        soc[n] == soc_end,
    ]
    problem = cp.Problem(cp.Maximize(p @ (discharge - charge)), constraints)
    problem.solve(solver=cp.HIGHS)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Optimizer did not find a solution (status: {problem.status})")

    # Clean tiny solver rounding noise (e.g. 1e-12 instead of 0).
    c = np.clip(np.round(charge.value, 6), 0, None)
    d = np.clip(np.round(discharge.value, 6), 0, None)
    return pd.DataFrame({
        "price": p,
        "charge_mw": c,
        "discharge_mw": d,
        "net_mw": d - c,
        "soc_mwh": np.round(soc.value[1:], 6),
    })


def revenue(schedule: pd.DataFrame, actual_prices) -> float:
    """Money earned by a plan when paid at ACTUAL prices ($).

    The plan may have been made from a forecast; it still gets paid at what
    the prices really turned out to be. That's how we score each forecast.
    """
    return float(np.dot(np.asarray(actual_prices, dtype=float), schedule["net_mw"]))
