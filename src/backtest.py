"""Walk-forward backtest: for each day, forecast prices, optimize, get paid at actual.

The same engine scores every forecast method. A forecast method is a function

    forecast_fn(history, target) -> one price per row of `target`

where
    history = every hour strictly BEFORE the target day (prices included)
    target  = the target day's hours with the price columns REMOVED

so a forecast can't peek at the day it is predicting. Perfect foresight is the
one deliberate exception: it looks up the actual prices on purpose.

Run from the project folder:
    .venv/bin/python -m src.backtest
"""

import numpy as np
import pandas as pd

from src import config
from src.optimizer import optimize_day, revenue

PRICE_COLUMNS = ["lmp", "energy", "congestion", "loss"]


def run_backtest(prices: pd.DataFrame, forecast_fn) -> pd.DataFrame:
    """One row per day: revenue at actual prices, forecast error, energy moved."""
    rows = []
    for day, target in prices.groupby("date", sort=True):
        history = prices[prices["interval_start"] < target["interval_start"].min()]
        blind_target = target.drop(columns=PRICE_COLUMNS)

        forecast = np.asarray(forecast_fn(history, blind_target), dtype=float)
        if len(forecast) != len(target):
            raise ValueError(f"{day}: forecast has {len(forecast)} prices, day has {len(target)} hours")

        plan = optimize_day(forecast)
        actual = target["lmp"].to_numpy()
        rows.append({
            "date": day,
            "hours": len(target),
            "revenue": revenue(plan, actual),
            "forecast_mae": float(np.mean(np.abs(forecast - actual))),
            "mwh_charged": plan["charge_mw"].sum(),
            "mwh_discharged": plan["discharge_mw"].sum(),
        })
    return pd.DataFrame(rows)


def perfect_foresight(prices: pd.DataFrame):
    """A 'forecast' that cheats on purpose: returns the actual prices.
    Gives the most any plan could have earned: the ceiling."""
    actual = prices.set_index("interval_start")["lmp"]

    def forecast(history: pd.DataFrame, target: pd.DataFrame):
        return actual.loc[target["interval_start"]].to_numpy()

    return forecast


def summarize(results: pd.DataFrame) -> dict:
    total = results["revenue"].sum()
    usable_per_cycle = config.ENERGY_MWH * np.sqrt(config.ROUND_TRIP_EFFICIENCY)
    return {
        "total_revenue": total,
        "per_kw_year": total / (config.POWER_MW * 1000),
        "mean_daily_revenue": results["revenue"].mean(),
        "idle_days": int((results["mwh_discharged"] < 1e-6).sum()),
        "full_cycles": results["mwh_discharged"].sum() / usable_per_cycle,
    }


def chart_monthly_revenue(results: pd.DataFrame, name: str, label: str) -> None:
    from src.explore import BLUE, FIG_DIR, plt, title  # shared chart styling

    monthly = results.groupby(pd.to_datetime(results["date"]).dt.month)["revenue"].sum() / 1000
    fig, ax = plt.subplots(figsize=(9, 4.8))
    months = [pd.Timestamp(2025, m, 1).strftime("%b") for m in monthly.index]
    ax.bar(months, monthly.values, color=BLUE, width=0.7)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Revenue ($ thousands)")
    title(ax, f"{label}: revenue by month",
          f"1 MW / 4 MWh battery, SP15 day-ahead prices, {config.YEAR}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"05_monthly_revenue_{name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    prices = pd.read_parquet(config.PROCESSED_DIR / f"prices_{config.YEAR}.parquet")
    results = run_backtest(prices, perfect_foresight(prices))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "backtest_perfect_foresight.csv"
    results.to_csv(out, index=False)
    chart_monthly_revenue(results, "perfect_foresight", "Perfect foresight")

    s = summarize(results)
    monthly = results.groupby(pd.to_datetime(results["date"]).dt.strftime("%b"), sort=False)["revenue"].sum()
    print(f"Saved daily results to {out}")
    print(f"Perfect-foresight revenue, {config.YEAR}: ${s['total_revenue']:,.0f} "
          f"(${s['per_kw_year']:,.0f}/kW-year)")
    print(f"Average per day: ${s['mean_daily_revenue']:,.0f}  |  idle days: {s['idle_days']}  "
          f"|  full cycles: {s['full_cycles']:.0f}")
    print(f"Best month: {monthly.idxmax()} (${monthly.max():,.0f})  |  "
          f"worst month: {monthly.idxmin()} (${monthly.min():,.0f})")


if __name__ == "__main__":
    main()
