"""Walk-forward backtest: for each day, forecast prices, optimize, get paid at actual.

The same engine scores every forecast method. A forecast method is a function

    forecast_fn(history, target) -> one price per row of `target`

where
    history = every hour strictly BEFORE the target day (prices included)
    target  = the target day's hours with the price columns REMOVED

so a forecast can't peek at the day it is predicting. Perfect foresight is the
one deliberate exception: it looks up the actual prices on purpose.

Run from the project folder:
    .venv/bin/python -m src.backtest                  # perfect foresight (the ceiling)
    .venv/bin/python -m src.backtest --method naive   # tomorrow = today
"""

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src import config
from src.clean_data import load_prices
from src.forecasts import LightGBMForecaster, naive, sarima
from src.optimizer import optimize_day, profit, revenue, wear

PRICE_COLUMNS = ["lmp", "energy", "congestion", "loss"]


def run_backtest(prices: pd.DataFrame, forecast_fn,
                 score_from: dt.date | None = None) -> pd.DataFrame:
    """One row per day: revenue at actual prices, wear, profit (= revenue - wear),
    forecast error, energy moved.

    Days before `score_from` are history only: forecasts can see them, but they
    are not scored. With no `score_from`, every day is scored.
    """
    rows = []
    for day, target in prices.groupby("date", sort=True):
        if score_from is not None and day < score_from:
            continue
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
            "wear_cost": wear(plan),
            "profit": profit(plan, actual),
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
    total = results["profit"].sum()
    usable_per_cycle = config.ENERGY_MWH * np.sqrt(config.ROUND_TRIP_EFFICIENCY)
    return {
        "total_profit": total,
        "total_revenue": results["revenue"].sum(),
        "per_kw_year": total / (config.POWER_MW * 1000),
        "mean_daily_profit": results["profit"].mean(),
        "idle_days": int((results["mwh_discharged"] < 1e-6).sum()),
        "full_cycles": results["mwh_discharged"].sum() / usable_per_cycle,
    }


def chart_monthly_profit(results: pd.DataFrame, name: str, label: str) -> None:
    from src.explore import BLUE, FIG_DIR, plt, title  # shared chart styling

    monthly = results.groupby(pd.to_datetime(results["date"]).dt.month)["profit"].sum() / 1000
    fig, ax = plt.subplots(figsize=(9, 4.8))
    months = [pd.Timestamp(2025, m, 1).strftime("%b") for m in monthly.index]
    ax.bar(months, monthly.values, color=BLUE, width=0.7)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Profit after wear ($ thousands)")
    title(ax, f"{label}: profit by month",
          f"1 MW / 4 MWh battery, SP15 day-ahead prices, {config.YEAR}, "
          f"wear ${config.WEAR_COST_PER_MWH:.0f}/MWh discharged")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"05_monthly_profit_{name}.png", dpi=150)
    plt.close(fig)


METHODS = {
    # name: (label for charts and printouts, function that builds the forecast)
    "perfect_foresight": ("Perfect foresight", perfect_foresight),
    "naive": ("Naive (tomorrow = today)", lambda prices: naive),
    "sarima": ("SARIMA", lambda prices: sarima),
    "lightgbm": ("LightGBM", lambda prices: LightGBMForecaster()),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=list(METHODS), default="perfect_foresight")
    name = parser.parse_args().method
    label, build = METHODS[name]

    prices = load_prices(config.HISTORY_YEARS + [config.YEAR])
    results = run_backtest(prices, build(prices), score_from=dt.date(config.YEAR, 1, 1))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"backtest_{name}.csv"
    results.to_csv(out, index=False)
    chart_monthly_profit(results, name, label)

    s = summarize(results)
    monthly = results.groupby(pd.to_datetime(results["date"]).dt.strftime("%b"), sort=False)["profit"].sum()
    print(f"Saved daily results to {out}")
    print(f"{label} profit after wear, {config.YEAR}: ${s['total_profit']:,.0f} "
          f"(revenue ${s['total_revenue']:,.0f} - wear ${results['wear_cost'].sum():,.0f})")
    print(f"Profit per kW-year: ${s['per_kw_year']:,.0f}  |  forecast MAE: "
          f"${results['forecast_mae'].mean():.2f}/MWh")
    if name == "sarima":
        print(f"SARIMA fits that failed and fell back to naive: {len(sarima.fallbacks)} "
              f"{[str(d) for d in sarima.fallbacks]}")
    ceiling_file = config.RESULTS_DIR / "backtest_perfect_foresight.csv"
    if name != "perfect_foresight" and ceiling_file.exists():
        ceiling = pd.read_csv(ceiling_file)["profit"].sum()
        print(f"Captures {s['total_profit'] / ceiling:.1%} of perfect-foresight profit "
              f"(${ceiling:,.0f})")
    print(f"Average per day: ${s['mean_daily_profit']:,.0f}  |  idle days: {s['idle_days']}  "
          f"|  full cycles: {s['full_cycles']:.0f}")
    print(f"Best month: {monthly.idxmax()} (${monthly.max():,.0f})  |  "
          f"worst month: {monthly.idxmin()} (${monthly.min():,.0f})")


if __name__ == "__main__":
    main()
