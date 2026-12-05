"""Dispatch charts: what the battery did, hour by hour, on chosen days.

Three stacked panels per day (each with its own units, sharing the hours):
    1. Price ($/MWh)
    2. Battery action (MW): bars down = charging, bars up = discharging, none = holding
    3. Energy stored (MWh)

Run from the project folder:
    .venv/bin/python -m src.plots
Picks a typical April day and a typical August day (the day whose perfect-
foresight profit is closest to that month's median) and saves the chart.
"""

import pandas as pd

from src import config
from src.explore import AXIS, BLUE, FIG_DIR, INK, INK_2, plt
from src.optimizer import optimize_day, profit

CHARGE_COLOR = "#257de0"     # blue: buying from the grid
DISCHARGE_COLOR = "#f47230"  # orange: selling to the grid
STORED_COLOR = "#00b894"     # aqua: energy in the battery


def typical_day(results: pd.DataFrame, month: int):
    """The day in `month` whose profit is closest to that month's median."""
    in_month = results[pd.to_datetime(results["date"]).dt.month == month]
    median = in_month["profit"].median()
    return in_month.loc[(in_month["profit"] - median).abs().idxmin(), "date"]


def plot_dispatch(prices: pd.DataFrame, dates: list, out_name: str) -> None:
    fig, axes = plt.subplots(3, len(dates), figsize=(6.2 * len(dates), 8), sharex="col",
                             gridspec_kw={"height_ratios": [1.2, 1, 0.8]}, squeeze=False)
    for col, date in enumerate(dates):
        day = prices[prices["date"] == pd.Timestamp(date).date()]
        hours = list(range(len(day)))
        plan = optimize_day(day["lmp"])
        earned = profit(plan, day["lmp"])
        ax_price, ax_action, ax_soc = axes[:, col]

        # Repeat the last price at the closing midnight so the step line spans the whole day.
        price_steps = day["lmp"].tolist() + [day["lmp"].iloc[-1]]
        ax_price.plot(range(len(price_steps)), price_steps, color=INK, drawstyle="steps-post")
        ax_price.axhline(0, color=AXIS, linewidth=1)
        ax_price.set_title(f"{pd.Timestamp(date):%A, %B %-d, %Y}", loc="left",
                           fontsize=12, fontweight="bold", color=INK, pad=20)
        ax_price.text(0, 1.03, f"Best possible plan nets ${earned:,.0f} after wear",
                      transform=ax_price.transAxes, color=INK_2)
        ax_price.set_ylabel("Price ($/MWh)")

        ax_action.bar(hours, -plan["charge_mw"], width=0.8, align="edge",
                      color=CHARGE_COLOR, label="Charging (buying)")
        ax_action.bar(hours, plan["discharge_mw"], width=0.8, align="edge",
                      color=DISCHARGE_COLOR, label="Discharging (selling)")
        ax_action.axhline(0, color=AXIS, linewidth=1)
        ax_action.set_ylim(-1.15, 1.15)
        ax_action.set_ylabel("Battery action (MW)")

        stored = [0.0] + plan["soc_mwh"].tolist()
        ax_soc.fill_between(range(len(stored)), stored, color=STORED_COLOR, alpha=0.25,
                            step=None, linewidth=0)
        ax_soc.plot(range(len(stored)), stored, color=STORED_COLOR)
        ax_soc.set_ylim(0, config.ENERGY_MWH * 1.05)
        ax_soc.set_ylabel("Energy stored (MWh)")
        ax_soc.set_xticks(range(0, len(day) + 1, 3), [f"{h}:00" for h in range(0, len(day) + 1, 3)])
        ax_soc.set_xlim(0, len(day))
        ax_soc.set_xlabel("Hour of day (Pacific time)")

    # One shared legend along the bottom, clear of the bars.
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / out_name, dpi=150)
    plt.close(fig)


def main() -> None:
    prices = pd.read_parquet(config.PROCESSED_DIR / f"prices_{config.YEAR}.parquet")
    results = pd.read_csv(config.RESULTS_DIR / "backtest_perfect_foresight.csv")
    dates = [typical_day(results, 4), typical_day(results, 8)]
    plot_dispatch(prices, dates, "06_dispatch_perfect_foresight.png")
    print(f"Saved dispatch chart for {dates[0]} and {dates[1]} to {FIG_DIR}")


if __name__ == "__main__":
    main()
