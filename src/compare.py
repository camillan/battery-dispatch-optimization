"""Compare every forecast: the results table and the comparison charts.

Reads the saved backtest results (results/backtest_<method>.csv), so run each
backtest first. Only the dispatch comparison re-forecasts, for two days.

Run from the project folder:
    .venv/bin/python -m src.compare

Saves:
    results/summary.csv                                one row per forecast
    results/figures/07_percent_of_perfect.png          the headline
    results/figures/08_monthly_percent_of_perfect.png  where each forecast struggles
    results/figures/09_dispatch_<method>_vs_perfect.png  a forecast's plan vs the best plan
"""

import numpy as np
import pandas as pd

from src import config
from src.backtest import METHODS, PRICE_COLUMNS
from src.clean_data import load_prices
from src.explore import AXIS, BLUE, FIG_DIR, INK, INK_2, SERIES, plt, title
from src.optimizer import optimize_day, profit
from src.plots import CHARGE_COLOR, DISCHARGE_COLOR


def money(x: float) -> str:
    """$1,234 for chart text. The backslash stops matplotlib reading text between
    two dollar signs as a math formula."""
    return f"\\${x:,.0f}".replace("\\$-", "-\\$")

FORECASTS = ["naive", "sarima", "lightgbm"]  # fixed order = fixed colors
COLORS = dict(zip(FORECASTS, SERIES))
LINESTYLES = {"naive": ":", "sarima": "-", "lightgbm": "--"}
LABELS = {"perfect_foresight": "Perfect foresight", "naive": "Naive",
          "sarima": "SARIMA", "lightgbm": "LightGBM"}


def load_results(methods=("perfect_foresight", *FORECASTS)) -> dict[str, pd.DataFrame]:
    return {m: pd.read_csv(config.RESULTS_DIR / f"backtest_{m}.csv") for m in methods}


def summary_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per forecast, best first. % of perfect = profit / perfect's profit."""
    ceiling = results["perfect_foresight"]["profit"].sum()
    usable_per_cycle = config.ENERGY_MWH * np.sqrt(config.ROUND_TRIP_EFFICIENCY)
    rows = []
    for method, r in results.items():
        rows.append({
            "forecast": LABELS.get(method, method),
            "profit": r["profit"].sum(),
            "pct_of_perfect": r["profit"].sum() / ceiling,
            "revenue": r["revenue"].sum(),
            "wear_cost": r["wear_cost"].sum(),
            "forecast_mae": r["forecast_mae"].mean(),
            "cycles_per_day": r["mwh_discharged"].sum() / usable_per_cycle / len(r),
            "losing_days": int((r["profit"] < -1e-6).sum()),
            "idle_days": int((r["mwh_discharged"] < 1e-6).sum()),
        })
    return pd.DataFrame(rows).sort_values("profit", ascending=False).reset_index(drop=True)


def monthly_percent(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """% of perfect-foresight profit, by month (rows) and forecast (columns)."""
    perfect = results["perfect_foresight"]
    month = pd.to_datetime(perfect["date"]).dt.month
    ceiling = perfect.groupby(month)["profit"].sum()
    return pd.DataFrame({m: results[m].groupby(month)["profit"].sum() / ceiling
                         for m in FORECASTS if m in results})


def chart_percent_of_perfect(table: pd.DataFrame) -> None:
    t = table[table["forecast"] != "Perfect foresight"].iloc[::-1]  # best at the top
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(t["forecast"], t["pct_of_perfect"] * 100, color=BLUE, height=0.55)
    for y, (pct, prof) in enumerate(zip(t["pct_of_perfect"], t["profit"])):
        ax.text(pct * 100 + 1, y, f"{pct:.1%}  ({money(prof)})", va="center", color=INK)
    ax.set_xlim(0, 115)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of perfect-foresight profit")
    ceiling = table.loc[table["forecast"] == "Perfect foresight", "profit"].iloc[0]
    title(ax, "Every forecast captures 90-92% of the possible profit",
          f"Profit after {money(config.WEAR_COST_PER_MWH)}/MWh wear, {config.YEAR}. "
          f"100% = perfect foresight ({money(ceiling)})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_percent_of_perfect.png", dpi=150)
    plt.close(fig)


def chart_monthly(monthly: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    months = [pd.Timestamp(2025, m, 1).strftime("%b") for m in monthly.index]
    for m in monthly.columns:
        ax.plot(months, monthly[m] * 100, color=COLORS[m], linestyle=LINESTYLES[m],
                marker="o", markersize=5, label=LABELS[m])
        ax.text(len(months) - 1 + 0.15, monthly[m].iloc[-1] * 100, LABELS[m],
                color=INK, va="center")
    ax.axhline(100, color=AXIS, linewidth=1)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xlim(-0.3, len(months) + 0.6)
    ax.set_ylabel("% of perfect-foresight profit")
    ax.legend(loc="lower left", ncols=3)
    title(ax, "Forecasts hold up in spring and fall apart in late autumn",
          "% of the month's perfect-foresight profit; below 0 means the month lost money")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_monthly_percent_of_perfect.png", dpi=150)
    plt.close(fig)


def pick_days(perfect: pd.DataFrame, forecast: pd.DataFrame) -> list:
    """A typical day (the forecast's share of perfect is closest to its median,
    among days worth trading) and the forecast's worst day."""
    both = perfect[["date", "profit"]].merge(forecast[["date", "profit"]],
                                             on="date", suffixes=("_perfect", "_fc"))
    tradable = both[both["profit_perfect"] > 20].copy()
    tradable["share"] = tradable["profit_fc"] / tradable["profit_perfect"]
    typical = tradable.loc[(tradable["share"] - tradable["share"].median()).abs().idxmin(), "date"]
    worst = both.loc[both["profit_fc"].idxmin(), "date"]
    return [typical, worst]


def chart_dispatch_vs_perfect(prices: pd.DataFrame, method: str, dates: list) -> None:
    """Per day: actual vs forecast prices, then the perfect plan, then the forecast's plan."""
    forecast_fn = METHODS[method][1](prices)
    fig, axes = plt.subplots(3, len(dates), figsize=(6.2 * len(dates), 8.4), sharex="col",
                             gridspec_kw={"height_ratios": [1.3, 1, 1]}, squeeze=False)
    for col, date in enumerate(dates):
        day = pd.Timestamp(date).date()
        target = prices[prices["date"] == day]
        history = prices[prices["date"] < day]
        forecast = np.asarray(forecast_fn(history, target.drop(columns=PRICE_COLUMNS)))
        actual = target["lmp"].to_numpy()
        n = len(actual)
        plans = {"Perfect plan": optimize_day(actual), f"{LABELS[method]} plan": optimize_day(forecast)}
        ax_price, *ax_plans = axes[:, col]

        steps = lambda x: list(x) + [x[-1]]  # repeat the last price so steps span the day
        ax_price.plot(range(n + 1), steps(actual), color=INK, drawstyle="steps-post", label="Actual")
        ax_price.plot(range(n + 1), steps(forecast), color=COLORS[method], linestyle="--",
                      drawstyle="steps-post", label=f"{LABELS[method]} forecast")
        ax_price.axhline(0, color=AXIS, linewidth=1)
        ax_price.set_ylabel("Price ($/MWh)")
        ax_price.set_title(f"{pd.Timestamp(date):%A, %B %-d, %Y}", loc="left",
                           fontsize=12, fontweight="bold", color=INK, pad=20)
        ax_price.text(0, 1.03, f"Perfect nets {money(profit(plans['Perfect plan'], actual))}; "
                      f"{LABELS[method]} nets "
                      f"{money(profit(plans[f'{LABELS[method]} plan'], actual))} "
                      "(paid at actual prices, after wear)",
                      transform=ax_price.transAxes, color=INK_2)

        for ax, (name, plan) in zip(ax_plans, plans.items()):
            ax.bar(range(n), -plan["charge_mw"], width=0.8, align="edge",
                   color=CHARGE_COLOR, label="Charging (buying)")
            ax.bar(range(n), plan["discharge_mw"], width=0.8, align="edge",
                   color=DISCHARGE_COLOR, label="Discharging (selling)")
            ax.axhline(0, color=AXIS, linewidth=1)
            ax.set_ylim(-1.15, 1.15)
            ax.set_ylabel(f"{name} (MW)")
        ax_plans[-1].set_xticks(range(0, n + 1, 3), [f"{h}:00" for h in range(0, n + 1, 3)])
        ax_plans[-1].set_xlim(0, n)
        ax_plans[-1].set_xlabel("Hour of day (Pacific time)")

    handles, labels = [sum(pair, []) for pair in zip(
        axes[0, 0].get_legend_handles_labels(), axes[1, 0].get_legend_handles_labels())]
    fig.legend(handles, labels, loc="lower center", ncols=4)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / f"09_dispatch_{method}_vs_perfect.png", dpi=150)
    plt.close(fig)


def main() -> None:
    results = load_results()
    table = summary_table(results)
    out = config.RESULTS_DIR / "summary.csv"
    table.to_csv(out, index=False)

    chart_percent_of_perfect(table)
    chart_monthly(monthly_percent(results))

    best = max(FORECASTS, key=lambda m: results[m]["profit"].sum())
    dates = pick_days(results["perfect_foresight"], results[best])
    prices = load_prices(config.HISTORY_YEARS + [config.YEAR])
    chart_dispatch_vs_perfect(prices, best, dates)

    show = table.assign(
        profit=table["profit"].map("${:,.0f}".format),
        pct_of_perfect=table["pct_of_perfect"].map("{:.1%}".format),
        revenue=table["revenue"].map("${:,.0f}".format),
        wear_cost=table["wear_cost"].map("${:,.0f}".format),
        forecast_mae=table["forecast_mae"].map("${:.2f}".format),
        cycles_per_day=table["cycles_per_day"].map("{:.2f}".format),
    )
    print(show.to_string(index=False))
    print(f"\nSaved {out} and charts 07-09 to {FIG_DIR}")
    print(f"Dispatch comparison: {LABELS[best]} on {dates[0]} (typical) and {dates[1]} (worst)")


if __name__ == "__main__":
    main()
