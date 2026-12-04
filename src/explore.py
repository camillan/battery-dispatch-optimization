"""Explore 2025 SP15 day-ahead prices: charts plus a rough revenue estimate.

For understanding only. Model settings must NOT be chosen from what we see here,
since these charts include the months we later test forecasts on (see CLAUDE.md).

Run from the project folder:
    .venv/bin/python -m src.explore
Saves PNG charts to results/figures/.
"""

import matplotlib

matplotlib.use("Agg")  # draw to files, no pop-up windows
import matplotlib.dates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src import config

FIG_DIR = config.RESULTS_DIR / "figures"
HOURS_OF_STORAGE = int(config.ENERGY_MWH / config.POWER_MW)  # 4

# --- Chart styling: recessive axes and grid, thin lines, fixed color order ----
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow
BLUE, BLUE_LIGHT = "#257de0", "#b6d5f8"
# Diverging: blue (negative prices) <- gray at $0 -> red (high prices)
DIVERGING = LinearSegmentedColormap.from_list(
    "price", ["#0f4a96", "#519ced", "#efefef", "#f08a7f", "#ec4647", "#9e2223"]
)
SEASONS = {
    "Winter (Dec-Feb)": [12, 1, 2],
    "Spring (Mar-May)": [3, 4, 5],
    "Summer (Jun-Aug)": [6, 7, 8],
    "Fall (Sep-Nov)": [9, 10, 11],
}

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "sans-serif"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "figure.facecolor": "white",
})


def load_prices() -> pd.DataFrame:
    df = pd.read_parquet(config.PROCESSED_DIR / f"prices_{config.YEAR}.parquet")
    df["month"] = pd.to_datetime(df["date"]).dt.month
    return df


def title(ax, main: str, sub: str) -> None:
    ax.set_title(main, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK_2, fontsize=10)


def daily_spread(df: pd.DataFrame, n: int = HOURS_OF_STORAGE) -> pd.DataFrame:
    """Per day: mean of the n priciest hours minus mean of the n cheapest hours,
    plus a rough battery revenue for one full charge/discharge cycle."""
    rows = []
    for date, day in df.groupby("date"):
        prices = day["lmp"].sort_values()
        cheap, pricey = prices.iloc[:n], prices.iloc[-n:]
        # Buy n MWh in the cheapest hours; sell back 85% of it in the priciest.
        revenue = (config.ROUND_TRIP_EFFICIENCY * pricey.sum() - cheap.sum()) * config.POWER_MW
        rows.append({
            "date": pd.Timestamp(date),
            "spread": pricey.mean() - cheap.mean(),
            "rough_revenue": max(revenue, 0.0),  # skip days where cycling loses money
        })
    return pd.DataFrame(rows)


def chart_duck_curve(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ends = []
    for color, (name, months) in zip(SERIES, SEASONS.items()):
        avg = df[df["month"].isin(months)].groupby("hour")["lmp"].mean()
        ax.plot(avg.index, avg.values, color=color, label=name)
        ends.append([avg.values[-1], name.split(" ")[0]])
    # Direct labels at the line ends, nudged apart so they don't overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 2.8)
    for y, label in ends:
        ax.annotate(label, (23, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, annotation_clip=False)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(range(0, 24, 3), [f"{h}:00" for h in range(0, 24, 3)])
    ax.set_xlim(0, 23)
    ax.set_xlabel("Hour of day (Pacific time)")
    ax.set_ylabel("Average price ($/MWh)")
    ax.legend(loc="upper left", ncols=2)
    title(ax, "The duck curve: cheap middays, expensive evenings",
          f"Average SP15 day-ahead price by hour, {config.YEAR}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_duck_curve_by_season.png", dpi=150)
    plt.close(fig)


def chart_heatmap(df: pd.DataFrame) -> None:
    grid = df.pivot_table(index="month", columns="hour", values="lmp", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    norm = TwoSlopeNorm(vcenter=0, vmin=min(grid.values.min(), -1), vmax=grid.values.max())
    img = ax.imshow(grid.values, aspect="auto", cmap=DIVERGING, norm=norm)
    ax.grid(False)
    ax.set_xticks(range(0, 24, 3), [f"{h}:00" for h in range(0, 24, 3)])
    ax.set_yticks(range(12), [pd.Timestamp(2025, m, 1).strftime("%b") for m in grid.index])
    ax.set_xlabel("Hour of day (Pacific time)")
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(img, ax=ax, pad=0.02)
    bar.set_ticks([t for t in [-20, -10, 0, 20, 40, 60, 80, 100] if norm.vmin <= t <= norm.vmax])
    bar.set_label(r"Average price (\$/MWh); blue = below \$0", color=INK_2)
    bar.outline.set_visible(False)
    title(ax, "When power is cheap: middays go negative from February to April",
          f"Average SP15 day-ahead price by month and hour, {config.YEAR}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_price_heatmap_month_hour.png", dpi=150)
    plt.close(fig)


def chart_spread(spread: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(spread["date"], spread["spread"], width=1.0, color=BLUE_LIGHT, label="Daily spread")
    rolling = spread.set_index("date")["spread"].rolling(30, center=True, min_periods=10).mean()
    ax.plot(rolling.index, rolling.values, color=BLUE, label="30-day average")
    ax.set_ylabel("Top-4-hour minus bottom-4-hour\naverage price ($/MWh)")
    ax.legend(loc="upper left", ncols=2)
    ax.margins(x=0.01)
    title(ax, "The battery's daily opportunity",
          "Gap between the 4 priciest and 4 cheapest hours each day")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_daily_price_spread.png", dpi=150)
    plt.close(fig)


def chart_sample_week(df: pd.DataFrame, start: str = f"{config.YEAR}-04-07") -> None:
    t0 = pd.Timestamp(start, tz=config.TIMEZONE)
    week = df[(df["interval_start"] >= t0) & (df["interval_start"] < t0 + pd.Timedelta(days=7))]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(week["interval_start"], week["lmp"], color=BLUE)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %b %-d", tz=config.TIMEZONE))
    ax.set_ylabel("Price ($/MWh)")
    title(ax, "One spring week, hour by hour",
          f"SP15 day-ahead price, week of {t0:%B %-d, %Y}. Dips below $0 most middays.")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_sample_week.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_prices()
    spread = daily_spread(df)

    chart_duck_curve(df)
    chart_heatmap(df)
    chart_spread(spread)
    chart_sample_week(df)

    total = spread["rough_revenue"].sum()
    print(f"Charts saved to {FIG_DIR}")
    print(f"Average daily spread (top-4 minus bottom-4 hours): ${spread['spread'].mean():.2f}/MWh")
    print(f"Rough perfect-timing revenue, one cycle/day: ${total:,.0f} for {config.YEAR} "
          f"(${total / (config.POWER_MW * 1000):,.0f}/kW-year)")
    print("  (Optimistic: ignores that charging must come before discharging each day.)")


if __name__ == "__main__":
    main()
