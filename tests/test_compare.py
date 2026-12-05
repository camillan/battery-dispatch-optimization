"""Tests for src/compare.py, on small made-up backtest results."""

import pandas as pd
import pytest

from src.compare import monthly_percent, pick_days, summary_table


def fake_results(profits: list[float], start: str = "2025-01-30") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(profits), freq="D").date
    return pd.DataFrame({
        "date": [str(d) for d in dates], "hours": 24,
        "revenue": [p + 10 for p in profits], "wear_cost": 10.0, "profit": profits,
        "forecast_mae": 5.0, "mwh_charged": 4.0,
        "mwh_discharged": [0.0 if p == 0 else 3.4 for p in profits],
    })


def results():
    return {
        "perfect_foresight": fake_results([100, 100, 100, 100]),
        "naive": fake_results([90, 80, -20, 0]),
        "sarima": fake_results([95, 90, 85, 60]),
        "lightgbm": fake_results([100, 50, 50, 40]),
    }


def test_summary_ranks_by_profit_and_scores_against_perfect():
    t = summary_table(results())
    assert list(t["forecast"]) == ["Perfect foresight", "SARIMA", "LightGBM", "Naive"]
    assert t["pct_of_perfect"].tolist() == pytest.approx([1.0, 0.825, 0.6, 0.375])
    naive = t[t["forecast"] == "Naive"].iloc[0]
    assert naive["losing_days"] == 1 and naive["idle_days"] == 1


def test_monthly_percent_splits_by_month():
    # Days are Jan 30, Jan 31, Feb 1, Feb 2.
    m = monthly_percent(results())
    assert m.loc[1, "naive"] == pytest.approx(170 / 200)
    assert m.loc[2, "naive"] == pytest.approx(-20 / 200)


def test_pick_days_finds_a_typical_day_and_the_worst_day():
    perfect = fake_results([100, 100, 100, 100, 5])
    forecast = fake_results([90, 80, -20, 50, 0])
    typical, worst = pick_days(perfect, forecast)
    assert worst == "2025-02-01"    # the losing day
    # Shares on days worth trading: 0.9, 0.8, -0.2, 0.5 -> median 0.65. Nearest is
    # 0.8 (Jan 31) vs 0.5 (Feb 2): 0.15 each, so check it's one of those two.
    assert typical in {"2025-01-31", "2025-02-02"}
    # The last day (perfect earns only $5) is too thin to count as typical.
    assert typical != "2025-02-03"
