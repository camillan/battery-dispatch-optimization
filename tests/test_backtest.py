"""Tests for src/backtest.py, on a few made-up days."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import perfect_foresight, run_backtest
from src.clean_data import add_date_columns
from src.optimizer import optimize_day, profit

TZ = "US/Pacific"


def fake_prices(days: int = 3) -> pd.DataFrame:
    """A cleaned-price table like data/processed, with a duck-curve shape."""
    times = pd.date_range("2025-04-01", periods=24 * days, freq="h", tz=TZ)
    hour = times.hour.to_numpy()
    lmp = np.where((hour >= 10) & (hour < 15), -5.0, 40.0) + np.where(hour >= 18, 20.0, 0.0)
    df = pd.DataFrame({"interval_start": times, "lmp": lmp,
                       "energy": lmp, "congestion": 0.0, "loss": 0.0})
    return add_date_columns(df)


def test_perfect_foresight_total_equals_sum_of_daily_best_plans():
    prices = fake_prices()
    results = run_backtest(prices, perfect_foresight(prices))
    expected = sum(
        profit(optimize_day(day["lmp"]), day["lmp"]) for _, day in prices.groupby("date")
    )
    assert len(results) == 3
    assert results["profit"].sum() == pytest.approx(expected)
    assert (results["profit"] == results["revenue"] - results["wear_cost"]).all()
    assert (results["forecast_mae"] == 0).all()  # perfect means zero error


def test_forecast_never_sees_the_day_it_predicts():
    # The leakage guard: a forecast that fails loudly if it can see the target day.
    prices = fake_prices()
    calls = []

    def spy(history, target):
        assert "lmp" not in target.columns, "target day's prices were visible"
        if len(history):
            assert history["interval_start"].max() < target["interval_start"].min()
        calls.append(len(history))
        return np.full(len(target), 30.0)

    run_backtest(prices, spy)
    assert calls == [0, 24, 48]  # day 1 sees nothing, day 2 sees 1 day, day 3 sees 2


def test_wrong_length_forecast_is_rejected():
    prices = fake_prices(1)
    with pytest.raises(ValueError, match="forecast has"):
        run_backtest(prices, lambda history, target: np.zeros(5))


def test_bad_forecast_earns_less_than_perfect():
    prices = fake_prices()
    perfect = run_backtest(prices, perfect_foresight(prices))["profit"].sum()
    # Upside-down forecast: expects midday expensive and evening cheap.
    flipped = lambda history, target: -prices.set_index("interval_start").loc[
        target["interval_start"], "lmp"].to_numpy()
    assert run_backtest(prices, flipped)["profit"].sum() < perfect


def test_days_before_score_from_are_history_only():
    prices = fake_prices()
    seen = []

    def spy(history, target):
        seen.append(len(history))
        return np.full(len(target), 30.0)

    results = run_backtest(prices, spy, score_from=pd.Timestamp("2025-04-02").date())
    assert [str(d) for d in results["date"]] == ["2025-04-02", "2025-04-03"]
    assert seen == [24, 48]  # day 1 is still visible as history
