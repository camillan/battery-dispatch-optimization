"""Tests for src/forecasts.py, on made-up hourly tables."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import PRICE_COLUMNS
from src.clean_data import add_date_columns
from src import forecasts
from src.forecasts import naive, sarima

TZ = "US/Pacific"


def hourly(start: str, end: str) -> pd.DataFrame:
    """Hours in [start, end) Pacific time. Each price encodes its own day and hour,
    e.g. 9.13 = 9th of the month, hour 13, so a test can see which hour was copied."""
    times = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ),
                          freq="h", inclusive="left")
    df = add_date_columns(pd.DataFrame({"interval_start": times}))
    df["lmp"] = [d.day + h / 100 for d, h in zip(df["date"], df["hour"])]
    for col in PRICE_COLUMNS[1:]:
        df[col] = 0.0
    return df


def split(df: pd.DataFrame, target_day: str):
    """(history, blind target) the way run_backtest hands them to a forecast."""
    day = pd.Timestamp(target_day).date()
    return df[df["date"] < day], df[df["date"] == day].drop(columns=PRICE_COLUMNS)


def test_naive_copies_yesterday_hour_by_hour():
    history, target = split(hourly("2025-04-01", "2025-04-04"), "2025-04-03")
    expected = [2 + h / 100 for h in range(24)]  # April 2, hours 0-23
    np.testing.assert_allclose(naive(history, target), expected)


def test_naive_uses_only_the_most_recent_day():
    history, target = split(hourly("2025-04-01", "2025-04-04"), "2025-04-03")
    assert set(np.floor(naive(history, target))) == {2.0}  # nothing from April 1


def test_naive_day_after_spring_forward_fills_missing_2am():
    # March 9, 2025 has no 2 a.m. March 10 does: it gets March 9's 1 a.m. price.
    history, target = split(hourly("2025-03-09", "2025-03-11"), "2025-03-10")
    forecast = naive(history, target)
    assert len(forecast) == 24
    assert forecast[2] == pytest.approx(9.01)
    assert forecast[3] == pytest.approx(9.03)


def test_naive_spring_forward_day_has_23_prices():
    history, target = split(hourly("2025-03-08", "2025-03-10"), "2025-03-09")
    forecast = naive(history, target)
    assert len(forecast) == 23
    assert 8.02 not in forecast  # the skipped hour isn't forecast


def test_naive_fall_back_day_repeats_1am():
    # November 2, 2025 has two 1 a.m. hours; both get November 1's 1 a.m. price.
    history, target = split(hourly("2025-11-01", "2025-11-03"), "2025-11-02")
    forecast = naive(history, target)
    assert len(forecast) == 25
    np.testing.assert_allclose(forecast[1:3], [1.01, 1.01])
    assert forecast[3] == pytest.approx(1.02)


def test_naive_day_after_fall_back_uses_first_1am():
    history, target = split(hourly("2025-11-02", "2025-11-04"), "2025-11-03")
    forecast = naive(history, target)
    assert len(forecast) == 24
    assert forecast[1] == pytest.approx(2.01)


def test_naive_needs_some_history():
    history, target = split(hourly("2025-04-01", "2025-04-02"), "2025-04-01")
    with pytest.raises(ValueError, match="earlier day"):
        naive(history, target)


def duck_days(start: str, end: str) -> pd.DataFrame:
    """Hourly prices with a repeating daily duck shape plus a little noise."""
    df = hourly(start, end)
    rng = np.random.default_rng(0)
    shape = np.where((df["hour"] >= 10) & (df["hour"] < 15), -5.0, 40.0)
    df["lmp"] = shape + np.where(df["hour"] >= 18, 20.0, 0.0) + rng.normal(0, 1, len(df))
    return df


@pytest.mark.parametrize("day, hours", [("2025-04-30", 24), ("2025-03-09", 23), ("2025-11-02", 25)])
def test_sarima_forecasts_every_hour_of_the_day(day, hours):
    start = (pd.Timestamp(day) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    history, target = split(duck_days(start, end), day)
    forecast = sarima(history, target)
    assert len(forecast) == hours
    assert np.all(np.isfinite(forecast))


def test_sarima_learns_the_daily_shape():
    history, target = split(duck_days("2025-04-01", "2025-05-01"), "2025-04-30")
    forecast = sarima(history, target)
    assert forecast[19] - forecast[12] > 40  # evening well above midday


def test_sarima_ignores_data_older_than_its_window():
    df = duck_days("2025-03-01", "2025-05-01")
    history, target = split(df, "2025-04-30")
    old = history.copy()
    cutoff = len(old) - forecasts.SARIMA_WINDOW_WEEKS * 7 * 24
    old.loc[old.index[:cutoff], "lmp"] = 999.0  # scramble everything outside the window
    np.testing.assert_allclose(sarima(history, target), sarima(old, target))


def test_sarima_falls_back_to_naive_when_fit_fails(monkeypatch):
    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(forecasts, "SARIMAX", broken)
    monkeypatch.setattr(sarima, "fallbacks", [])
    history, target = split(duck_days("2025-04-01", "2025-05-01"), "2025-04-30")
    np.testing.assert_allclose(sarima(history, target), naive(history, target))
    assert len(sarima.fallbacks) == 1
