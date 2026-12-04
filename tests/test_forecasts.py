"""Tests for src/forecasts.py, on made-up hourly tables."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import PRICE_COLUMNS
from src.clean_data import add_date_columns
from src.forecasts import naive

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
