"""Tests for src/forecasts.py, on made-up hourly tables."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import PRICE_COLUMNS
from src.clean_data import add_date_columns
from src import forecasts
from src.forecasts import FEATURES, LightGBMForecaster, make_features, naive, sarima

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


# --- LightGBM ---------------------------------------------------------------

def rows_for(df: pd.DataFrame, day: str) -> pd.DataFrame:
    return df[df["date"] == pd.Timestamp(day).date()]


def test_features_use_the_right_earlier_days():
    df = hourly("2025-04-01", "2025-04-10")  # price = day + hour/100
    X = make_features(df, rows_for(df, "2025-04-09"))
    h13 = X[X["hour"] == 13].iloc[0]
    assert h13["lag_1d"] == pytest.approx(8.13)
    assert h13["lag_2d"] == pytest.approx(7.13)
    assert h13["lag_7d"] == pytest.approx(2.13)
    assert h13["avg_7d"] == pytest.approx(np.mean([d + 0.13 for d in range(2, 9)]))
    assert h13["prev_day_min"] == pytest.approx(8.00)
    assert h13["prev_day_max"] == pytest.approx(8.23)


def test_features_never_use_the_target_day_or_later():
    # The leakage guard: scrambling day D and after must not change D's features.
    df = hourly("2025-04-01", "2025-04-12")
    before = make_features(df, rows_for(df, "2025-04-09"))
    scrambled = df.copy()
    scrambled.loc[scrambled["date"] >= pd.Timestamp("2025-04-09").date(), "lmp"] = 999.0
    after = make_features(scrambled, rows_for(scrambled, "2025-04-09"))
    pd.testing.assert_frame_equal(before, after)


def test_features_on_daylight_saving_days():
    # March 10's 2 a.m. takes March 9's 1 a.m. (March 9 skipped 2 a.m.).
    df = hourly("2025-03-02", "2025-03-11")
    X = make_features(df, rows_for(df, "2025-03-10"))
    assert X.loc[X["hour"] == 2, "lag_1d"].iloc[0] == pytest.approx(9.01)
    # November 2 has two 1 a.m. rows: both get the same features.
    df = hourly("2025-10-25", "2025-11-03")
    X = make_features(df, rows_for(df, "2025-11-02"))
    assert len(X) == 25
    ones = X[X["hour"] == 1]
    assert len(ones) == 2 and ones.iloc[0].equals(ones.iloc[1])


def test_holiday_flag():
    df = hourly("2025-06-25", "2025-07-06")
    X = make_features(df, rows_for(df, "2025-07-04"))
    assert (X["is_holiday"] == 1).all()


def lgbm_history(end: str) -> pd.DataFrame:
    """60 days of duck-shaped prices ending the day before `end`."""
    start = (pd.Timestamp(end) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    return duck_days(start, end)


def test_lightgbm_learns_the_daily_shape():
    df = lgbm_history("2025-05-03")
    history, target = split(df, "2025-05-02")
    forecast = LightGBMForecaster()(history, target)
    assert len(forecast) == 24
    assert forecast[19] - forecast[12] > 40  # evening well above midday


def test_lightgbm_trains_once_per_month_on_data_before_the_month():
    df = lgbm_history("2025-05-04")
    f = LightGBMForecaster()
    for day in ["2025-05-02", "2025-05-03"]:
        f(*split(df, day))
    assert list(f.models) == [pd.Timestamp("2025-05-01")]  # one model for May
    # May's model can't depend on May: scrambling May changes nothing it learned.
    scrambled = df.copy()
    scrambled.loc[scrambled["date"] >= pd.Timestamp("2025-05-01").date(), "lmp"] = 999.0
    g = LightGBMForecaster()
    history, target = split(scrambled, "2025-05-03")
    g(history, target)
    X = make_features(df, rows_for(df, "2025-04-30"))[FEATURES]
    np.testing.assert_allclose(f.models[pd.Timestamp("2025-05-01")].predict(X),
                               g.models[pd.Timestamp("2025-05-01")].predict(X))


def test_lightgbm_refuses_to_train_on_too_little_history():
    df = duck_days("2025-04-20", "2025-05-03")
    with pytest.raises(ValueError, match="too little history"):
        LightGBMForecaster()(*split(df, "2025-05-02"))
