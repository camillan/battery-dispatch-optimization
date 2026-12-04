"""Tests for src/clean_data.py, using tiny made-up tables (no real data needed)."""

import pandas as pd
import pytest

from src.clean_data import add_date_columns, check_hourly, load_prices, load_raw, tidy

TZ = "US/Pacific"


def fake_raw(start: str, hours: int) -> pd.DataFrame:
    """A small table shaped like gridstatus output, with made-up prices."""
    times = pd.date_range(start, periods=hours, freq="h", tz=TZ)
    return pd.DataFrame({
        "Time": times,
        "Interval Start": times,
        "Interval End": times + pd.Timedelta(hours=1),
        "Market": "DAY_AHEAD_HOURLY",
        "Location": "TH_SP15_GEN-APND",
        "Location Type": "Trading Hub",
        "LMP": [float(i) for i in range(hours)],
        "Energy": 1.0,
        "Congestion": 0.0,
        "Loss": 0.0,
    })


def test_load_raw_combines_monthly_files(tmp_path):
    fake_raw("2025-01-01", 5).to_parquet(tmp_path / "caiso_da_sp15_2025-01.parquet")
    fake_raw("2025-02-01", 3).to_parquet(tmp_path / "caiso_da_sp15_2025-02.parquet")
    assert len(load_raw(tmp_path, 2025)) == 8


def test_load_raw_reads_only_the_requested_year(tmp_path):
    fake_raw("2024-12-01", 4).to_parquet(tmp_path / "caiso_da_sp15_2024-12.parquet")
    fake_raw("2025-01-01", 5).to_parquet(tmp_path / "caiso_da_sp15_2025-01.parquet")
    assert len(load_raw(tmp_path, 2024)) == 4
    assert len(load_raw(tmp_path, 2025)) == 5


def test_load_raw_complains_when_folder_is_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path, 2025)


def test_load_prices_stacks_years_in_time_order(tmp_path):
    for start in ["2025-01-01", "2024-12-31"]:
        df = add_date_columns(tidy(fake_raw(start, 24)))
        df.to_parquet(tmp_path / f"prices_{start[:4]}.parquet")
    both = load_prices([2025, 2024], tmp_path)
    assert len(both) == 48
    assert both["interval_start"].is_monotonic_increasing


def test_tidy_keeps_renamed_columns_sorted_by_time():
    shuffled = fake_raw("2025-01-01", 4).iloc[[2, 0, 3, 1]]
    df = tidy(shuffled)
    assert list(df.columns) == ["interval_start", "lmp", "energy", "congestion", "loss"]
    assert df["interval_start"].is_monotonic_increasing


def test_check_hourly_passes_on_complete_day():
    df = tidy(fake_raw("2025-01-01", 24))
    check_hourly(df, pd.Timestamp("2025-01-01", tz=TZ), pd.Timestamp("2025-01-02", tz=TZ))


def test_check_hourly_catches_missing_hour():
    df = tidy(fake_raw("2025-01-01", 24)).drop(index=5)
    with pytest.raises(ValueError, match="missing"):
        check_hourly(df, pd.Timestamp("2025-01-01", tz=TZ), pd.Timestamp("2025-01-02", tz=TZ))


def test_check_hourly_catches_duplicate_hour():
    df = tidy(fake_raw("2025-01-01", 24))
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        check_hourly(df, pd.Timestamp("2025-01-01", tz=TZ), pd.Timestamp("2025-01-02", tz=TZ))


def test_check_hourly_accepts_23_hour_daylight_saving_day():
    # Clocks jump forward on 2025-03-09, so that day really has 23 hours.
    df = tidy(fake_raw("2025-03-09", 23))
    check_hourly(df, pd.Timestamp("2025-03-09", tz=TZ), pd.Timestamp("2025-03-10", tz=TZ))


def test_add_date_columns_on_daylight_saving_day():
    df = add_date_columns(tidy(fake_raw("2025-03-09", 23)))
    assert (df["date"] == pd.Timestamp("2025-03-09").date()).all()
    assert 2 not in df["hour"].values  # 2 a.m. doesn't exist that day
    assert df["hour"].tolist()[:3] == [0, 1, 3]
