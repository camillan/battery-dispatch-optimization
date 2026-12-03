"""Combine the raw monthly price files into one clean hourly table.

Reads data/raw/ (never modifies it) and writes data/processed/prices_2025.parquet.

Run from the project folder:
    .venv/bin/python -m src.clean_data
"""

from pathlib import Path

import pandas as pd

from src import config

# Raw gridstatus column -> our simpler name
COLUMNS = {
    "Interval Start": "interval_start",
    "LMP": "lmp",
    "Energy": "energy",
    "Congestion": "congestion",
    "Loss": "loss",
}


def load_raw(raw_dir: Path) -> pd.DataFrame:
    """Read every monthly parquet file in raw_dir and stack them into one table."""
    files = sorted(raw_dir.glob("caiso_da_sp15_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No raw price files in {raw_dir}. Run src.fetch_data first.")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns we need, rename them, and sort by time."""
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    return df.sort_values("interval_start").reset_index(drop=True)


def check_hourly(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Make sure there is exactly one row for every hour in [start, end).

    Raises ValueError listing any missing or duplicated hours. Compares in UTC,
    so daylight-saving changes don't confuse the check.
    """
    actual = pd.DatetimeIndex(df["interval_start"]).tz_convert("UTC")
    expected = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")

    duplicated = actual[actual.duplicated()]
    missing = expected.difference(actual)
    extra = actual.difference(expected)

    problems = []
    if len(duplicated):
        problems.append(f"{len(duplicated)} duplicated hours, e.g. {list(duplicated[:3])}")
    if len(missing):
        problems.append(f"{len(missing)} missing hours, e.g. {list(missing[:3])}")
    if len(extra):
        problems.append(f"{len(extra)} hours outside the date range, e.g. {list(extra[:3])}")
    if problems:
        raise ValueError("Hourly data check failed: " + "; ".join(problems))


def add_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the Pacific-time calendar day and hour of day (0-23).

    Daylight-saving days keep their real length: 23 rows in March (hour 2 is
    skipped) and 25 rows in November (hour 1 appears twice).
    """
    df = df.copy()
    local = df["interval_start"].dt.tz_convert(config.TIMEZONE)
    df["date"] = local.dt.date
    df["hour"] = local.dt.hour
    return df


def main() -> None:
    start = pd.Timestamp(f"{config.YEAR}-01-01", tz=config.TIMEZONE)
    end = pd.Timestamp(f"{config.YEAR + 1}-01-01", tz=config.TIMEZONE)

    df = tidy(load_raw(config.RAW_DIR))
    check_hourly(df, start, end)
    df = add_date_columns(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PROCESSED_DIR / f"prices_{config.YEAR}.parquet"
    df.to_parquet(out, index=False)

    hours_per_day = df.groupby("date").size()
    odd_days = hours_per_day[hours_per_day != 24]
    print(f"Saved {len(df)} hourly rows to {out}")
    print(f"Days: {len(hours_per_day)}  |  days not 24 hours long: {odd_days.to_dict()}")
    print(f"Price ($/MWh): min {df['lmp'].min():.2f}, mean {df['lmp'].mean():.2f}, "
          f"max {df['lmp'].max():.2f}  |  negative hours: {(df['lmp'] < 0).sum()}")


if __name__ == "__main__":
    main()
