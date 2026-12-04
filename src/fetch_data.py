"""Download CAISO day-ahead hourly prices for the SP15 trading hub.

Saves one parquet file per month in data/raw/. Months that are already saved
are skipped, so it is safe to re-run if it stops partway.

Run from the project folder:
    .venv/bin/python -m src.fetch_data --test   # first week of Jan, prints only
    .venv/bin/python -m src.fetch_data          # all of 2025, saves to data/raw/
    .venv/bin/python -m src.fetch_data --year 2024   # history year
"""

import argparse
import logging
import time

import gridstatus
import pandas as pd

from src import config

# CAISO's public server sometimes hangs up when it gets requests close together.
# Wait this many seconds before each retry, then give up on that month.
RETRY_WAITS = [15, 30, 60, 120]
PAUSE_BETWEEN_MONTHS = 10

# Hide gridstatus's chatty progress messages; keep warnings.
logging.getLogger("gridstatus").setLevel(logging.WARNING)


def month_ranges(year: int, tz: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) pairs for each month; end is the next month's start (exclusive)."""
    starts = pd.date_range(f"{year}-01-01", periods=13, freq="MS", tz=tz)
    return list(zip(starts[:-1], starts[1:]))


def expected_hours(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Hours between two Pacific-time timestamps. Accounts for daylight saving
    (March has one hour fewer, November one more)."""
    return int((end - start) / pd.Timedelta(hours=1))


def fetch_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Ask CAISO (via gridstatus) for hourly day-ahead prices in [start, end)."""
    caiso = gridstatus.CAISO()
    return caiso.get_lmp(
        date=start,
        end=end,
        market="DAY_AHEAD_HOURLY",
        locations=[config.LOCATION],
    )


def fetch_with_retries(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
    """fetch_range, but wait and try again if CAISO refuses. None if all tries fail."""
    for attempt, wait in enumerate([0] + RETRY_WAITS):
        if wait:
            print(f"  {start:%Y-%m}: CAISO didn't respond, waiting {wait}s (retry {attempt})")
            time.sleep(wait)
        try:
            return fetch_range(start, end)
        except Exception as e:
            last_error = e
    print(f"  {start:%Y-%m}: FAILED after retries ({type(last_error).__name__}). Re-run later.")
    return None


def report(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> None:
    got, want = len(df), expected_hours(start, end)
    flag = "" if got == want else f"   <-- WARNING: expected {want}"
    print(
        f"  {start:%Y-%m-%d} to {end:%Y-%m-%d}: {got} hourly rows{flag}, "
        f"price ${df['LMP'].min():.2f} to ${df['LMP'].max():.2f}/MWh"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="fetch one week, save nothing")
    parser.add_argument("--year", type=int, default=config.YEAR, help="year to download")
    args = parser.parse_args()

    if args.test:
        start = pd.Timestamp(f"{args.year}-01-01", tz=config.TIMEZONE)
        end = start + pd.Timedelta(days=7)
        df = fetch_range(start, end)
        report(df, start, end)
        print("\nFirst rows:\n", df.head().to_string())
        return

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for start, end in month_ranges(args.year, config.TIMEZONE):
        path = config.RAW_DIR / f"caiso_da_sp15_{start:%Y-%m}.parquet"
        if path.exists():
            print(f"  {start:%Y-%m}: already saved, skipping")
            continue
        df = fetch_with_retries(start, end)
        if df is not None:
            report(df, start, end)
            df.to_parquet(path, index=False)
        time.sleep(PAUSE_BETWEEN_MONTHS)

    print(f"\nRaw files are in {config.RAW_DIR}")


if __name__ == "__main__":
    main()
