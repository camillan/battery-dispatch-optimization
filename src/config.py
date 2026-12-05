"""Project-wide settings, kept in one place so every script agrees."""

from pathlib import Path

# --- Folders ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# --- Market data -----------------------------------------------------------
# SP15 = the Southern California trading hub. CAISO's name for it:
LOCATION = "TH_SP15_GEN-APND"
# CAISO runs on Pacific time; 2025 is our study (test) year. Earlier years are
# history only: forecasts may learn from them, but results are never scored on them.
TIMEZONE = "US/Pacific"
YEAR = 2025
HISTORY_YEARS = [2024]

# --- Battery ---------------------------------------------------------------
POWER_MW = 1.0              # max charge or discharge rate
ENERGY_MWH = 4.0            # storage capacity (a "4-hour" battery)
ROUND_TRIP_EFFICIENCY = 0.85  # 85% of energy put in comes back out
# Battery wear, charged per MWh discharged (one discharge per cycle, so each cycle
# is counted once). Fixed up front, not tuned on 2025. Rough basis: ~$150k per MWh
# to replace cells, ~6,000 full cycles of life -> ~$27/MWh; studies use ~$10-40.
WEAR_COST_PER_MWH = 20.0
