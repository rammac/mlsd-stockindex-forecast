"""
Project settings in one place.

Everything that controls *what* data we collect lives here, so the rest of
the code never hard-codes a date, a ticker or a file path.
"""

import os

# ---------------------------------------------------------------------------
# Time span (inclusive). The brief allows 2020-01-01 to 2025-12-31 at most.
# We use all of it: it covers the COVID crash, the 2022 bear market,
# the 2023-24 rally and the 2025 tariff shock.
# ---------------------------------------------------------------------------
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

# ---------------------------------------------------------------------------
# Data catalogue: one entry per series we acquire.
#   series_id : our own name for the series (used as the key in the database)
#   source    : which API to call ("yahoo" or "fred")
#   symbol    : the identifier that API expects
#   fields    : which values we keep from the response
#   role      : why we collect it (for the report and the logs)
#   unit      : unit of the stored values (for the series_catalog table)
#   valid_range : (low, high) that every non-volume value must fall inside.
#                 These are fixed domain limits, not statistics of the data,
#                 so checking them can never leak information (T4).
# ---------------------------------------------------------------------------
SERIES = [
    {
        "series_id": "GSPC",
        "source": "yahoo",
        "symbol": "^GSPC",
        "fields": ["open", "high", "low", "close", "volume"],
        "role": "Target: S&P 500 index; its dates are the master trading calendar",
        "unit": "index points (volume: shares)",
        "valid_range": (100.0, 100000.0),
    },
    {
        "series_id": "SPY",
        "source": "yahoo",
        "symbol": "SPY",
        "fields": ["adjclose", "volume"],
        "role": "Cross-check only: tradable ETF that should track the index",
        "unit": "USD (volume: shares)",
        "valid_range": (10.0, 10000.0),
    },
    {
        "series_id": "VIX",
        "source": "fred",
        "symbol": "VIXCLS",
        "fields": ["close"],
        "role": "External: implied volatility, hypothesised to lead drawdowns",
        "unit": "index points",
        "valid_range": (5.0, 150.0),
    },
    {
        "series_id": "DGS10",
        "source": "fred",
        "symbol": "DGS10",
        "fields": ["yield"],
        "role": "External: 10-year Treasury yield, rates drove the 2022 bear market",
        "unit": "percent",
        "valid_range": (-1.0, 20.0),
    },
]

# ---------------------------------------------------------------------------
# Validation and cleaning rules (T4). All fixed constants chosen from domain
# knowledge, never computed from the data.
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 2               # bump when a derived table changes shape

# Expected NYSE trading days per year (2025 includes the 9 Jan closure
# for President Carter's funeral).
NYSE_DAYS_PER_YEAR = {2020: 253, 2021: 252, 2022: 251, 2023: 250, 2024: 252, 2025: 250}

MAX_STALE_DAYS = 4               # longest a carried value may be (long weekend + holiday)
MAX_RETURN_MISMATCH = 0.015      # ^GSPC vs SPY daily log-return gap that counts as suspicious
OUTLIER_ROBUST_Z = 5.0           # robust z-score above which a return is reported (not altered)

# ---------------------------------------------------------------------------
# Network behaviour
# ---------------------------------------------------------------------------
REQUEST_TIMEOUT_SECONDS = 15
MAX_ATTEMPTS = 3            # 1 try + 2 retries (worst case ~50s per series)
BACKOFF_SECONDS = 1.0       # waits 1s, then 2s, between attempts

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "market.db")            # local SQLite file (not committed)
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshot")        # frozen copy (committed)
CHECKSUM_FILE = os.path.join(SNAPSHOT_DIR, "checksums.json")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")              # reports and figures (not committed)
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
