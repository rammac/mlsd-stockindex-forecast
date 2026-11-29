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
# ---------------------------------------------------------------------------
SERIES = [
    {
        "series_id": "GSPC",
        "source": "yahoo",
        "symbol": "^GSPC",
        "fields": ["open", "high", "low", "close", "volume"],
        "role": "Target: S&P 500 index; its dates are the master trading calendar",
    },
    {
        "series_id": "SPY",
        "source": "yahoo",
        "symbol": "SPY",
        "fields": ["adjclose", "volume"],
        "role": "Cross-check only: tradable ETF that should track the index",
    },
    {
        "series_id": "VIX",
        "source": "fred",
        "symbol": "VIXCLS",
        "fields": ["close"],
        "role": "External: implied volatility, hypothesised to lead drawdowns",
    },
    {
        "series_id": "DGS10",
        "source": "fred",
        "symbol": "DGS10",
        "fields": ["yield"],
        "role": "External: 10-year Treasury yield, rates drove the 2022 bear market",
    },
]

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
