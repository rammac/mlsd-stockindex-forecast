# DAPS final project: S&P 500 Buy/Hold/Sell policy

Run everything with:

    conda env create -f environment.yml
    conda activate daps-sp500
    python main.py

## Layout (data stage, T3)

| File | What it does |
|---|---|
| `main.py` | Single entry point. Sets seeds and logging, then runs each stage in order |
| `config.py` | Dates, the catalogue of series, retry settings and file paths |
| `src/sources.py` | `YahooClient` and `FredClient`: download one series, retry with backoff, return `date, field, value` rows |
| `src/database.py` | `MarketDatabase`: the SQLite file with tables `raw_observation` and `ingest_log` |
| `src/acquisition.py` | `DataAcquirer`: cache-first loop (check the DB, fetch only missing dates, fall back to the snapshot) |
| `src/snapshot.py` | Writes and reads the committed CSV snapshot and checks its SHA-256 checksums |
| `src/alignment.py` | `build_daily_aligned`: joins all sources onto S&P 500 trading days without look-ahead |
| `data/snapshot/` | Frozen copy of the raw data plus `checksums.json` (committed) |
| `data/market.db` | Local database, rebuilt by `main.py` (not committed) |

## Data

| Series | Source | Fields | Use |
|---|---|---|---|
| `^GSPC` | Yahoo Finance chart API | open, high, low, close, volume | Target and trading calendar |
| `SPY` | Yahoo Finance chart API | adjclose, volume | Cross-check only |
| `VIXCLS` | FRED CSV (no key) | close | External feature |
| `DGS10` | FRED CSV (no key) | yield | External feature, lagged one day |

Window: 2020-01-01 to 2025-12-31, daily.
