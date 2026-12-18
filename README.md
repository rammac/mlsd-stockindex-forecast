# DAPS final project: S&P 500 Buy/Hold/Sell policy

Run everything with:

    conda env create -f environment.yml
    conda activate daps-sp500
    python main.py

## Layout (data stages T3 and T4, dataset T5)

| File | What it does |
|---|---|
| `main.py` | Single entry point. Sets seeds and logging, then runs each stage in order |
| `config.py` | Dates, the catalogue of series, retry settings and file paths |
| `src/sources.py` | `YahooClient` and `FredClient`: download one series, retry with backoff, return `date, field, value` rows |
| `src/database.py` | `MarketDatabase`: the SQLite file with tables `raw_observation` and `ingest_log` |
| `src/acquisition.py` | `DataAcquirer`: cache-first loop (check the DB, fetch only missing dates, fall back to the snapshot) |
| `src/snapshot.py` | Writes and reads the committed CSV snapshot and checks its SHA-256 checksums |
| `src/alignment.py` | `build_daily_aligned`: joins all sources onto S&P 500 trading days without look-ahead |
| `src/data_validation.py` | T4 checks V1-V13 (schema, duplicates, calendar, ranges, OHLC order, missing values, staleness, outliers, ^GSPC vs SPY, snapshot checksums). Stops the run on any error-level failure |
| `src/cleaning.py` | `build_clean_daily`: the model-ready table `clean_daily` (fixed rules only, every change logged in `data_issue`) |
| `src/eda_plots.py` | T4 figures saved to `outputs/figures/` |
| `src/features.py` | `build_feature_daily`: the 9 features (returns, EWMA volatility, range, gap, VIX, 10Y change, volume ratio) and the Buy/Hold/Sell label. Nothing fitted, so the same for every fold |
| `src/splits.py` | `make_walk_forward_folds`: 4 expanding folds (test 2022-2025), 126-day validation, 2-day purge + 5-day embargo; `check_no_overlap` stops the run if a label crosses a boundary |
| `src/dataset.py` | `RobustScaler` (median / IQR, fitted per fold on training rows, clip at ±5), 20 x 9 windows, class weights, seeded mini-batches. Model-agnostic: feeds the LSTM and the transformer ablation |
| `src/dataset_plots.py` | T5 figures: fold timeline, label balance by year, example windows |
| `data/snapshot/` | Frozen copy of the raw data plus `checksums.json` (committed) |
| `data/market.db` | Local database, rebuilt by `main.py` (not committed) |
| `outputs/` | `validation_report.csv`, `dataset_summary.csv` and figures, rebuilt by `main.py` (not committed) |

## Database tables

| Table | One row per | Written by |
|---|---|---|
| `raw_observation` | series x date x field, exactly as the API sent it (never modified) | acquisition |
| `ingest_log` | acquisition attempt | acquisition |
| `series_catalog` | series: source, unit, valid range, role | `main.py` from `config.SERIES` |
| `daily_aligned` | trading day, all sources joined without look-ahead | alignment |
| `validation_result` | check per run | validation |
| `data_issue` | flagged value, with the action taken (kept / dropped / excluded) | validation |
| `clean_daily` | trading day, model inputs only, no empty cells | cleaning |
| `feature_daily` | trading day: 9 unscaled features, sigma, forward return, label | features |
| `fold_split` | fold x split: dates, count, class shares, purge, embargo | splits |
| `scaler_params` | fold x feature: median and IQR fitted on that fold's training rows | dataset |
| `schema_info` | schema version of the derived tables | `main.py` |

Abbreviations: EWMA = Exponentially Weighted Moving Average, IQR = Interquartile Range, VIX = Cboe Volatility Index, LSTM = Long Short-Term Memory.

## Data

| Series | Source | Fields | Use |
|---|---|---|---|
| `^GSPC` | Yahoo Finance chart API | open, high, low, close, volume | Target and trading calendar |
| `SPY` | Yahoo Finance chart API | adjclose, volume | Cross-check only |
| `VIXCLS` | FRED CSV (no key) | close | External feature |
| `DGS10` | FRED CSV (no key) | yield | External feature, lagged one day |

Window: 2020-01-01 to 2025-12-31, daily.
