# DAPS final project: S&P 500 Buy/Hold/Sell policy

Run everything with:

    conda env create -f environment.yml
    conda activate daps-sp500
    python main.py               # about 8 minutes on one CPU core
    python main.py --ablation    # also the retraining studies, about 10 minutes more

The default run trains 60 models (LSTM, transformer, logistic regression x 4
folds x 5 seeds) on one CPU thread so the results repeat exactly. Each run is
cut off at 15 minutes (it never gets close: the whole training stage takes
about 5.5 minutes). `--ablation` adds the T7 group ablation (LSTM retrained
without each feature group, 3 seeds) and the label k = 0.3 / 0.5 sensitivity.

## Layout (data stages T3 and T4, dataset T5, evaluation T6, feature analysis T7, training T8)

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
| `src/backtest.py` | Actions to positions (target: Buy +1 / Hold 0 / Sell -1; or long-only), daily returns after costs, Sharpe ratio, drawdown, turnover |
| `src/metrics.py` | Label metrics: confusion matrix, macro-F1, balanced accuracy, per-class recall, log loss |
| `src/baselines.py` | Buy-and-hold, momentum, always-Hold, random (seeded) and the oracle (true label, upper bound) |
| `src/significance.py` | Paired sign-flip permutation test and moving-block bootstrap interval (NumPy only, seeded) |
| `src/evaluation.py` | Runs any policy through the backtest and metrics per test year and pooled; sanity checks on the baselines. The model (T8) is scored by the same code |
| `src/policy_plots.py` | T6 figures: decision timeline and the utility that defines the label |
| `src/feature_analysis.py` | T7 Part A, on each fold's training rows only: Spearman correlation matrix, eigenvalues and effective dimension, VIF, mutual information with the label (permutation p-value, seeded) |
| `src/feature_plots.py` | T7 figures: correlation heatmap by feature group, eigenvalue spectrum, label relevance |
| `src/models.py` | `LSTMPolicy` (the brief's Linear-LSTM-LSTM-Linear network plus a 3-way policy head), `TransformerPolicy` (matched-size ablation, 283k vs 282k parameters), `LogisticPolicy` (linear baseline on the last day) |
| `src/training.py` | One training loop for every model: class-weighted cross-entropy, AdamW, seeded batches, early stopping on validation loss, 15-minute cap, determinism check |
| `src/model_evaluation.py` | Trains all models x folds x seeds, scores the test years with the T6 harness, significance tests against the baselines, streaming vs windowed LSTM check |
| `src/feature_impact.py` | T7 Part B: grouped permutation importance and time-block occlusion; with `--ablation`, group ablation (with the pre-registered drop rule) and the label k sensitivity |
| `src/representation.py` | T7 Part C: PCA of the LSTM's last hidden state, ridge probes, activation ranges (input to int8 calibration) |
| `src/inference.py` | Inference checks (Python): NumPy streaming LSTM checked against PyTorch on every test day, int8 decisions vs fp32, latency per decision, export of the models for the C++ extension, reading committed C++ results |
| `extension/` | Optional C++ inference bench (Eigen fp32 and int8), run by hand, never by `main.py`. See `extension/README.md` |
| `src/model_plots.py` | T8 figures (training curves, test results, equity curves, confusion matrix) and T7 Parts B/C figures |
| `data/snapshot/` | Frozen copy of the raw data plus `checksums.json` (committed) |
| `data/market.db` | Local database, rebuilt by `main.py` (not committed) |
| `outputs/` | `validation_report.csv`, `dataset_summary.csv`, `baselines_by_year.csv`, `baselines_pooled.csv`, `feature_relevance.csv`, `models_by_year.csv`, `models_pooled.csv`, `model_significance.csv`, figures and `models/` (trained weights), rebuilt by `main.py` (not committed) |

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
| `baseline_result` | baseline x position rule x cost x test year: trading and label metrics | evaluation |
| `feature_correlation` | fold x feature pair: Spearman rank correlation on training rows | feature analysis |
| `feature_eigen` | fold x principal component: eigenvalue and cumulative share | feature analysis |
| `feature_relevance` | fold x feature: group, VIF, rank correlation with the scaled forward return, mutual information and p-value | feature analysis |
| `training_run` | model x fold x seed: best epoch, epochs run, best validation loss, stop reason, seconds | training |
| `training_curve` | model x fold x seed x epoch: training and validation loss | training |
| `model_result` | model x position rule x cost x test year: same metrics as `baseline_result`, mean and sd over seeds | model evaluation |
| `model_prediction` | model x seed x test day: label, action and the 3 logits (audit trail of every decision) | model evaluation |
| `model_significance` | model x rival: mean macro-F1 difference and permutation p-value over (fold, seed) pairs | model evaluation |
| `streaming_check` | fold x seed: share of test days where streaming and windowed LSTM decisions agree | model evaluation |
| `feature_importance` | model x fold x seed x split x unit: loss increase and macro-F1 drop (permutation, occlusion) | feature impact |
| `representation_stats`, `representation_probe` | fold x seed x layer (activation ranges) and x target (probe R-squared) | representation |
| `inference_parity`, `inference_int8`, `inference_latency` | LSTM run: NumPy vs PyTorch logit gap; fold x seed int8 vs fp32 decisions; latency per implementation | inference |
| `group_ablation`, `label_k_sensitivity` | only after `--ablation`: retrained results per group / k, fold and seed | feature impact |
| `schema_info` | schema version of the derived tables | `main.py` |

Abbreviations: EWMA = Exponentially Weighted Moving Average, IQR = Interquartile Range, VIX = Cboe Volatility Index, LSTM = Long Short-Term Memory, bp = basis point (0.01%), F1 = harmonic mean of precision and recall, VIF = Variance Inflation Factor, AdamW = Adam optimiser with decoupled weight decay, PCA = Principal Component Analysis, fp32 / int8 = 32-bit float / 8-bit integer.

## Data

| Series | Source | Fields | Use |
|---|---|---|---|
| `^GSPC` | Yahoo Finance chart API | open, high, low, close, volume | Target and trading calendar |
| `SPY` | Yahoo Finance chart API | adjclose, volume | Cross-check only |
| `VIXCLS` | FRED CSV (no key) | close | External feature |
| `DGS10` | FRED CSV (no key) | yield | External feature, lagged one day |

Window: 2020-01-01 to 2025-12-31, daily.
