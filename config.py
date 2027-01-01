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
SCHEMA_VERSION = 7               # bump when a derived table changes shape (3: T5 tables, 4: T6 baseline_result, 5: T7 feature tables, 6: T8 model tables, 7: inference tables)

# Expected NYSE trading days per year (2025 includes the 9 Jan closure
# for President Carter's funeral).
NYSE_DAYS_PER_YEAR = {2020: 253, 2021: 252, 2022: 251, 2023: 250, 2024: 252, 2025: 250}

MAX_STALE_DAYS = 4               # longest a carried value may be (long weekend + holiday)
MAX_RETURN_MISMATCH = 0.015      # ^GSPC vs SPY daily log-return gap that counts as suspicious
OUTLIER_ROBUST_Z = 5.0           # robust z-score above which a return is reported (not altered)

# ---------------------------------------------------------------------------
# Dataset assembly and sampling (T5). Design and justification:
# design doc T5, decisions D1-D6. Every value here is a fixed constant chosen
# before looking at test data, so none of them can leak test information.
# ---------------------------------------------------------------------------

# Features: the 9 model inputs, in the column order the model sees them.
FEATURE_COLUMNS = [
    "ret_1d",            # 1-day log return of the S&P 500 close
    "ret_5d",            # 5-day log return of the S&P 500 close
    "log_vol_20",        # log of the 20-day EWMA volatility of daily returns
    "log_range",         # log of the intraday high-low range
    "gap",               # overnight gap: log(open today / close yesterday)
    "log_vix",           # log of the VIX level
    "dlog_vix",          # 1-day change in log VIX
    "d_dgs10",           # 1-day change in the 10-year Treasury yield (percentage points)
    "log_volume_ratio",  # log(SPY volume / its 20-day EWMA)
]

# Feature groups (T7). Features that move together (see the T7 correlation
# analysis on training rows) are grouped, so importance is measured for the
# group as a whole: permuting one feature of a correlated pair understates it
# because its partner still carries the same information.
FEATURE_GROUPS = {
    "price action": ["ret_1d", "ret_5d", "gap"],
    "realised volatility": ["log_vol_20", "log_range"],
    "implied volatility (VIX)": ["log_vix", "dlog_vix"],
    "rates": ["d_dgs10"],
    "liquidity": ["log_volume_ratio"],
}

# EWMA = Exponentially Weighted Moving Average. A span of 20 days gives a
# smoothing factor alpha = 2 / (20 + 1), about 0.095: today's value gets 9.5%
# of the weight and the weights halve roughly every 7 trading days.
EWMA_SPAN = 20

# The first rows are only used to let the EWMA values settle. They never
# appear inside a model input window.
WARMUP_DAYS = 20

# Data point (D3): a window of the last 20 trading days x 9 features.
WINDOW_LENGTH = 20

# Label (D1, D2). Decide after the close of day t, trade at the next open:
# the label describes the return from open(t+1) to open(t+2).
# Buy if that return > +LABEL_K * sigma_t, Sell if < -LABEL_K * sigma_t,
# Hold otherwise. sigma_t is the 20-day EWMA volatility known at day t.
LABEL_K = 0.4
LABEL_HORIZON_DAYS = 2           # the label reaches 2 trading days ahead (open of t+2)
CLASS_NAMES = ["Sell", "Hold", "Buy"]   # class index 0, 1, 2

# Walk-forward splits (D4): expanding training window, one test year per fold.
TEST_YEARS = [2022, 2023, 2024, 2025]
VALIDATION_DAYS = 126            # about half a trading year, just before each test year
PURGE_DAYS = LABEL_HORIZON_DAYS  # last label of a block must end before the next block
EMBARGO_DAYS = 5                 # extra week of gap: volatility clusters across boundaries

# Scaling (D5): robust scaling, (x - median) / IQR, fitted on each fold's
# training rows only. IQR = Interquartile Range (75th minus 25th percentile).
CLIP_LIMIT = 5.0                 # scaled values are clipped to [-5, +5]

# Mini-batches (D6), used by the training loop in T8.
BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# Evaluation and backtest (T6)
# ---------------------------------------------------------------------------
# Seeds for every seeded run (model training in T8, the random baseline now).
SEEDS = [0, 1, 2, 3, 4]

# Backtest (D3): trade ^GSPC open -> open, the same return as the label.
# Cost in basis points (1 bp = 0.01%) per unit of position change:
# flat -> long = 2 bp, long -> short = 4 bp. Cash earns 0%.
COST_BPS = 2.0                          # headline cost
COST_SENSITIVITY_BPS = [0.0, 2.0, 5.0, 10.0]
TRADING_DAYS_PER_YEAR = 252             # used to annualise returns and the Sharpe ratio

# Significance (D6). Moving-block bootstrap: resample blocks of 10 consecutive
# test days (about two weeks) so volatility clusters stay together.
BOOTSTRAP_BLOCK_DAYS = 10
BOOTSTRAP_RESAMPLES = 2000
PERMUTATIONS = 10000                    # sign flips in the paired permutation test

# ---------------------------------------------------------------------------
# Training (T8). Design doc T8, decisions D1-D8. Every value is fixed before
# training; none is chosen by looking at a test year.
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 128                # every layer of the fixed architecture is 128 wide
DROPOUT = 0.2                    # between layers, training only

# Models trained in the default run, in the order they appear in tables.
#   lstm        : the brief's network (main model)
#   transformer : matched-size ablation (about the same parameter count)
#   logistic    : linear baseline on the last day's 9 features
MODEL_NAMES = ["lstm", "transformer", "logistic"]

# Optimiser: AdamW = Adam with decoupled weight decay (D2, fixed settings).
# The logistic baseline gets a larger step: it is one linear layer (a convex
# problem), and at 3e-4 it was still improving when it hit MAX_EPOCHS, i.e. it
# had not finished training. 1e-2 converges in a few epochs; checked on
# validation loss only (mean 1.084 vs 1.101 over folds).
LEARNING_RATES = {"lstm": 3e-4, "transformer": 3e-4, "logistic": 1e-2}
WEIGHT_DECAY = 1e-2
GRADIENT_CLIP_NORM = 1.0         # largest allowed size of the gradient vector

# Stopping (D3): early stopping on class-weighted validation cross-entropy.
MAX_EPOCHS = 100
PATIENCE_EPOCHS = 10             # stop after this many epochs without improvement
MIN_IMPROVEMENT = 1e-4           # smaller drops in validation loss do not count
MAX_TRAINING_SECONDS = 15 * 60   # brief: training must be cut off after 15 minutes

# Determinism (D4): one CPU thread, so results repeat exactly on any machine.
TORCH_THREADS = 1

# Extra retraining studies, only with `python main.py --ablation` (D8).
ABLATION_SEEDS = [0, 1, 2]
LABEL_K_SENSITIVITY = [0.3, 0.5]

# Feature impact (T7 Part B, decisions D4 and D5).
PERMUTATION_REPEATS = 10         # shuffles per feature group, fold and seed
OCCLUSION_BLOCKS = {             # blocks of the 20-day window, as lags (1 = today)
    "lags 1-5": (1, 5),
    "lags 6-10": (6, 10),
    "lags 11-20": (11, 20),
}

# Representation (T7 Part C, decision D6).
SATURATION_LEVEL = 0.95          # |h| above this counts as a saturated tanh output
RIDGE_PENALTY = 1.0              # ridge regression penalty for the linear probes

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
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")                # trained weights (not committed)
