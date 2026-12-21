"""
Build the feature table and the labels (T5).

Input : clean_daily (one row per trading day, float64, from T4).
Output: feature_daily, one row per trading day with
          - the 9 model features (config.FEATURE_COLUMNS), unscaled
          - sigma         : 20-day EWMA volatility at day t (used by the label)
          - fwd_return    : log(open[t+2] / open[t+1]), the return the label describes
          - label         : 0 = Sell, 1 = Hold, 2 = Buy, -1 = no label (last 2 days)
          - in_warmup     : 1 for the first WARMUP_DAYS rows (EWMA still settling)

Two rules keep this table free of look-ahead:
  1. Every feature at day t uses data up to the close of day t only
     (differences with earlier days and EWMAs that only look backwards).
  2. Nothing here is fitted to the data. The EWMA span, the label constant k
     and the warm-up length are fixed numbers from config.py.
Because nothing is fitted, the table is the same for every walk-forward fold
and can be built once on the full date range. Everything that *is* fitted
(scaling, class weights) happens per fold in src/dataset.py.

Abbreviations used below:
  EWMA = Exponentially Weighted Moving Average
  VIX  = Cboe Volatility Index (market's expected 30-day volatility)
  SPY  = SPDR S&P 500 ETF (exchange-traded fund that tracks the index)
  DGS10 = FRED code for the 10-year US Treasury yield
"""

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)

NO_LABEL = -1
SELL, HOLD, BUY = 0, 1, 2


def ewma(values, span):
    """
    Exponentially Weighted Moving Average, written out as a loop so the maths
    is visible (it is also exactly what the C++ inference code will do):

        alpha   = 2 / (span + 1)
        avg[t]  = (1 - alpha) * avg[t-1] + alpha * value[t]

    The average starts at the first value that is not NaN (missing). Rows
    before it stay NaN. Only past and current values are used, never future
    ones.
    """
    alpha = 2.0 / (span + 1.0)
    result = np.full(len(values), np.nan)
    average = np.nan
    for i, value in enumerate(values):
        if np.isnan(value):
            result[i] = average
            continue
        if np.isnan(average):
            average = value                      # first real value starts the average
        else:
            average = (1.0 - alpha) * average + alpha * value
        result[i] = average
    return result


def ewma_volatility(daily_returns, span):
    """
    Volatility sigma_t = square root of the EWMA of squared daily returns.

    We treat the mean daily return as zero (about 0.05% a day against typical
    moves of 1.3%), so the variance is simply the average of r squared.
    Squaring also makes up and down moves count the same.
    """
    variance = ewma(np.asarray(daily_returns) ** 2, span)
    return np.sqrt(variance)


def build_feature_table(clean):
    """
    Return a DataFrame with the date and the 9 unscaled features.
    All maths is done in float64; the cast to float32 happens only at the
    very end of src/dataset.py (T4 measured why: 300x smaller rounding error).
    """
    close = clean["gspc_close"].to_numpy(dtype="float64")
    open_ = clean["gspc_open"].to_numpy(dtype="float64")
    high = clean["gspc_high"].to_numpy(dtype="float64")
    low = clean["gspc_low"].to_numpy(dtype="float64")
    vix = clean["vix_close"].to_numpy(dtype="float64")
    yield_10y = clean["dgs10_yield"].to_numpy(dtype="float64")
    volume = clean["spy_volume"].to_numpy(dtype="float64")

    log_close = np.log(close)
    previous_close = np.concatenate([[np.nan], close[:-1]])

    features = pd.DataFrame({"date": clean["date"].to_numpy()})

    # 1. 1-day log return: ln(close_t / close_t-1). Momentum or reversal.
    features["ret_1d"] = log_close - np.concatenate([[np.nan], log_close[:-1]])

    # 2. 5-day log return: ln(close_t / close_t-5). Weekly trend.
    features["ret_5d"] = log_close - np.concatenate([[np.nan] * 5, log_close[:-5]])

    # 3. Volatility regime. Log, because volatility is multiplicative and
    #    right-skewed (skew 2.9 raw vs 1.0 logged on fold 2's training rows).
    sigma = ewma_volatility(features["ret_1d"].to_numpy(), config.EWMA_SPAN)
    features["log_vol_20"] = np.log(sigma)

    # 4. Intraday range: ln(high_t / low_t), then logged for the same reason
    #    as volatility (skew 2.5 raw vs 0.2 logged).
    features["log_range"] = np.log(np.log(high / low))

    # 5. Overnight gap: ln(open_t / close_t-1). News between sessions,
    #    including what Asian and European markets did overnight.
    features["gap"] = np.log(open_ / previous_close)

    # 6. Fear level: log of VIX (VIX is also right-skewed).
    features["log_vix"] = np.log(vix)

    # 7. Fear shock: 1-day change in log VIX.
    features["dlog_vix"] = features["log_vix"].diff()

    # 8. Rate shock: 1-day change in the 10-year yield, in percentage points.
    #    The yield itself is already lagged one day in T3 (published next day).
    #    We use the change, not the level, because the level trends over time.
    features["d_dgs10"] = np.concatenate([[np.nan], np.diff(yield_10y)])

    # 9. Liquidity: SPY volume relative to its own 20-day EWMA, logged.
    #    A ratio, so it does not drift upward over the years.
    features["log_volume_ratio"] = np.log(volume / ewma(volume, config.EWMA_SPAN))

    features["sigma"] = sigma
    in_warmup = np.zeros(len(features), dtype="int64")
    in_warmup[:config.WARMUP_DAYS] = 1
    features["in_warmup"] = in_warmup
    return features


def add_labels(features, clean, label_k=config.LABEL_K):
    """
    Add fwd_return and label to the feature table (decisions D1 and D2).

    For a decision made after the close of day t:
        fwd_return_t = ln(open[t+2] / open[t+1])   bought at the next open,
                                                   held until the following open
        threshold_t  = LABEL_K * sigma_t           sigma_t is known at day t
        label        = Buy  if fwd_return_t >  threshold_t
                       Sell if fwd_return_t < -threshold_t
                       Hold otherwise

    fwd_return is kept in the table for the backtest in T8. It is never a
    model input (it is in the future).
    The last two days have no open(t+2) inside our data, so they get no label.
    label_k defaults to config.LABEL_K; T8's sensitivity study (--ablation)
    rebuilds the labels with 0.3 and 0.5.
    """
    log_open = np.log(clean["gspc_open"].to_numpy(dtype="float64"))
    count = len(log_open)

    fwd_return = np.full(count, np.nan)
    fwd_return[:count - 2] = log_open[2:] - log_open[1:count - 1]

    threshold = label_k * features["sigma"].to_numpy()

    label = np.full(count, NO_LABEL, dtype="int64")
    has_label = ~np.isnan(fwd_return) & ~np.isnan(threshold)
    label[has_label] = HOLD
    label[has_label & (fwd_return > threshold)] = BUY
    label[has_label & (fwd_return < -threshold)] = SELL

    labelled = features.copy()
    labelled["fwd_return"] = fwd_return
    labelled["label"] = label
    return labelled


def build_feature_daily(clean):
    """Features plus labels: the table stored as feature_daily."""
    table = add_labels(build_feature_table(clean), clean)

    # Safety check: after the warm-up, no feature may be missing.
    after_warmup = table.loc[table["in_warmup"] == 0, config.FEATURE_COLUMNS]
    missing = int(after_warmup.isna().sum().sum())
    if missing:
        raise ValueError("feature_daily has %d missing values after the warm-up" % missing)

    labelled = table[table["label"] != NO_LABEL]
    shares = labelled["label"].value_counts(normalize=True).sort_index()
    log.info("Feature table: %d days, %d features, label shares Sell/Hold/Buy = %s",
             len(table), len(config.FEATURE_COLUMNS),
             " / ".join("%.0f%%" % (100 * shares.get(k, 0)) for k in (SELL, HOLD, BUY)))
    return table
