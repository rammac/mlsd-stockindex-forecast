"""
Per-fold datasets: scaling, windows and class weights (T5, decisions D3, D5, D6).

This module is model-agnostic. The same arrays feed the main LSTM model
and the small transformer ablation, so the comparison between the two
changes the architecture and nothing else.

What one data point looks like (D3):
    x : float32 array, shape (WINDOW_LENGTH, n_features) = (20, 9),
        the scaled features of days t-19 .. t, oldest first
    y : int64 class, 0 = Sell, 1 = Hold, 2 = Buy

Everything learned from data is fitted here, inside each fold, on that
fold's training rows only:
    - the robust scaler (median and IQR per feature)
    - the class weights (inverse class frequency)

Abbreviations:
    IQR  = Interquartile Range (75th percentile minus 25th percentile)
    LSTM = Long Short-Term Memory (the recurrent layer in the fixed model)
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


class RobustScaler:
    """
    Robust scaling (D5):  x_scaled = (x - median) / IQR, then clipped.

    Why median and IQR instead of mean and standard deviation: a handful of
    March 2020 days move the mean and standard deviation, but barely move
    the median and quartiles.

    Why clip to +-CLIP_LIMIT: an extreme day (e.g. -12.8% on 16 Mar 2020
    scales to about -9) would push the LSTM's sigmoid and tanh gates into
    their flat region, where gradients vanish. Clipped, it still reads as
    "an extreme down day" (-5). The limit is a fixed constant, not fitted.

    Inference note: the first Linear layer computes W.x' + b. Substituting
    x' = (x - median) / IQR gives (W / IQR).x + (b - W.median / IQR), so the
    scaling can be folded into the weights once and costs nothing at run time.
    """

    def __init__(self, clip_limit):
        self.clip_limit = clip_limit
        self.median = None
        self.iqr = None

    def fit(self, rows):
        """rows: 2-D float array (days x features) from the training period only."""
        self.median = np.median(rows, axis=0)
        q25 = np.percentile(rows, 25, axis=0)
        q75 = np.percentile(rows, 75, axis=0)
        self.iqr = q75 - q25
        # A feature that never changes would give IQR = 0; avoid dividing by zero.
        self.iqr[self.iqr == 0] = 1.0
        return self

    def transform(self, rows):
        scaled = (rows - self.median) / self.iqr
        return np.clip(scaled, -self.clip_limit, self.clip_limit)

    def count_clipped(self, rows):
        """How many values the clip would change (reported, for the audit trail)."""
        scaled = (rows - self.median) / self.iqr
        return int(np.sum(np.abs(scaled) > self.clip_limit))

    def as_rows(self, fold_number, feature_names):
        """One row per feature, for the scaler_params table."""
        rows = []
        for i, name in enumerate(feature_names):
            rows.append({"fold": fold_number, "feature": name,
                         "median": float(self.median[i]), "iqr": float(self.iqr[i]),
                         "clip_limit": self.clip_limit})
        return rows


@dataclass
class FoldDataset:
    """Everything one training run needs for one fold."""
    fold_number: int
    test_year: int
    x_train: np.ndarray            # (n_train, 20, 9) float32
    y_train: np.ndarray            # (n_train,) int64
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_dates: np.ndarray         # decision dates of the test points, in order
    test_fwd_returns: np.ndarray   # float64, for the backtest in T8
    train_fwd_returns: np.ndarray  # float64, only for the T7 representation probes (never an input)
    class_weights: np.ndarray      # (3,) float32, mean 1
    scaler: RobustScaler
    clipped_train_values: int      # how many training values the clip touched


def make_windows(scaled, end_positions, window_length):
    """
    Cut one window per decision position.

    scaled        : 2-D array (all days x features), already scaled
    end_positions : decision positions (row of day t)
    Returns an array of shape (len(end_positions), window_length, n_features),
    where window i holds rows end-window_length+1 .. end, oldest first.
    """
    windows = []
    for end in end_positions:
        start = end - window_length + 1
        windows.append(scaled[start:end + 1])
    return np.stack(windows)


def compute_class_weights(train_labels, class_count):
    """
    Inverse class frequency, normalised so the weights average 1.

    Example (fold 4, shares 28% Sell / 36% Hold / 36% Buy):
        1/0.28 = 3.57, 1/0.36 = 2.78, 1/0.36 = 2.78, mean 3.04
        -> Sell 1.17, Hold 0.91, Buy 0.91
    A missed Sell then costs about 1.3x a missed Buy in the loss.
    """
    counts = np.bincount(train_labels, minlength=class_count).astype("float64")
    counts[counts == 0] = 1.0                  # never divide by zero
    weights = 1.0 / (counts / counts.sum())
    weights = weights / weights.mean()
    return weights.astype("float32")


def build_fold_dataset(feature_daily, fold):
    """
    Turn the stored feature table into model-ready arrays for one fold.

    Steps (design doc section 2.2):
      1. Fit the scaler on every feature row that a training window touches.
         All of these rows are on or before the last training day.
      2. Scale all rows with that fold's scaler and clip.
      3. Cast to float32 (after all float64 maths is done).
      4. Cut windows for train, validation and test. Validation and test
         windows may read days from the block before them (that is their
         past); their labels never do (checked in src/splits.py).
      5. Class weights from the training labels only.
    """
    window = config.WINDOW_LENGTH
    values = feature_daily[config.FEATURE_COLUMNS].to_numpy(dtype="float64")
    labels = feature_daily["label"].to_numpy(dtype="int64")
    dates = feature_daily["date"].to_numpy()
    fwd_returns = feature_daily["fwd_return"].to_numpy(dtype="float64")

    # 1. Fit on the training rows only.
    first_fit_row = fold.train_positions[0] - window + 1
    last_fit_row = fold.train_positions[-1]
    fit_rows = values[first_fit_row:last_fit_row + 1]
    if last_fit_row >= fold.val_positions[0]:
        raise ValueError("fold %d: scaler would see validation rows" % fold.number)
    scaler = RobustScaler(config.CLIP_LIMIT).fit(fit_rows)
    clipped = scaler.count_clipped(fit_rows)

    # 2-3. Scale every row with this fold's numbers, then float32.
    #      Warm-up rows can hold NaN; no window ever reaches them (checked below).
    scaled = scaler.transform(values).astype("float32")

    # 4. Windows.
    x_train = make_windows(scaled, fold.train_positions, window)
    x_val = make_windows(scaled, fold.val_positions, window)
    x_test = make_windows(scaled, fold.test_positions, window)
    for name, array in [("train", x_train), ("validation", x_val), ("test", x_test)]:
        if np.isnan(array).any():
            raise ValueError("fold %d: missing values in %s windows" % (fold.number, name))

    y_train = labels[fold.train_positions]
    y_val = labels[fold.val_positions]
    y_test = labels[fold.test_positions]

    # 5. Class weights.
    class_weights = compute_class_weights(y_train, len(config.CLASS_NAMES))

    log.info("  fold %d (test %d): train %d, validation %d, test %d windows of %s; "
             "%d of %d training values clipped; class weights %s",
             fold.number, fold.test_year, len(y_train), len(y_val), len(y_test),
             "x".join(str(n) for n in x_train.shape[1:]), clipped, fit_rows.size,
             ", ".join("%.2f" % w for w in class_weights))

    return FoldDataset(
        fold_number=fold.number,
        test_year=fold.test_year,
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
        test_dates=dates[fold.test_positions],
        test_fwd_returns=fwd_returns[fold.test_positions],
        train_fwd_returns=fwd_returns[fold.train_positions],
        class_weights=class_weights,
        scaler=scaler,
        clipped_train_values=clipped,
    )


def iterate_minibatches(sample_count, batch_size, rng):
    """
    Yield index arrays for one training epoch (D6).

    The order of the training windows is shuffled with a seeded random
    generator (numpy.random.default_rng(seed)), so every run with the same
    seed sees the same batches. Time order is kept *inside* each window;
    leakage is prevented by the walk-forward split, not by batch order.
    Shuffling stops the model drifting towards whichever year came last.

    Usage in T8:
        rng = np.random.default_rng(seed)
        for epoch in range(epochs):
            for batch in iterate_minibatches(len(y_train), 64, rng):
                train_step(x_train[batch], y_train[batch])
    """
    order = rng.permutation(sample_count)
    for start in range(0, sample_count, batch_size):
        yield order[start:start + batch_size]


def build_all_fold_datasets(feature_daily, folds):
    """Build every fold's dataset and collect the audit rows for the database."""
    datasets = []
    scaler_rows = []
    for fold in folds:
        dataset = build_fold_dataset(feature_daily, fold)
        datasets.append(dataset)
        scaler_rows += dataset.scaler.as_rows(fold.number, config.FEATURE_COLUMNS)
    return datasets, pd.DataFrame(scaler_rows)
