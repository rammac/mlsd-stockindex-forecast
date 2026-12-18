"""
Walk-forward splits (T5, decision D4).

A "decision position" is the row number (in feature_daily) of the day t on
which a decision is made. Each data point is identified by its decision
position; its input window is rows t-19 .. t and its label looks at the
opens of t+1 and t+2.

Fold layout, for each test year (expanding training window):

    [ train: from the first data point ] gap [ validation: 126 days ] gap [ test: one calendar year ]

    gap = PURGE_DAYS (2) + EMBARGO_DAYS (5) trading days

  - Purge: a label at day t reaches open(t+2). Leaving 2 days means the last
    label of one block is fully known before the next block starts.
  - Embargo: 5 more days, because volatility clusters, so the days just
    before a boundary share information with the days just after it.

Random K-fold cross-validation is not used: it would put future days in
training, next to the test days they are correlated with.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


@dataclass
class Fold:
    """One walk-forward fold: which decision positions go where."""
    number: int                 # 1, 2, 3, 4
    test_year: int
    train_positions: np.ndarray
    val_positions: np.ndarray
    test_positions: np.ndarray

    @property
    def name(self):
        return "fold%d_test%d" % (self.number, self.test_year)


def decision_positions(row_count):
    """
    All rows that can be a data point:
      - the first one needs WARMUP_DAYS settled rows, then a full window
        of WINDOW_LENGTH rows ending on it
      - the last one needs open(t+2), so the final 2 rows are excluded
    """
    first = config.WARMUP_DAYS + config.WINDOW_LENGTH - 1
    last = row_count - 1 - config.LABEL_HORIZON_DAYS
    return np.arange(first, last + 1)


def make_walk_forward_folds(dates):
    """
    Build one Fold per year in config.TEST_YEARS.

    dates : the 'date' column of feature_daily (ISO strings), in order.
    """
    dates = pd.to_datetime(pd.Series(dates))
    positions = decision_positions(len(dates))
    years = dates.iloc[positions].dt.year.to_numpy()
    gap = config.PURGE_DAYS + config.EMBARGO_DAYS

    folds = []
    for number, test_year in enumerate(config.TEST_YEARS, start=1):
        test = positions[years == test_year]
        if len(test) == 0:
            raise ValueError("no data points in test year %d" % test_year)

        # Validation: the VALIDATION_DAYS decision days that end 'gap' days
        # before the first test day.
        last_val = test[0] - gap
        val = positions[(positions <= last_val) & (positions > last_val - config.VALIDATION_DAYS)]

        # Training: everything from the first data point up to 'gap' days
        # before the first validation day (the window grows with each fold).
        last_train = val[0] - gap
        train = positions[positions <= last_train]

        folds.append(Fold(number, test_year, train, val, test))
    return folds


def check_no_overlap(folds):
    """
    Raise an error if any label of an earlier block could see a price inside
    the next block. This is the leak-free guarantee of the splits, checked
    every run rather than trusted.

    A label at position p uses prices up to p + LABEL_HORIZON_DAYS, so we
    need: last train + horizon < first validation, and the same for
    validation -> test.
    """
    horizon = config.LABEL_HORIZON_DAYS
    for fold in folds:
        if fold.train_positions[-1] + horizon >= fold.val_positions[0]:
            raise ValueError("%s: training labels reach into validation" % fold.name)
        if fold.val_positions[-1] + horizon >= fold.test_positions[0]:
            raise ValueError("%s: validation labels reach into test" % fold.name)
    log.info("Split check passed: no label crosses a train/validation/test boundary")


def fold_summary(folds, feature_daily):
    """
    One row per fold and split: dates, count and class shares.
    Stored as the fold_split table and written to outputs/dataset_summary.csv.
    """
    dates = feature_daily["date"].to_numpy()
    labels = feature_daily["label"].to_numpy()
    rows = []
    for fold in folds:
        splits = [("train", fold.train_positions),
                  ("validation", fold.val_positions),
                  ("test", fold.test_positions)]
        for split_name, positions in splits:
            split_labels = labels[positions]
            row = {
                "fold": fold.number,
                "test_year": fold.test_year,
                "split": split_name,
                "first_date": dates[positions[0]],
                "last_date": dates[positions[-1]],
                "n_points": len(positions),
            }
            for class_index, class_name in enumerate(config.CLASS_NAMES):
                row["share_" + class_name.lower()] = round(
                    float(np.mean(split_labels == class_index)), 4)
            row["purge_days"] = config.PURGE_DAYS
            row["embargo_days"] = config.EMBARGO_DAYS
            rows.append(row)
    return pd.DataFrame(rows)
