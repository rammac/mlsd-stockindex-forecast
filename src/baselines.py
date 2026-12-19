"""
Non-learned baselines and reference policies (T6 decision D5).

Each baseline returns one action per test day (0 = Sell, 1 = Hold, 2 = Buy),
so it goes through exactly the same backtest and metrics as the model.

  buy_and_hold  always Buy: the business benchmark (doing nothing clever)
  momentum      Buy if the 5-day return is positive, else Sell
  always_hold   always Hold: sanity floor for macro-F1
  random_policy draws actions with the training set's class shares (seeded)
  oracle        the true label: upper bound, needs the future, never deployable

The logistic regression baseline needs a training loop, so it arrives with
the model training stage (T8).
"""

import numpy as np

from src.backtest import BUY, HOLD, SELL


def buy_and_hold(test_rows, train_labels, seed):
    return np.full(len(test_rows), BUY, dtype="int64")


def momentum(test_rows, train_labels, seed):
    """Uses the raw (unscaled) ret_5d known at the close of day t."""
    rising = test_rows["ret_5d"].to_numpy() > 0
    return np.where(rising, BUY, SELL).astype("int64")


def always_hold(test_rows, train_labels, seed):
    return np.full(len(test_rows), HOLD, dtype="int64")


def random_policy(test_rows, train_labels, seed):
    shares = np.bincount(train_labels, minlength=3) / len(train_labels)
    rng = np.random.default_rng(seed)
    return rng.choice(3, size=len(test_rows), p=shares).astype("int64")


def oracle(test_rows, train_labels, seed):
    return test_rows["label"].to_numpy().astype("int64")


# name -> (function, uses the seed?)
BASELINES = {
    "buy_and_hold": (buy_and_hold, False),
    "momentum": (momentum, False),
    "always_hold": (always_hold, False),
    "random": (random_policy, True),
    "oracle": (oracle, False),
}
