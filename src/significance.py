"""
Statistical significance tests (T6 decision D6). NumPy only, seeded.

  paired_permutation_test : is the model's macro-F1 better than a baseline's?
                            Uses the 20 paired differences (5 seeds x 4 folds).
  block_bootstrap_ci      : confidence interval for the mean daily excess
                            return over buy-and-hold, resampling blocks of
                            consecutive days so volatility clusters stay together.
"""

import numpy as np

import config


def paired_permutation_test(differences, permutations, seed):
    """
    One-sided sign-flip permutation test for "mean difference > 0".

    Under the null hypothesis (no real difference) each paired difference is
    as likely to be positive as negative, so we flip signs at random and count
    how often the random mean is at least the observed mean.
    Returns (observed_mean, p_value).
    """
    differences = np.asarray(differences, dtype="float64")
    rng = np.random.default_rng(seed)
    observed = differences.mean()
    signs = rng.choice([-1.0, 1.0], size=(permutations, len(differences)))
    random_means = (signs * differences).mean(axis=1)
    # +1 in numerator and denominator: the observed arrangement is one of them
    p_value = (np.sum(random_means >= observed) + 1) / (permutations + 1)
    return float(observed), float(p_value)


def block_bootstrap_ci(daily_values, block_length, resamples, seed, level=0.95):
    """
    Moving-block bootstrap of the mean of a daily series.

    Each resample glues together randomly chosen blocks of `block_length`
    consecutive days until it is as long as the original series, then takes
    its mean. Returns (mean, lower, upper) of the central `level` interval.
    """
    values = np.asarray(daily_values, dtype="float64")
    count = len(values)
    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(count / block_length))
    last_start = count - block_length
    offsets = np.arange(block_length)
    means = np.zeros(resamples)
    for i in range(resamples):
        starts = rng.integers(0, last_start + 1, size=blocks_needed)
        positions = (starts[:, None] + offsets[None, :]).ravel()[:count]
        means[i] = values[positions].mean()
    tail = (1.0 - level) / 2.0 * 100.0
    lower, upper = np.percentile(means, [tail, 100.0 - tail])
    return float(values.mean()), float(lower), float(upper)


def annualise_daily_mean(daily_mean):
    """Simple annualisation of a mean daily return (x 252), for readable tables."""
    return daily_mean * config.TRADING_DAYS_PER_YEAR
