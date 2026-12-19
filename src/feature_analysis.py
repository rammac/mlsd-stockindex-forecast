"""
Feature analysis (T7, Part A): how the 9 features relate to each other and
to the label, measured before any model is trained.

Questions answered (the brief's words):
  - Are there correlated, anticorrelated or orthogonal features?
      -> Spearman rank correlation matrix, per fold
  - How much independent information do the 9 features really carry?
      -> eigenvalues of that matrix and their "participation ratio"
  - Is any feature a near-copy of the others?
      -> VIF (Variance Inflation Factor)
  - Does each feature, on its own, say anything about the label?
      -> mutual information with the Buy/Hold/Sell label, with a
         permutation p-value

Leakage rule: every number here is computed on a fold's TRAINING rows only.
Validation and test rows are never read, so nothing in this file can leak
information about the years we evaluate on.

Output tables (stored in the database by main.py):
  feature_correlation : fold, feature_a, feature_b, spearman
  feature_eigen       : fold, component, eigenvalue, cumulative_share
  feature_relevance   : fold, feature, group, vif, rank_corr_z,
                        mutual_info, mutual_info_p

Abbreviations:
  VIF = Variance Inflation Factor: 1 / (1 - R^2) when one feature is
        predicted from all the others by linear regression. 1 means no
        overlap; above 10 is the usual "near-duplicate" alarm.
  MI  = Mutual Information, in nats (natural-log units). 0 means the feature
        tells us nothing about the label.
  z   = forward return divided by sigma, i.e. the next return measured in
        units of the current volatility (what the label thresholds).
"""

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)

MI_BINS = 5                 # quantile bins used to discretise each feature for MI
MI_PERMUTATIONS = 200       # label shuffles used for the MI p-value


def rank_rows(rows):
    """Replace each value by its rank inside its column (ties get the average rank)."""
    return rows.rank(method="average")


def spearman_matrix(rows):
    """
    Spearman rank correlation between every pair of feature columns.

    Spearman = the ordinary (Pearson) correlation of the ranks. We use ranks
    because returns have fat tails: a few crash days would dominate a plain
    correlation.
    """
    return rank_rows(rows).corr()


def effective_dimension(correlation):
    """
    Eigenvalues of the correlation matrix, largest first, and the
    participation ratio (sum of eigenvalues)^2 / sum of (eigenvalue^2).

    If the 9 features were unrelated, every eigenvalue would be 1 and the
    ratio would be 9. If they were all copies of one signal, the ratio would
    be 1. So the ratio reads as "how many independent features we really have".
    """
    eigenvalues = np.linalg.eigvalsh(correlation.to_numpy())   # ascending order
    eigenvalues = eigenvalues[::-1]                             # largest first
    participation = eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()
    return eigenvalues, participation


def variance_inflation(rows):
    """
    VIF of each feature: regress it on all the other features (with an
    intercept) using least squares, then VIF = 1 / (1 - R^2).
    """
    values = rows.to_numpy(dtype="float64")
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    result = {}
    for column, name in enumerate(rows.columns):
        target = values[:, column]
        others = np.delete(values, column, axis=1)
        design = np.column_stack([np.ones(len(others)), others])
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        residual = target - design @ coefficients
        r_squared = 1.0 - (residual ** 2).sum() / ((target - target.mean()) ** 2).sum()
        result[name] = 1.0 / (1.0 - r_squared)
    return pd.Series(result)


def quantile_bins(values, bin_count):
    """Bin number 0 .. bin_count-1 for each value, with equal-count bins."""
    inner_edges = np.quantile(values, np.linspace(0, 1, bin_count + 1)[1:-1])
    return np.searchsorted(inner_edges, values, side="right")


def mutual_information_from_bins(bins, labels, bin_count, class_count):
    """
    MI between two discrete variables:
        MI = sum over cells of p(bin, label) * ln( p(bin, label) / (p(bin) p(label)) )
    The joint counts come from one bincount, so this is fast enough to repeat
    hundreds of times for the permutation test.
    """
    joint = np.bincount(bins * class_count + labels, minlength=bin_count * class_count)
    joint = joint.reshape(bin_count, class_count) / len(labels)
    p_bin = joint.sum(axis=1, keepdims=True)
    p_label = joint.sum(axis=0, keepdims=True)
    expected = p_bin @ p_label
    filled = joint > 0
    return float((joint[filled] * np.log(joint[filled] / expected[filled])).sum())


def mutual_information_test(values, labels, rng):
    """
    MI of one feature with the label, and a permutation p-value: the share
    of label shuffles whose MI is at least as large as the real one.
    Shuffling breaks any real link, so the shuffles show what MI pure chance
    produces with this many rows (MI is never exactly 0 on finite data).
    """
    class_count = len(config.CLASS_NAMES)
    bins = quantile_bins(values, MI_BINS)
    real = mutual_information_from_bins(bins, labels, MI_BINS, class_count)

    at_least_as_large = 0
    for _ in range(MI_PERMUTATIONS):
        shuffled = rng.permutation(labels)
        if mutual_information_from_bins(bins, shuffled, MI_BINS, class_count) >= real:
            at_least_as_large += 1
    p_value = (at_least_as_large + 1) / (MI_PERMUTATIONS + 1)   # +1: never report exactly 0
    return real, p_value


def group_of(feature):
    """Name of the feature group (config.FEATURE_GROUPS) a feature belongs to."""
    for group_name, members in config.FEATURE_GROUPS.items():
        if feature in members:
            return group_name
    return "none"


def analyse_fold(train_rows, fold_number, rng):
    """All Part A measurements for one fold's training rows."""
    features = train_rows[config.FEATURE_COLUMNS]
    labels = train_rows["label"].to_numpy(dtype="int64")
    z = (train_rows["fwd_return"] / train_rows["sigma"]).to_numpy()

    correlation = spearman_matrix(features)
    correlation_rows = []
    for feature_a in config.FEATURE_COLUMNS:
        for feature_b in config.FEATURE_COLUMNS:
            correlation_rows.append({"fold": fold_number, "feature_a": feature_a,
                                     "feature_b": feature_b,
                                     "spearman": correlation.loc[feature_a, feature_b]})

    eigenvalues, participation = effective_dimension(correlation)
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    eigen_rows = []
    for component, (value, share) in enumerate(zip(eigenvalues, cumulative), start=1):
        eigen_rows.append({"fold": fold_number, "component": component,
                           "eigenvalue": value, "cumulative_share": share})

    vif = variance_inflation(features)
    z_ranks = pd.Series(z).rank().to_numpy()
    relevance_rows = []
    for feature in config.FEATURE_COLUMNS:
        values = features[feature].to_numpy(dtype="float64")
        feature_ranks = pd.Series(values).rank().to_numpy()
        mutual_info, p_value = mutual_information_test(values, labels, rng)
        relevance_rows.append({
            "fold": fold_number,
            "feature": feature,
            "group": group_of(feature),
            "vif": vif[feature],
            "rank_corr_z": np.corrcoef(feature_ranks, z_ranks)[0, 1],
            "mutual_info": mutual_info,
            "mutual_info_p": p_value,
        })

    log.info("  fold %d: %d training rows, participation ratio %.1f of %d, max VIF %.1f (%s)",
             fold_number, len(train_rows), participation, len(config.FEATURE_COLUMNS),
             vif.max(), vif.idxmax())
    return correlation_rows, eigen_rows, relevance_rows


def run_feature_analysis(feature_daily, folds):
    """
    Run Part A on every fold's training rows and return the three tables.
    Seeded, so the permutation p-values are the same on every run.
    """
    rng = np.random.default_rng(config.SEEDS[0])
    all_correlation, all_eigen, all_relevance = [], [], []
    for fold in folds:
        train_rows = feature_daily.iloc[fold.train_positions]
        correlation_rows, eigen_rows, relevance_rows = analyse_fold(train_rows, fold.number, rng)
        all_correlation += correlation_rows
        all_eigen += eigen_rows
        all_relevance += relevance_rows

    correlation_table = pd.DataFrame(all_correlation)
    eigen_table = pd.DataFrame(all_eigen)
    relevance_table = pd.DataFrame(all_relevance)
    log_strongest_pairs(correlation_table, folds[-1].number)
    return correlation_table, eigen_table, relevance_table


def log_strongest_pairs(correlation_table, fold_number, count=4):
    """Log the most correlated (or anticorrelated) feature pairs of one fold."""
    rows = correlation_table[(correlation_table["fold"] == fold_number)
                             & (correlation_table["feature_a"] < correlation_table["feature_b"])]
    order = rows["spearman"].abs().sort_values(ascending=False).index[:count]
    pairs = ", ".join("%s~%s %+.2f" % (rows.loc[i, "feature_a"], rows.loc[i, "feature_b"],
                                       rows.loc[i, "spearman"]) for i in order)
    log.info("  strongest pairs (fold %d training rows): %s", fold_number, pairs)
