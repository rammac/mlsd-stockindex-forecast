"""
Evaluation harness (T6): run any policy through the backtest and the label
metrics, per test year and pooled over the 4 test years.

Used now for the baselines; the model training stage (T8) will call
evaluate_actions() with the network's argmax predictions, so the model and the
baselines are scored by the same code.

Outputs:
  baseline_result table / outputs/baselines_by_year.csv
      one row per baseline x position rule x cost x test year
  outputs/baselines_pooled.csv
      one row per baseline x position rule at the headline cost, over all
      1,001 test days, with a bootstrap 95% interval of the daily excess
      return over buy-and-hold
"""

import logging

import numpy as np
import pandas as pd

import config
from src import significance
from src.backtest import POSITION_RULES, run_backtest, sharpe_ratio, summarise_backtest
from src.baselines import BASELINES
from src.metrics import classification_summary

log = logging.getLogger(__name__)


def evaluate_actions(actions, labels, fwd_returns, position_rule, cost_bps):
    """
    Score one year of actions. Returns (metrics dictionary, daily returns).
    The label metrics do not depend on the position rule or the cost.
    """
    positions = POSITION_RULES[position_rule](actions)
    daily, equity = run_backtest(positions, fwd_returns, cost_bps)
    metrics = summarise_backtest(positions, daily, equity)
    metrics.update(classification_summary(labels, actions))
    return metrics, daily


def baseline_actions(name, test_rows, train_labels):
    """
    Actions of one baseline. A seeded baseline is run once per seed in
    config.SEEDS and returns a list of action arrays; others return a list of one.
    """
    function, uses_seed = BASELINES[name]
    if uses_seed:
        return [function(test_rows, train_labels, seed) for seed in config.SEEDS]
    return [function(test_rows, train_labels, None)]


def evaluate_baselines(feature_daily, folds):
    """
    Run every baseline on every test year, for both position rules and every
    cost in config.COST_SENSITIVITY_BPS. Seeded baselines are averaged over seeds.
    Returns (by_year table, daily returns keyed by (name, rule, cost, seed)).
    """
    rows = []
    daily_returns = {}
    for fold in folds:
        test_rows = feature_daily.iloc[fold.test_positions]
        train_labels = feature_daily["label"].to_numpy()[fold.train_positions]
        labels = test_rows["label"].to_numpy()
        fwd_returns = test_rows["fwd_return"].to_numpy()

        for name in BASELINES:
            runs = baseline_actions(name, test_rows, train_labels)
            for rule in POSITION_RULES:
                for cost in config.COST_SENSITIVITY_BPS:
                    run_metrics = []
                    for run_number, actions in enumerate(runs):
                        metrics, daily = evaluate_actions(actions, labels, fwd_returns, rule, cost)
                        run_metrics.append(metrics)
                        key = (name, rule, cost, run_number)
                        daily_returns.setdefault(key, []).append(daily)
                    row = {"policy": name, "position_rule": rule, "cost_bps": cost,
                           "test_year": fold.test_year, "days": len(labels),
                           "runs": len(runs)}
                    for metric in run_metrics[0]:
                        row[metric] = float(np.mean([m[metric] for m in run_metrics]))
                    rows.append(row)

    # Each list holds one array per test year, in fold order: join them.
    for key in daily_returns:
        daily_returns[key] = np.concatenate(daily_returns[key])
    return pd.DataFrame(rows), daily_returns


def pool_baselines(daily_returns, cost_bps, names=None):
    """
    Pooled results over all test days at one cost, with the moving-block
    bootstrap interval of (strategy - buy-and-hold) daily returns.
    Buy-and-hold under the target rule is the benchmark.
    For a seeded baseline every column is the mean over its seeds (the
    interval bounds too), which is a summary, not a single bootstrap interval.
    `names` defaults to the baselines; T8 passes the model names to pool the
    trained models with exactly the same code.
    """
    if names is None:
        names = list(BASELINES)
    benchmark = daily_returns[("buy_and_hold", "target", cost_bps, 0)]
    rows = []
    for name in names:
        for rule in POSITION_RULES:
            keys = [key for key in daily_returns
                    if key[0] == name and key[1] == rule and key[2] == cost_bps]
            sharpes, excess_means, lowers, uppers, totals = [], [], [], [], []
            for key in sorted(keys):
                daily = daily_returns[key]
                excess = daily - benchmark
                mean, lower, upper = significance.block_bootstrap_ci(
                    excess, config.BOOTSTRAP_BLOCK_DAYS, config.BOOTSTRAP_RESAMPLES,
                    seed=config.SEEDS[0])
                sharpes.append(sharpe_ratio(daily))
                totals.append(float(np.prod(1.0 + daily) - 1.0))
                excess_means.append(mean)
                lowers.append(lower)
                uppers.append(upper)
            rows.append({
                "policy": name, "position_rule": rule, "cost_bps": cost_bps,
                "days": len(benchmark), "runs": len(keys),
                "sharpe": float(np.mean(sharpes)),
                "total_return": float(np.mean(totals)),
                "excess_annual": significance.annualise_daily_mean(float(np.mean(excess_means))),
                "excess_annual_ci_low": significance.annualise_daily_mean(float(np.mean(lowers))),
                "excess_annual_ci_high": significance.annualise_daily_mean(float(np.mean(uppers))),
            })
    return pd.DataFrame(rows)


def check_baseline_sanity(by_year):
    """
    Cheap checks that the harness behaves as designed (T6 section 7).
    Raises AssertionError with a clear message if any fails.
      - the oracle predicts every label, so its macro-F1 is exactly 1
      - buy-and-hold trades once per year (flat -> long on day one)
      - always-Hold under the target rule never trades and earns exactly 0
      - the oracle beats buy-and-hold on Sharpe in every year
    """
    headline = by_year[(by_year["cost_bps"] == config.COST_BPS)
                       & (by_year["position_rule"] == "target")]
    oracle = headline[headline["policy"] == "oracle"].set_index("test_year")
    hold = headline[headline["policy"] == "always_hold"].set_index("test_year")
    market = headline[headline["policy"] == "buy_and_hold"].set_index("test_year")

    assert np.allclose(oracle["macro_f1"], 1.0), "oracle macro-F1 should be 1"
    assert np.allclose(market["turnover"], 1.0), "buy-and-hold should trade once a year"
    assert np.allclose(hold["total_return"], 0.0), "always-Hold should earn exactly 0"
    assert (oracle["sharpe"] > market["sharpe"]).all(), "oracle should beat buy-and-hold"
    log.info("Baseline sanity checks passed (oracle F1 = 1, buy-and-hold turnover = 1, "
             "always-Hold return = 0, oracle Sharpe > buy-and-hold)")


def log_headline(by_year):
    """One log line per test year for the headline setting."""
    headline = by_year[(by_year["cost_bps"] == config.COST_BPS)
                       & (by_year["position_rule"] == "target")]
    for year in sorted(headline["test_year"].unique()):
        parts = []
        for name in ["buy_and_hold", "momentum", "oracle"]:
            row = headline[(headline["test_year"] == year) & (headline["policy"] == name)].iloc[0]
            parts.append("%s %+.1f%% (Sharpe %.2f)" % (name, 100 * row["total_return"], row["sharpe"]))
        log.info("  %d: %s", year, ", ".join(parts))
