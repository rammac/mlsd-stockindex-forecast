"""
Train every model on every fold and seed, then score the test years with the
same harness as the baselines (T8, decisions D3, D5, D6, D7, D8).

Main steps:
  train_all_models     : config.MODEL_NAMES x 4 folds x config.SEEDS
  score_models         : test predictions through evaluation.evaluate_actions,
                         for both position rules and every cost (same columns
                         as the baseline_result table)
  significance_table   : paired sign-flip test on macro-F1, model vs baselines
                         and model vs model, over the (fold, seed) pairs
  streaming_agreement  : does carrying the LSTM memory day to day give the
                         same decisions as re-reading the 20-day window?

The test windows are only used after training, to score. Nothing here picks
a setting from a test year.
"""

import logging
import os
import time

import numpy as np
import pandas as pd
import torch

import config
from src import significance
from src.backtest import POSITION_RULES
from src.evaluation import evaluate_actions
from src.metrics import log_loss, macro_f1
from src.training import curve_rows, run_rows, train_one_run

log = logging.getLogger(__name__)

# Baselines the models are tested against (the oracle is an upper bound, not a rival).
RIVAL_BASELINES = ["buy_and_hold", "momentum", "always_hold", "random"]


def predict_logits(model, windows, feature_indices):
    """Logits (days, 3) for an array of windows, as float64 numpy."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(windows[:, :, feature_indices]))
    return logits.numpy().astype("float64")


def softmax(logits):
    """Probabilities from logits (only needed for the log loss, never to decide)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def train_all_models(fold_datasets, model_names, seeds):
    """
    Train each model on each fold with each seed.
    Returns (results keyed by (model, fold, seed), training_run rows, training_curve rows).
    """
    results = {}
    run_table, curve_table = [], []
    for model_name in model_names:
        start = time.perf_counter()
        for dataset in fold_datasets:
            for seed in seeds:
                result = train_one_run(model_name, dataset, seed)
                results[(model_name, dataset.fold_number, seed)] = result
                run_table.append(run_rows(result))
                curve_table += curve_rows(result)
            fold_runs = [results[(model_name, dataset.fold_number, s)] for s in seeds]
            log.info("  %-11s fold %d: best validation loss %.4f +- %.4f, best epoch %s",
                     model_name, dataset.fold_number,
                     np.mean([r.best_val_loss for r in fold_runs]),
                     np.std([r.best_val_loss for r in fold_runs], ddof=1),
                     "/".join(str(r.best_epoch) for r in fold_runs))
        log.info("  %s: %d runs in %.0f s", model_name, len(fold_datasets) * len(seeds),
                 time.perf_counter() - start)
    return results, pd.DataFrame(run_table), pd.DataFrame(curve_table)


def save_models(results):
    """Keep the trained weights (outputs/models/, not committed) for later inspection and export."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    for (model_name, fold_number, seed), result in results.items():
        path = os.path.join(config.MODEL_DIR, "%s_fold%d_seed%d.pt" % (model_name, fold_number, seed))
        torch.save(result.model.state_dict(), path)
    log.info("  saved %d model weight files to %s", len(results), config.MODEL_DIR)


def score_models(results, fold_datasets, model_names, seeds):
    """
    Score every run on its test year.

    Returns
      by_year       : one row per model x position rule x cost x test year,
                      metrics averaged over seeds (same columns as baseline_result,
                      plus the test log loss)
      run_scores    : one row per model x fold x seed at the headline setting
                      (used by the significance tests)
      daily_returns : keyed (model, rule, cost, seed) -> daily returns over all test years
      predictions   : one row per model x seed x test day (audit trail)
    """
    rows, run_scores, prediction_rows = [], [], []
    daily_returns = {}
    for model_name in model_names:
        for dataset in fold_datasets:
            labels = dataset.y_test
            per_seed = []
            for seed in seeds:
                result = results[(model_name, dataset.fold_number, seed)]
                logits = predict_logits(result.model, dataset.x_test, result.feature_indices)
                actions = logits.argmax(axis=1)
                test_loss = log_loss(labels, softmax(logits))
                per_seed.append((seed, actions, test_loss))
                run_scores.append({"model": model_name, "fold": dataset.fold_number,
                                   "test_year": dataset.test_year, "seed": seed,
                                   "macro_f1": macro_f1(labels, actions),
                                   "test_log_loss": test_loss,
                                   "best_val_loss": result.best_val_loss})
                for day, date in enumerate(dataset.test_dates):
                    prediction_rows.append({
                        "model": model_name, "fold": dataset.fold_number, "seed": seed,
                        "date": str(date)[:10], "label": int(labels[day]), "action": int(actions[day]),
                        "logit_sell": logits[day, 0], "logit_hold": logits[day, 1],
                        "logit_buy": logits[day, 2]})

            for rule in POSITION_RULES:
                for cost in config.COST_SENSITIVITY_BPS:
                    seed_metrics = []
                    for seed, actions, test_loss in per_seed:
                        metrics, daily = evaluate_actions(actions, labels, dataset.test_fwd_returns,
                                                          rule, cost)
                        metrics["test_log_loss"] = test_loss
                        seed_metrics.append(metrics)
                        daily_returns.setdefault((model_name, rule, cost, seed), []).append(daily)
                    row = {"policy": model_name, "position_rule": rule, "cost_bps": cost,
                           "test_year": dataset.test_year, "days": len(labels),
                           "runs": len(per_seed)}
                    for metric in seed_metrics[0]:
                        values = [m[metric] for m in seed_metrics]
                        row[metric] = float(np.mean(values))
                        row[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    rows.append(row)

    for key in daily_returns:
        daily_returns[key] = np.concatenate(daily_returns[key])
    return (pd.DataFrame(rows), pd.DataFrame(run_scores), daily_returns,
            pd.DataFrame(prediction_rows))


def significance_table(run_scores, baseline_by_year, model_names):
    """
    Paired sign-flip permutation test on macro-F1 (T6 D6), one-sided
    "model is better".

    Model vs a baseline: pairs are (fold, seed); the baseline's macro-F1 for
    that test year is subtracted (the random baseline's is its mean over seeds).
    Model vs model: pairs are the same (fold, seed), so both saw the same
    data order and initial seed.
    """
    headline = baseline_by_year[(baseline_by_year["cost_bps"] == config.COST_BPS)
                                & (baseline_by_year["position_rule"] == "target")]
    rows = []
    for model_name in model_names:
        mine = run_scores[run_scores["model"] == model_name].sort_values(["fold", "seed"])
        for rival in RIVAL_BASELINES:
            rival_f1 = headline[headline["policy"] == rival].set_index("test_year")["macro_f1"]
            differences = mine["macro_f1"].to_numpy() - rival_f1.loc[mine["test_year"]].to_numpy()
            rows.append(test_row(model_name, rival, differences))
        for rival in model_names:
            if rival == model_name:
                continue
            theirs = run_scores[run_scores["model"] == rival].sort_values(["fold", "seed"])
            differences = mine["macro_f1"].to_numpy() - theirs["macro_f1"].to_numpy()
            rows.append(test_row(model_name, rival, differences))
    return pd.DataFrame(rows)


def test_row(model_name, rival, differences):
    mean_difference, p_value = significance.paired_permutation_test(
        differences, config.PERMUTATIONS, seed=config.SEEDS[0])
    return {"model": model_name, "versus": rival, "pairs": len(differences),
            "mean_f1_difference": mean_difference, "p_value": p_value}


def streaming_agreement(result, dataset):
    """
    Streaming check for one LSTM run (closes the T5 caveat, design doc T8 1.3).

    The LSTM was trained on 20-day windows that start from zero memory. In
    use, we would rather run one LSTM step per new day and carry the memory,
    which is 20 times less work. Here the whole test year is fed once as one
    long sequence (starting with the 19 days before the first test day), and
    each day's decision is compared with the windowed decision.
    Returns (share of days with the same action, largest absolute logit gap).
    """
    model = result.model
    indices = result.feature_indices
    windowed = predict_logits(model, dataset.x_test, indices)

    first_window = dataset.x_test[0]
    last_days = dataset.x_test[:, -1]
    sequence = np.concatenate([first_window[:-1], last_days])[None, :, :]
    with torch.no_grad():
        states, _ = model.sequence_states(torch.from_numpy(sequence[:, :, indices]))
        streamed = model.head(states[0]).numpy().astype("float64")
    streamed = streamed[config.WINDOW_LENGTH - 1:]

    agreement = float(np.mean(streamed.argmax(axis=1) == windowed.argmax(axis=1)))
    largest_gap = float(np.max(np.abs(streamed - windowed)))
    return agreement, largest_gap


def streaming_table(results, fold_datasets, seeds):
    """Streaming check for every LSTM run."""
    rows = []
    for dataset in fold_datasets:
        for seed in seeds:
            agreement, gap = streaming_agreement(results[("lstm", dataset.fold_number, seed)], dataset)
            rows.append({"fold": dataset.fold_number, "test_year": dataset.test_year, "seed": seed,
                         "action_agreement": agreement, "max_logit_gap": gap})
    table = pd.DataFrame(rows)
    log.info("  streaming vs windowed LSTM decisions: %.1f%% of test days agree "
             "(lowest run %.1f%%), largest logit gap %.3f",
             100 * table["action_agreement"].mean(), 100 * table["action_agreement"].min(),
             table["max_logit_gap"].max())
    return table


def log_model_headline(pooled, run_scores, model_names):
    """One log line per model: pooled test results at the headline setting."""
    for model_name in model_names:
        row = pooled[(pooled["policy"] == model_name) & (pooled["position_rule"] == "target")].iloc[0]
        scores = run_scores[run_scores["model"] == model_name]
        log.info("  %-11s test macro-F1 %.3f +- %.3f, Sharpe %.2f, excess vs buy-and-hold "
                 "%+.1f%% a year [%+.1f%%, %+.1f%%]",
                 model_name, scores["macro_f1"].mean(), scores["macro_f1"].std(), row["sharpe"],
                 100 * row["excess_annual"], 100 * row["excess_annual_ci_low"],
                 100 * row["excess_annual_ci_high"])
