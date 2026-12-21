"""
Feature impact (T7 Part B, decisions D3, D4, D5) and the label k
sensitivity (T8 D8).

Default run, forward passes only (seconds):
  permutation_importance : shuffle one feature group's whole 20-day traces
                           across samples and measure how much the trained
                           LSTM's loss and macro-F1 get worse. Groups come
                           from the T7 correlation clusters
                           (config.FEATURE_GROUPS), so a correlated partner
                           cannot hide a feature's importance. Single
                           features are done too, for the appendix.
  occlusion_importance   : set a block of days in the window (lags 1-5,
                           6-10, 11-20) to 0, which is the training median
                           after robust scaling, and measure the same change.
                           Tells us how much history the model really uses.

Only with `python main.py --ablation` (retraining, about 10 minutes):
  run_group_ablation     : train the LSTM from scratch without each group
                           (3 seeds) and apply the rule written down in T7
                           before any result was seen: drop a group only if
                           validation loss improves on at least 3 of 4 folds
                           and by more than the seed standard deviation.
  run_label_k_sensitivity: rebuild the labels with k = 0.3 and 0.5, retrain,
                           and compare test macro-F1 and Sharpe with k = 0.4.

"Loss" below is the class-weighted cross-entropy used for training and
early stopping, so every number is on the same scale as the training curves.
"""

import logging

import numpy as np
import pandas as pd
import torch

import config
from src.dataset import build_all_fold_datasets
from src.evaluation import evaluate_actions
from src.features import add_labels
from src.metrics import macro_f1
from src.model_evaluation import predict_logits
from src.splits import make_walk_forward_folds
from src.training import train_one_run, weighted_cross_entropy

log = logging.getLogger(__name__)


def loss_and_f1(result, windows, labels, class_weights):
    """Class-weighted cross-entropy and macro-F1 of one trained model on some windows."""
    logits = predict_logits(result.model, windows, result.feature_indices)
    loss = weighted_cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels),
                                  torch.from_numpy(class_weights.astype("float64"))).item()
    return loss, macro_f1(labels, logits.argmax(axis=1))


def feature_units():
    """
    What gets shuffled: each group as a whole, then each single feature.
    Returns a list of (kind, name, column indices).
    """
    units = []
    for group, members in config.FEATURE_GROUPS.items():
        units.append(("group", group, [config.FEATURE_COLUMNS.index(m) for m in members]))
    for index, feature in enumerate(config.FEATURE_COLUMNS):
        units.append(("feature", feature, [index]))
    return units


def permutation_importance(result, windows, labels, class_weights, rng):
    """
    Rows of (unit, change in loss, change in macro-F1), averaged over
    config.PERMUTATION_REPEATS shuffles. A positive loss change means the
    model got worse without the information, so the unit mattered.
    """
    base_loss, base_f1 = loss_and_f1(result, windows, labels, class_weights)
    rows = []
    for kind, name, columns in feature_units():
        loss_changes, f1_changes = [], []
        for _ in range(config.PERMUTATION_REPEATS):
            shuffled = windows.copy()
            order = rng.permutation(len(windows))
            # Move each sample's whole 20-day trace of these columns to another
            # sample: the trace stays realistic, its link to the label breaks.
            shuffled[:, :, columns] = windows[order][:, :, columns]
            loss, f1 = loss_and_f1(result, shuffled, labels, class_weights)
            loss_changes.append(loss - base_loss)
            f1_changes.append(base_f1 - f1)
        rows.append({"method": "permutation", "kind": kind, "unit": name,
                     "loss_increase": float(np.mean(loss_changes)),
                     "f1_drop": float(np.mean(f1_changes))})
    return rows


def occlusion_importance(result, windows, labels, class_weights):
    """Rows of (block of lags, change in loss, change in macro-F1)."""
    base_loss, base_f1 = loss_and_f1(result, windows, labels, class_weights)
    length = windows.shape[1]
    rows = []
    for name, (first_lag, last_lag) in config.OCCLUSION_BLOCKS.items():
        occluded = windows.copy()
        # Lag 1 is the last row of the window (today), lag 20 the first.
        occluded[:, length - last_lag:length - first_lag + 1, :] = 0.0
        loss, f1 = loss_and_f1(result, occluded, labels, class_weights)
        rows.append({"method": "occlusion", "kind": "time block", "unit": name,
                     "loss_increase": loss - base_loss, "f1_drop": base_f1 - f1})
    return rows


def run_feature_impact(results, fold_datasets, seeds, model_name="lstm"):
    """
    Permutation and occlusion importance for every fold and seed of one
    model, on validation and on test windows. Returns the feature_importance table.
    """
    rows = []
    for dataset in fold_datasets:
        for seed in seeds:
            result = results[(model_name, dataset.fold_number, seed)]
            rng = np.random.default_rng(seed)
            for split, windows, labels in [("validation", dataset.x_val, dataset.y_val),
                                           ("test", dataset.x_test, dataset.y_test)]:
                found = permutation_importance(result, windows, labels, dataset.class_weights, rng)
                found += occlusion_importance(result, windows, labels, dataset.class_weights)
                for row in found:
                    row.update({"model": model_name, "fold": dataset.fold_number,
                                "seed": seed, "split": split})
                rows += found
    table = pd.DataFrame(rows)
    log_strongest(table)
    return table


def log_strongest(table):
    """Log the group and time-block results on validation windows."""
    validation = table[(table["split"] == "validation") & (table["kind"] != "feature")]
    summary = validation.groupby(["method", "unit"])["loss_increase"].agg(["mean", "std"])
    for (method, unit), row in summary.sort_values("mean", ascending=False).iterrows():
        log.info("    %-11s %-26s loss increase %+.4f (sd %.4f)", method, unit, row["mean"], row["std"])


# ---------------------------------------------------------------------------
# Retraining studies (only with --ablation)
# ---------------------------------------------------------------------------

def run_group_ablation(fold_datasets, full_results):
    """
    Retrain the LSTM without each feature group (config.ABLATION_SEEDS) and
    compare with the full model trained with the same seeds.
    Returns (one row per group x fold x seed, one decision row per group).
    """
    rows = []
    for group, members in config.FEATURE_GROUPS.items():
        dropped = [config.FEATURE_COLUMNS.index(m) for m in members]
        kept = [i for i in range(len(config.FEATURE_COLUMNS)) if i not in dropped]
        for dataset in fold_datasets:
            for seed in config.ABLATION_SEEDS:
                full = full_results[("lstm", dataset.fold_number, seed)]
                ablated = train_one_run("lstm", dataset, seed, feature_indices=kept)
                full_f1 = macro_f1(dataset.y_test, predict_logits(
                    full.model, dataset.x_test, full.feature_indices).argmax(axis=1))
                ablated_f1 = macro_f1(dataset.y_test, predict_logits(
                    ablated.model, dataset.x_test, kept).argmax(axis=1))
                rows.append({"group": group, "fold": dataset.fold_number, "seed": seed,
                             "full_val_loss": full.best_val_loss,
                             "ablated_val_loss": ablated.best_val_loss,
                             "val_loss_change": ablated.best_val_loss - full.best_val_loss,
                             "test_f1_change": ablated_f1 - full_f1})
        log.info("    without %-26s mean validation loss change %+.4f",
                 group, np.mean([r["val_loss_change"] for r in rows if r["group"] == group]))
    table = pd.DataFrame(rows)
    return table, apply_drop_rule(table)


def apply_drop_rule(table):
    """
    The rule pre-registered in T7 (decision D3), using validation loss only:
    drop a group if removing it lowers validation loss on at least 3 of the 4
    folds (fold mean over seeds) AND the mean improvement is larger than the
    standard deviation across seeds.
    """
    decisions = []
    for group, rows in table.groupby("group", sort=False):
        by_fold = rows.groupby("fold")["val_loss_change"].mean()
        folds_improved = int((by_fold < 0).sum())
        mean_improvement = float(-rows["val_loss_change"].mean())
        seed_sd = float(rows.groupby("fold")["ablated_val_loss"].std(ddof=1).mean())
        drop = folds_improved >= 3 and mean_improvement > seed_sd
        decisions.append({"group": group, "folds_improved": folds_improved,
                          "mean_val_improvement": mean_improvement, "seed_sd": seed_sd,
                          "decision": "drop" if drop else "keep"})
        log.info("    rule for %-26s improved on %d/4 folds, improvement %+.4f vs seed sd %.4f -> %s",
                 group, folds_improved, mean_improvement, seed_sd, "drop" if drop else "keep")
    return pd.DataFrame(decisions)


def run_label_k_sensitivity(clean, feature_daily, full_results, fold_datasets):
    """
    Rebuild the labels with each k in config.LABEL_K_SENSITIVITY, retrain the
    LSTM (config.ABLATION_SEEDS) and score the test years at the headline
    setting. The k = 0.4 rows reuse the main runs with the same seeds.
    Log losses are not comparable across k (the labels differ); macro-F1
    against each k's own labels and the Sharpe ratio are.
    """
    rows = []
    for dataset in fold_datasets:
        for seed in config.ABLATION_SEEDS:
            rows.append(k_row(config.LABEL_K, dataset, seed, full_results[("lstm", dataset.fold_number, seed)]))

    for label_k in config.LABEL_K_SENSITIVITY:
        relabelled = add_labels(feature_daily.drop(columns=["fwd_return", "label"]), clean, label_k)
        folds = make_walk_forward_folds(relabelled["date"])
        datasets, _ = build_all_fold_datasets(relabelled, folds)
        for dataset in datasets:
            for seed in config.ABLATION_SEEDS:
                rows.append(k_row(label_k, dataset, seed, train_one_run("lstm", dataset, seed)))

    table = pd.DataFrame(rows)
    for label_k, group in table.groupby("label_k"):
        log.info("    k = %.1f: test macro-F1 %.3f, Sharpe %.2f, Hold share of labels %.0f%%",
                 label_k, group["macro_f1"].mean(), group["sharpe"].mean(),
                 100 * group["hold_label_share"].mean())
    return table


def k_row(label_k, dataset, seed, result):
    actions = predict_logits(result.model, dataset.x_test, result.feature_indices).argmax(axis=1)
    metrics, _ = evaluate_actions(actions, dataset.y_test, dataset.test_fwd_returns,
                                  "target", config.COST_BPS)
    return {"label_k": label_k, "fold": dataset.fold_number, "test_year": dataset.test_year,
            "seed": seed, "best_val_loss": result.best_val_loss, "macro_f1": metrics["macro_f1"],
            "sharpe": metrics["sharpe"], "total_return": metrics["total_return"],
            "hold_label_share": float(np.mean(dataset.y_test == 1))}
