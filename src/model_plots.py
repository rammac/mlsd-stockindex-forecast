"""
Figures for T8 (training and evaluation) and T7 Parts B and C, saved as PNG.

  F8.1  plot_training_curves   : class-weighted training and validation loss
                                 per fold for the LSTM, every seed, early-stop
                                 epoch marked, ln 3 reference line
  F8.2  plot_test_results      : macro-F1 and Sharpe by test year for the three
                                 models and the main baselines
  F8.3  plot_equity_curves     : growth of 1 unit in each test year, LSTM seeds
                                 against buy-and-hold (appendix)
  F8.4  plot_confusion         : pooled confusion matrix of the LSTM (appendix)
  F7.4  plot_feature_impact    : grouped permutation importance (and the
                                 ablation result when --ablation has been run),
                                 plus time-block occlusion
  F7.5  plot_representation    : 2-D PCA of the LSTM's last hidden state,
                                 coloured by VIX regime and by true label
  F8.5  plot_inference         : latency per decision (Python from this run,
                                 C++ from committed extension results) and the
                                 cache sweep (only once C++ results exist)
"""

import logging
import math

import matplotlib
matplotlib.use("Agg")            # draw to files only, never to a screen
import matplotlib.pyplot as plt
import numpy as np

import config
from src.dataset_plots import AQUA, CLASS_COLOURS
from src.eda_plots import BLUE, GRID, MUTED, ORANGE, TEXT, save_figure, style_axis
from src.metrics import confusion_matrix

log = logging.getLogger(__name__)

LIGHT_GREY = "#b3b3b3"
POLICY_COLOURS = {"lstm": BLUE, "transformer": ORANGE, "logistic": AQUA,
                  "buy_and_hold": TEXT, "momentum": MUTED, "random": LIGHT_GREY}
POLICY_LABELS = {"lstm": "LSTM (main)", "transformer": "transformer (ablation)",
                 "logistic": "logistic regression", "buy_and_hold": "buy-and-hold",
                 "momentum": "momentum", "random": "random"}


def plot_training_curves(curves, runs):
    """F8.1. Thin lines = seeds; solid = validation, dashed = training (with dropout)."""
    lstm_curves = curves[curves["model"] == "lstm"]
    lstm_runs = runs[runs["model"] == "lstm"]
    folds = sorted(lstm_curves["fold"].unique())
    figure, axes = plt.subplots(1, len(folds), figsize=(12, 3.2), sharey=True)
    for axis, fold in zip(axes, folds):
        for seed in sorted(lstm_curves["seed"].unique()):
            rows = lstm_curves[(lstm_curves["fold"] == fold) & (lstm_curves["seed"] == seed)]
            axis.plot(rows["epoch"], rows["train_loss"], color=MUTED, linewidth=0.8,
                      linestyle="--", alpha=0.7)
            axis.plot(rows["epoch"], rows["val_loss"], color=BLUE, linewidth=1.2, alpha=0.8)
            run = lstm_runs[(lstm_runs["fold"] == fold) & (lstm_runs["seed"] == seed)].iloc[0]
            axis.scatter([run["best_epoch"]], [run["best_val_loss"]], color=ORANGE, s=18, zorder=3)
        axis.axhline(math.log(3), color=TEXT, linewidth=0.8, linestyle=":")
        test_year = config.TEST_YEARS[fold - 1]
        axis.set_title("fold %d (test %d)" % (fold, test_year), color=TEXT, fontsize=9, loc="left")
        axis.set_xlabel("epoch", color=TEXT, fontsize=9)
        style_axis(axis)
    axes[0].set_ylabel("class-weighted cross-entropy", color=TEXT, fontsize=9)
    axes[0].plot([], [], color=BLUE, label="validation")
    axes[0].plot([], [], color=MUTED, linestyle="--", label="training (dropout on)")
    axes[0].scatter([], [], color=ORANGE, s=18, label="kept epoch (early stop)")
    axes[0].plot([], [], color=TEXT, linestyle=":", label="ln 3 = equal odds")
    axes[0].legend(frameon=False, fontsize=7, labelcolor=MUTED, loc="lower left")
    figure.suptitle("LSTM training curves, 5 seeds per fold", x=0.01, ha="left",
                    color=TEXT, fontsize=10)
    return save_figure(figure, "t8_f1_training_curves.png")


def plot_test_results(model_by_year, baseline_by_year):
    """F8.2. Bars = mean over seeds; error bars = seed standard deviation."""
    names = config.MODEL_NAMES + ["buy_and_hold", "momentum", "random"]
    def headline(table):
        return table[(table["cost_bps"] == config.COST_BPS) & (table["position_rule"] == "target")]
    models = headline(model_by_year)
    baselines = headline(baseline_by_year)

    figure, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    width = 0.8 / len(names)
    years = config.TEST_YEARS
    for axis, metric, title in [(axes[0], "macro_f1", "test macro-F1 (random floor about 0.33)"),
                                (axes[1], "sharpe", "Sharpe ratio after %g bp costs" % config.COST_BPS)]:
        for i, name in enumerate(names):
            source = models if name in config.MODEL_NAMES else baselines
            rows = source[source["policy"] == name].set_index("test_year").loc[years]
            errors = rows[metric + "_sd"] if metric + "_sd" in rows else None
            axis.bar(np.arange(len(years)) + (i - len(names) / 2 + 0.5) * width, rows[metric],
                     width=width, color=POLICY_COLOURS[name], yerr=errors,
                     error_kw={"elinewidth": 0.8, "ecolor": TEXT}, label=POLICY_LABELS[name])
        axis.set_xticks(np.arange(len(years)))
        axis.set_xticklabels([str(y) for y in years], color=MUTED, fontsize=9)
        axis.axhline(0, color=TEXT, linewidth=0.6)
        axis.set_title(title, color=TEXT, fontsize=10, loc="left")
        style_axis(axis)
        axis.grid(False, axis="x")
    axes[0].set_ylim(0.2, None)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=8, labelcolor=MUTED,
                  ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, -0.06))
    return save_figure(figure, "t8_f2_test_results.png")


def plot_equity_curves(daily_returns, fold_datasets):
    """F8.3. Each test year starts at 1 and starts flat (T6 D3)."""
    figure, axes = plt.subplots(1, len(fold_datasets), figsize=(12, 3), sharey=True)
    start = 0
    for axis, dataset in zip(axes, fold_datasets):
        days = len(dataset.y_test)
        stop = start + days
        market = daily_returns[("buy_and_hold", "target", config.COST_BPS, 0)][start:stop]
        axis.plot(np.cumprod(1 + market), color=TEXT, linewidth=1.4, label="buy-and-hold")
        for seed in config.SEEDS:
            mine = daily_returns[("lstm", "target", config.COST_BPS, seed)][start:stop]
            axis.plot(np.cumprod(1 + mine), color=BLUE, linewidth=0.9, alpha=0.6,
                      label="LSTM seeds" if seed == config.SEEDS[0] else None)
        axis.set_title(str(dataset.test_year), color=TEXT, fontsize=9, loc="left")
        axis.set_xlabel("test day", color=TEXT, fontsize=9)
        style_axis(axis)
        start = stop
    axes[0].set_ylabel("growth of 1 (target rule)", color=TEXT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=MUTED)
    return save_figure(figure, "t8_f3_equity_curves.png")


def plot_confusion(predictions):
    """F8.4. Rows = true class, shares of each row; all LSTM seeds and test years pooled."""
    lstm = predictions[predictions["model"] == "lstm"]
    matrix = confusion_matrix(lstm["label"].to_numpy(), lstm["action"].to_numpy()).astype("float64")
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(4.2, 3.6))
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axis.text(j, i, "%.0f%%" % (100 * shares[i, j]), ha="center", va="center",
                      color="white" if shares[i, j] > 0.5 else TEXT, fontsize=9)
    axis.set_xticks(range(3))
    axis.set_yticks(range(3))
    axis.set_xticklabels(config.CLASS_NAMES, color=MUTED, fontsize=9)
    axis.set_yticklabels(config.CLASS_NAMES, color=MUTED, fontsize=9)
    axis.set_xlabel("predicted", color=TEXT, fontsize=9)
    axis.set_ylabel("true", color=TEXT, fontsize=9)
    axis.set_title("LSTM, all test years and seeds", color=TEXT, fontsize=10, loc="left")
    return save_figure(figure, "t8_f4_confusion.png")


def plot_feature_impact(importance, ablation=None):
    """
    F7.4. Left: grouped permutation importance on validation windows, mean and
    95% interval over the 20 (fold, seed) runs; ablation result next to it if
    available. Right: occlusion of blocks of the window.
    """
    validation = importance[importance["split"] == "validation"]
    groups = validation[validation["kind"] == "group"]
    blocks = validation[validation["kind"] == "time block"]

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4),
                                         gridspec_kw={"width_ratios": [3, 2]})
    names = list(config.FEATURE_GROUPS)
    positions = np.arange(len(names))
    means, halves = interval(groups, names)
    height = 0.38 if ablation is not None else 0.6
    left.barh(positions + (height / 2 if ablation is not None else 0), means, xerr=halves,
              height=height, color=BLUE, error_kw={"elinewidth": 0.8, "ecolor": TEXT},
              label="permutation (trained model)")
    if ablation is not None:
        ablation_means = [ablation[ablation["group"] == n]["val_loss_change"].mean() for n in names]
        left.barh(positions - height / 2, ablation_means, height=height, color=ORANGE,
                  label="ablation (retrained without it)")
    left.axvline(0, color=TEXT, linewidth=0.6)
    left.set_yticks(positions)
    left.set_yticklabels(names, color=MUTED, fontsize=8)
    left.set_xlabel("increase in validation loss (higher = more important)", color=TEXT, fontsize=9)
    left.set_title("Feature groups (LSTM, 4 folds x 5 seeds, 95% interval)",
                   color=TEXT, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=7, labelcolor=MUTED, loc="lower right")
    style_axis(left)

    block_names = list(config.OCCLUSION_BLOCKS)
    means, halves = interval(blocks, block_names)
    right.bar(np.arange(len(block_names)), means, yerr=halves, color=BLUE, width=0.6,
              error_kw={"elinewidth": 0.8, "ecolor": TEXT})
    right.axhline(0, color=TEXT, linewidth=0.6)
    right.set_xticks(np.arange(len(block_names)))
    right.set_xticklabels(block_names, color=MUTED, fontsize=8)
    right.set_ylabel("increase in validation loss", color=TEXT, fontsize=9)
    right.set_title("Which days of the window matter (occlusion)", color=TEXT, fontsize=10, loc="left")
    style_axis(right)
    return save_figure(figure, "t7_f4_feature_impact.png")


def interval(rows, names):
    """Mean and half-width of a normal 95% interval of the mean, per unit."""
    means, halves = [], []
    for name in names:
        values = rows[rows["unit"] == name]["loss_increase"].to_numpy()
        means.append(values.mean())
        halves.append(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return means, halves


def plot_representation(projection):
    """F7.5. Same points twice: coloured by VIX regime, then by the true label."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    regime_colours = [AQUA, ORANGE, "#ec4647"]
    regime_names = ["low VIX", "mid VIX", "high VIX"]
    for regime in range(3):
        rows = projection[projection["vix_regime"] == regime]
        axes[0].scatter(rows["pc1"], rows["pc2"], s=10, color=regime_colours[regime], alpha=0.8,
                        label=regime_names[regime])
    for label in range(3):
        rows = projection[projection["label"] == label]
        axes[1].scatter(rows["pc1"], rows["pc2"], s=10, color=CLASS_COLOURS[label], alpha=0.7,
                        label="true " + config.CLASS_NAMES[label])
    first = projection.iloc[0]
    for axis, title in [(axes[0], "coloured by VIX regime (thirds of training VIX)"),
                        (axes[1], "coloured by the true label")]:
        axis.set_title(title, color=TEXT, fontsize=10, loc="left")
        axis.set_xlabel("PC 1 (%.0f%% of variance)" % (100 * first["share_pc1"]), color=TEXT, fontsize=9)
        axis.legend(frameon=False, fontsize=7, labelcolor=MUTED)
        style_axis(axis)
    axes[0].set_ylabel("PC 2 (%.0f%% of variance)" % (100 * first["share_pc2"]), color=TEXT, fontsize=9)
    figure.suptitle("LSTM last hidden state, test year %d (fold %d, seed 0)"
                    % (first["test_year"], first["fold"]), x=0.01, ha="left", color=TEXT, fontsize=10)
    return save_figure(figure, "t7_f5_representation_pca.png")


def make_model_plots(curves, runs, model_by_year, baseline_by_year, daily_returns,
                     fold_datasets, predictions, importance, projection, ablation=None):
    log.info("Saving T8 and T7 (Parts B, C) figures to %s", config.FIGURE_DIR)
    plot_training_curves(curves, runs)
    plot_test_results(model_by_year, baseline_by_year)
    plot_equity_curves(daily_returns, fold_datasets)
    plot_confusion(predictions)
    plot_feature_impact(importance, ablation)
    plot_representation(projection)


def short_machine_name(machine, machines):
    """'Darwin arm64' style label from the machine details, or the raw name."""
    info = (machines or {}).get(machine)
    if not info:
        return machine
    system = {"Darwin": "macOS"}.get(info["system"], info["system"])
    return "%s %s" % (system, info["architecture"])


def plot_inference(python_latency, cpp_latency=None, sweep=None, machines=None):
    """
    F8.5. Left: median latency per decision, log scale, streaming vs windowed.
    Right (when C++ results exist): time per multiply-add against weight size,
    with each machine's L2 cache size marked. Where a line turns upward, the
    weights no longer fit in cache and memory traffic sets the speed.
    Note: the gap between fp32 and int8 *before* that point is not a cache
    effect. On the M1 Pro int8 is already 1.7x faster at hidden 128, where
    the fp32 weights (1.1 MB) fit easily in the 12 MB L2; on the x86 test
    machine the two were equal there. Cache fit only explains the extra gain
    once fp32 leaves L2.
    """
    rows = [("%s fp32" % r["implementation"], r["mode"], r["p50_us"], "this run")
            for _, r in python_latency.iterrows()]
    if cpp_latency is not None:
        last_fold = cpp_latency[cpp_latency["fold"] == cpp_latency["fold"].max()]
        for _, r in last_fold.iterrows():
            rows.append(("C++ %s" % r["precision"], r["mode"], float(r["p50_us"]),
                         short_machine_name(r["machine"], machines)))

    has_sweep = sweep is not None and len(sweep) > 0
    figure, axes = plt.subplots(1, 2 if has_sweep else 1, figsize=(12 if has_sweep else 7, 3.8))
    left = axes[0] if has_sweep else axes
    streaming_rows = [row for row in rows if "streaming" in row[1]]
    labels = ["%s\n%s" % (name, machine) for name, mode, value, machine in streaming_rows]
    streaming = [value for name, mode, value, machine in streaming_rows]
    windowed = [value for name, mode, value, machine in rows if "windowed" in mode]
    positions = np.arange(len(streaming))
    left.bar(positions - 0.2, streaming, width=0.4, color=BLUE, label="streaming (1 new day)")
    left.bar(positions + 0.2, windowed, width=0.4, color=LIGHT_GREY, label="windowed (re-read 20 days)")
    left.set_yscale("log")
    left.set_xticks(positions)
    left.set_xticklabels(labels, fontsize=7, color=MUTED)
    left.set_ylabel("median latency per decision (microseconds)", color=TEXT, fontsize=9)
    left.set_title("Latency per decision, LSTM fold 4", color=TEXT, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=7, labelcolor=MUTED)
    style_axis(left)

    if has_sweep:
        right = axes[1]
        shades = [BLUE, ORANGE, AQUA, MUTED]
        for colour, (machine, rows_of_machine) in zip(shades, sweep.groupby("machine")):
            rows_of_machine = rows_of_machine.sort_values("hidden")
            macs = rows_of_machine["macs_per_step"].astype(float)
            for precision, style in [("fp32", "-"), ("int8", "--")]:
                right.plot(rows_of_machine[precision + "_bytes"].astype(float) / 1024,
                           1000 * rows_of_machine[precision + "_p50_us"].astype(float) / macs,
                           color=colour, linestyle=style, marker="o", markersize=4,
                           label="%s, %s" % (precision, short_machine_name(machine, machines)))
            info = (machines or {}).get(machine, {})
            if info.get("l2_bytes"):
                right.axvline(info["l2_bytes"] / 1024, color=colour, linestyle=":", linewidth=1)
                right.text(info["l2_bytes"] / 1024, 0.97, " L2", transform=right.get_xaxis_transform(),
                           color=colour, fontsize=7, va="top")
        right.set_xscale("log")
        right.set_xlabel("weight memory (KB, log scale); dotted line = L2 cache", color=TEXT, fontsize=9)
        right.set_ylabel("nanoseconds per multiply-add", color=TEXT, fontsize=9)
        right.set_title("Cache sweep: hidden size 32 to 1024 (128 = our model)",
                        color=TEXT, fontsize=10, loc="left")
        right.legend(frameon=False, fontsize=7, labelcolor=MUTED)
        style_axis(right)
    return save_figure(figure, "t8_f5_inference.png")
