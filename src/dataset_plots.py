"""
Figures for T5 (dataset assembly and sampling), saved as PNG files.

  F5.1  plot_fold_timeline   : S&P 500 close above, and the train / validation /
                               test blocks of the 4 walk-forward folds below
  F5.2  plot_label_balance   : class shares by year, fixed +-0.5% threshold vs
                               the volatility-scaled threshold we use (D2)
  F5.3  plot_example_windows : two data points as 20 x 9 heatmaps of scaled
                               features: a crash day and a calm day
"""

import logging

import matplotlib
matplotlib.use("Agg")            # draw to files only, never to a screen
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

import config
from src.eda_plots import BLUE, GRID, MUTED, ORANGE, TEXT, save_figure, style_axis
from src.splits import decision_positions

log = logging.getLogger(__name__)

AQUA = "#00b894"                  # third categorical colour after blue and orange
SPLIT_COLOURS = {"train": BLUE, "validation": ORANGE, "test": AQUA}
CLASS_COLOURS = [BLUE, ORANGE, AQUA]   # Sell, Hold, Buy (fixed order)
# Diverging colour map for scaled values: blue (negative), grey (zero), red (positive)
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#efefef", "#ec4647"])


def plot_fold_timeline(feature_daily, clean, folds):
    """F5.1. One row per fold; the white space between blocks is the 7-day gap."""
    dates = pd.to_datetime(feature_daily["date"])
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 2]})

    top.plot(pd.to_datetime(clean["date"]), clean["gspc_close"], color=TEXT, linewidth=1.2)
    top.set_ylabel("S&P 500 close", color=TEXT, fontsize=10)
    top.set_title("Walk-forward folds: expanding training window, one test year each",
                  color=TEXT, fontsize=11, loc="left")
    style_axis(top)

    for row, fold in enumerate(folds):
        y = len(folds) - row            # fold 1 at the top
        blocks = [("train", fold.train_positions),
                  ("validation", fold.val_positions),
                  ("test", fold.test_positions)]
        for split_name, positions in blocks:
            start = dates.iloc[positions[0]]
            end = dates.iloc[positions[-1]]
            bottom.barh(y, end - start, left=start, height=0.6,
                        color=SPLIT_COLOURS[split_name],
                        label=split_name if row == 0 else None)
        bottom.text(dates.iloc[fold.train_positions[0]], y + 0.42,
                    "fold %d: %d / %d / %d points" % (fold.number, len(fold.train_positions),
                                                     len(fold.val_positions),
                                                     len(fold.test_positions)),
                    color=MUTED, fontsize=8)

    bottom.set_yticks([])
    bottom.set_ylim(0.4, len(folds) + 0.9)
    bottom.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    style_axis(bottom)
    bottom.grid(False, axis="y")
    return save_figure(figure, "t5_f1_fold_timeline.png")


def class_shares_by_year(dates, fwd_return, threshold):
    """Share of Sell / Hold / Buy per calendar year for a given threshold."""
    label = np.where(fwd_return > threshold, 2, np.where(fwd_return < -threshold, 0, 1))
    frame = pd.DataFrame({"year": dates.dt.year, "label": label})
    shares = pd.crosstab(frame["year"], frame["label"], normalize="index")
    return shares.reindex(columns=[0, 1, 2], fill_value=0.0)


def plot_label_balance(feature_daily):
    """F5.2. Same open-to-open return, two threshold rules side by side."""
    positions = decision_positions(len(feature_daily))
    table = feature_daily.iloc[positions]
    dates = pd.to_datetime(table["date"]).reset_index(drop=True)
    fwd_return = table["fwd_return"].to_numpy()

    rules = [
        ("Fixed threshold: ±0.5%", np.full(len(table), 0.005)),
        ("Volatility-scaled: ±%.1f × σ (used)" % config.LABEL_K,
         config.LABEL_K * table["sigma"].to_numpy()),
    ]

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for axis, (title, threshold) in zip(axes, rules):
        shares = class_shares_by_year(dates, fwd_return, threshold)
        x = np.arange(len(shares))
        bottom = np.zeros(len(shares))
        for class_index, class_name in enumerate(config.CLASS_NAMES):
            values = shares[class_index].to_numpy()
            axis.bar(x, values, bottom=bottom, width=0.7,
                     color=CLASS_COLOURS[class_index], edgecolor="white", linewidth=2,
                     label=class_name)
            bottom += values
        axis.set_xticks(x)
        axis.set_xticklabels([str(year) for year in shares.index])
        axis.set_title(title, color=TEXT, fontsize=10, loc="left")
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style_axis(axis)
        axis.grid(False, axis="x")
    axes[0].set_ylabel("Share of data points", color=TEXT, fontsize=10)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right",
                   bbox_to_anchor=(1.0, 1.22), ncol=3)
    return save_figure(figure, "t5_f2_label_balance.png")


def plot_example_windows(feature_daily, dataset, example_dates):
    """F5.3. What the model actually sees: scaled, clipped 20 x 9 windows."""
    dates = feature_daily["date"].to_numpy()
    values = feature_daily[config.FEATURE_COLUMNS].to_numpy(dtype="float64")
    scaled = dataset.scaler.transform(values)

    figure, axes = plt.subplots(1, len(example_dates), figsize=(9, 4.2), sharey=True)
    image = None
    for axis, day in zip(axes, example_dates):
        end = int(np.where(dates == day)[0][0])
        window = scaled[end - config.WINDOW_LENGTH + 1:end + 1]
        image = axis.imshow(window, aspect="auto", cmap=DIVERGING,
                            vmin=-config.CLIP_LIMIT, vmax=config.CLIP_LIMIT)
        axis.set_title("Window ending %s" % day, color=TEXT, fontsize=10, loc="left")
        axis.set_xticks(range(len(config.FEATURE_COLUMNS)))
        axis.set_xticklabels(config.FEATURE_COLUMNS, rotation=60, ha="right", fontsize=8,
                             color=MUTED)
        axis.set_yticks([0, config.WINDOW_LENGTH - 1])
        axis.set_yticklabels(["t-%d" % (config.WINDOW_LENGTH - 1), "t"], color=MUTED, fontsize=8)
        for side in ["top", "right", "left", "bottom"]:
            axis.spines[side].set_color(GRID)
    colour_bar = figure.colorbar(image, ax=axes, shrink=0.8)
    colour_bar.set_label("Scaled value (fold %d scaler, clipped at ±%g)"
                         % (dataset.fold_number, config.CLIP_LIMIT), color=TEXT, fontsize=9)
    colour_bar.ax.tick_params(colors=MUTED, labelsize=8)
    return save_figure(figure, "t5_f3_example_windows.png")


def make_dataset_plots(feature_daily, clean, folds, datasets):
    log.info("Saving T5 figures to %s", config.FIGURE_DIR)
    plot_fold_timeline(feature_daily, clean, folds)
    plot_label_balance(feature_daily)
    # Last fold's scaler; one crash day and one calm day.
    plot_example_windows(feature_daily, datasets[-1], ["2020-03-16", "2024-07-03"])
