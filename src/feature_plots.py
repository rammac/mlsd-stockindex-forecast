"""
Figures for T7 Part A (feature analysis), saved as PNG files.

  F7.1  plot_correlation_heatmap : Spearman rank correlation of the 9 features
                                   on the last fold's training rows, ordered
                                   and outlined by feature group
  F7.2  plot_eigen_spectrum      : eigenvalues of that matrix for every fold,
                                   against the "all features unrelated" line
  F7.3  plot_label_relevance     : mutual information of each feature with the
                                   label, with its permutation p-value

All three use training rows only (see src/feature_analysis.py).
"""

import logging

import matplotlib
matplotlib.use("Agg")            # draw to files only, never to a screen
import matplotlib.pyplot as plt
import numpy as np

import config
from src.dataset_plots import DIVERGING
from src.eda_plots import BLUE, GRID, MUTED, TEXT, save_figure, style_axis

log = logging.getLogger(__name__)

SIGNIFICANCE_LEVEL = 0.05        # p-value below which a bar is drawn in full colour


def features_in_group_order():
    """The 9 features re-ordered so each group sits together in the heatmap."""
    ordered = []
    for members in config.FEATURE_GROUPS.values():
        ordered += members
    return ordered


def plot_correlation_heatmap(correlation_table, fold_number):
    """F7.1. Blue = anticorrelated, grey = unrelated, red = correlated."""
    order = features_in_group_order()
    rows = correlation_table[correlation_table["fold"] == fold_number]
    matrix = rows.pivot(index="feature_a", columns="feature_b", values="spearman")
    matrix = matrix.loc[order, order].to_numpy()

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j:
                axis.text(j, i, "%.2f" % matrix[i, j], ha="center", va="center",
                          color=TEXT, fontsize=7)

    # Outline each group with a thin box
    start = 0
    for members in config.FEATURE_GROUPS.values():
        size = len(members)
        axis.add_patch(plt.Rectangle((start - 0.5, start - 0.5), size, size,
                                     fill=False, edgecolor=TEXT, linewidth=1.2))
        start += size

    axis.set_xticks(range(len(order)))
    axis.set_yticks(range(len(order)))
    axis.set_xticklabels(order, rotation=45, ha="right", fontsize=8, color=MUTED)
    axis.set_yticklabels(order, fontsize=8, color=MUTED)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("Spearman rank correlation, fold %d training rows (boxes = feature groups)"
                   % fold_number, color=TEXT, fontsize=10, loc="left")
    colour_bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colour_bar.ax.tick_params(labelsize=8, colors=MUTED)
    colour_bar.outline.set_visible(False)
    return save_figure(figure, "t7_f1_feature_correlation.png")


def plot_eigen_spectrum(eigen_table):
    """F7.2. One line per fold; the dashed line at 1 is what unrelated features give."""
    figure, axis = plt.subplots(figsize=(7, 3.6))
    fold_numbers = sorted(eigen_table["fold"].unique())
    # Grey shades from light (fold 1) to dark (last fold): the folds are ordered
    # in time, so a light-to-dark ramp of one hue fits better than 4 colours.
    shades = np.linspace(0.35, 1.0, len(fold_numbers))
    for shade, fold_number in zip(shades, fold_numbers):
        rows = eigen_table[eigen_table["fold"] == fold_number]
        eigenvalues = rows["eigenvalue"].to_numpy()
        participation = eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()
        axis.plot(rows["component"], eigenvalues, color=BLUE, alpha=shade, linewidth=2,
                  marker="o", markersize=5,
                  label="fold %d: effective dimension %.1f" % (fold_number, participation))

    axis.axhline(1.0, color=MUTED, linestyle="--", linewidth=1)
    axis.text(len(config.FEATURE_COLUMNS), 1.06, "if all 9 features were unrelated",
              color=MUTED, fontsize=8, ha="right")
    axis.legend(frameon=False, fontsize=8, labelcolor=MUTED, loc="upper right")
    axis.set_xlabel("principal component", color=TEXT, fontsize=9)
    axis.set_ylabel("eigenvalue", color=TEXT, fontsize=9)
    axis.set_xticks(range(1, len(config.FEATURE_COLUMNS) + 1))
    axis.set_title("Eigenvalues of the feature correlation matrix (training rows of each fold)",
                   color=TEXT, fontsize=10, loc="left")
    style_axis(axis)
    return save_figure(figure, "t7_f2_eigen_spectrum.png")


def plot_label_relevance(relevance_table, fold_number):
    """F7.3. Full-colour bar = permutation p-value below 0.05."""
    rows = relevance_table[relevance_table["fold"] == fold_number]
    rows = rows.sort_values("mutual_info")

    figure, axis = plt.subplots(figsize=(7, 3.8))
    positions = np.arange(len(rows))
    colours = [BLUE if p < SIGNIFICANCE_LEVEL else GRID for p in rows["mutual_info_p"]]
    axis.barh(positions, rows["mutual_info"], color=colours, height=0.6)
    for position, (value, p_value) in enumerate(zip(rows["mutual_info"], rows["mutual_info_p"])):
        axis.text(value, position, "  p = %.3f" % p_value, va="center", color=MUTED, fontsize=8)

    axis.set_yticks(positions)
    axis.set_yticklabels(rows["feature"], fontsize=8, color=MUTED)
    axis.set_xlabel("mutual information with the Buy/Hold/Sell label (nats); "
                    "label entropy is about 1.09", color=TEXT, fontsize=9)
    axis.set_xlim(0, rows["mutual_info"].max() * 1.35)
    axis.set_title("Each feature on its own, fold %d training rows (blue: p < %.2f vs label shuffles)"
                   % (fold_number, SIGNIFICANCE_LEVEL), color=TEXT, fontsize=10, loc="left")
    style_axis(axis)
    axis.grid(False, axis="y")
    return save_figure(figure, "t7_f3_label_relevance.png")


def make_feature_plots(correlation_table, eigen_table, relevance_table):
    """Draw all Part A figures. The heatmap and relevance use the last fold
    (the most training rows); the spectrum shows every fold."""
    log.info("T7 feature analysis plots")
    last_fold = int(correlation_table["fold"].max())
    plot_correlation_heatmap(correlation_table, last_fold)
    plot_eigen_spectrum(eigen_table)
    plot_label_relevance(relevance_table, last_fold)
