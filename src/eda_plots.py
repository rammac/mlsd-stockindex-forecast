"""
Exploration plots for T4, saved as PNG files (no window is opened).

  F1  plot_price_vix_outliers    : S&P 500 close and VIX in two stacked
                                   panels, with the outlier days marked
  F2  plot_gspc_vs_spy           : ^GSPC vs SPY daily returns, to show the
                                   two sources agree
  F3  plot_missing_and_staleness : NULLs per series (raw vs aligned) and the
                                   age of the carried 10Y yield
"""

import logging
import os

import matplotlib
matplotlib.use("Agg")            # draw to files only, never to a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def style_axis(axis):
    """Light grid, no top/right frame, muted tick labels."""
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=9)


def save_figure(figure, file_name):
    os.makedirs(config.FIGURE_DIR, exist_ok=True)
    path = os.path.join(config.FIGURE_DIR, file_name)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    log.info("  saved %s", path)
    return path


def outlier_dates(issues):
    return sorted({issue.date for issue in issues
                   if issue.check_name == "V10_return_outliers"})


def plot_price_vix_outliers(aligned, issues):
    """F1. Two panels sharing the date axis (not one chart with two y-axes)."""
    dates = pd.to_datetime(aligned["date"])
    flagged = pd.to_datetime(pd.Series(outlier_dates(issues)))
    is_flagged = dates.isin(flagged)

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 2]})

    top.plot(dates, aligned["gspc_close"], color=BLUE, linewidth=1.5,
             label="S&P 500 close")
    top.scatter(dates[is_flagged], aligned.loc[is_flagged, "gspc_close"],
                s=30, color=ORANGE, edgecolor="white", linewidth=1, zorder=3,
                label="robust z > %g (kept)" % config.OUTLIER_ROBUST_Z)
    top.set_ylabel("Index points", color=TEXT, fontsize=10)
    top.set_title("S&P 500 and VIX, 2020-2025, with extreme-return days marked",
                  color=TEXT, fontsize=11, loc="left")
    top.legend(frameon=False, fontsize=9, loc="upper left")
    style_axis(top)

    bottom.plot(dates, aligned["vix_close"], color=BLUE, linewidth=1.5)
    bottom.scatter(dates[is_flagged], aligned.loc[is_flagged, "vix_close"],
                   s=30, color=ORANGE, edgecolor="white", linewidth=1, zorder=3)
    bottom.set_ylabel("VIX", color=TEXT, fontsize=10)
    style_axis(bottom)

    figure.tight_layout()
    return save_figure(figure, "t4_f1_price_vix_outliers.png")


def plot_gspc_vs_spy(aligned):
    """F2. Each dot is one day; dots on the diagonal mean both sources agree."""
    gspc = np.log(aligned["gspc_close"].astype("float64")).diff() * 100
    spy = np.log(aligned["spy_adjclose"].astype("float64")).diff() * 100
    gap = (gspc - spy).abs()

    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    limit = float(np.nanmax(np.abs(np.concatenate([gspc.values, spy.values])))) * 1.05
    axis.plot([-limit, limit], [-limit, limit], color=MUTED, linewidth=1,
              linestyle="--", label="y = x")
    axis.scatter(gspc, spy, s=10, color=BLUE, alpha=0.6, edgecolor="none",
                 label="trading day")

    largest = gap.nlargest(3).index
    for index in largest:
        axis.annotate(aligned.loc[index, "date"], (gspc[index], spy[index]),
                      xytext=(6, -10), textcoords="offset points",
                      fontsize=8, color=TEXT)

    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_xlabel("^GSPC daily log-return (%)", color=TEXT, fontsize=10)
    axis.set_ylabel("SPY daily log-return (%)", color=TEXT, fontsize=10)
    axis.set_title("Cross-source check: correlation %.4f" % gspc.corr(spy),
                   color=TEXT, fontsize=11, loc="left")
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    style_axis(axis)
    figure.tight_layout()
    return save_figure(figure, "t4_f2_gspc_vs_spy.png")


def plot_missing_and_staleness(raw, aligned):
    """F3. Left: NULLs before and after alignment. Right: age of the 10Y value."""
    raw_nulls = raw[raw["value"].isna()].groupby("series_id").size()
    columns = {"GSPC": "gspc_close", "SPY": "spy_adjclose",
               "VIX": "vix_close", "DGS10": "dgs10_yield"}
    series_names = list(columns.keys())
    raw_counts = [int(raw_nulls.get(name, 0)) for name in series_names]
    aligned_counts = [int(aligned[columns[name]].isna().sum()) for name in series_names]

    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))

    positions = np.arange(len(series_names))
    width = 0.38
    left.bar(positions - width / 2 - 0.01, raw_counts, width, color=BLUE,
             label="raw (as sent by source)")
    left.bar(positions + width / 2 + 0.01, aligned_counts, width, color=ORANGE,
             label="aligned to trading days")
    for position, count in zip(positions, raw_counts):
        left.annotate(str(count), (position - width / 2, count), ha="center",
                      va="bottom", fontsize=8, color=TEXT,
                      xytext=(0, 2), textcoords="offset points")
    for position, count in zip(positions, aligned_counts):
        left.annotate(str(count), (position + width / 2, count), ha="center",
                      va="bottom", fontsize=8, color=TEXT,
                      xytext=(0, 2), textcoords="offset points")
    left.set_xticks(positions)
    left.set_xticklabels(series_names)
    left.set_ylabel("Missing values", color=TEXT, fontsize=10)
    left.set_title("Missing values", color=TEXT, fontsize=11, loc="left")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    style_axis(left)

    ages = aligned["dgs10_yield_age_days"].dropna().astype(int)
    counts = ages.value_counts().sort_index()
    right.bar(counts.index, counts.values, width=0.6, color=BLUE)
    for age, count in counts.items():
        right.annotate(str(count), (age, count), ha="center", va="bottom",
                       fontsize=8, color=TEXT, xytext=(0, 2), textcoords="offset points")
    right.set_ylim(0, counts.max() * 1.12)
    right.set_xticks(range(1, config.MAX_STALE_DAYS + 1))
    right.set_xlabel("Age of 10Y value used (calendar days)", color=TEXT, fontsize=10)
    right.set_ylabel("Trading days", color=TEXT, fontsize=10)
    right.set_title("10Y yield staleness (cap %d days)" % config.MAX_STALE_DAYS,
                    color=TEXT, fontsize=11, loc="left")
    style_axis(right)

    figure.tight_layout()
    return save_figure(figure, "t4_f3_missing_staleness.png")


def make_all_plots(raw, aligned, issues):
    log.info("Saving T4 figures to %s", config.FIGURE_DIR)
    plot_price_vix_outliers(aligned, issues)
    plot_gspc_vs_spy(aligned)
    plot_missing_and_staleness(raw, aligned)
