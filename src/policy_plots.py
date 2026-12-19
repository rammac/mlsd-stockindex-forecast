"""
Figures for T6 (problem formalisation), saved as PNG files.

  F6.1  plot_decision_timeline : what is predicted and when: features known at
                                 the close of day t, fill at the open of t+1,
                                 exit at the open of t+2
  F6.2  plot_utility           : utility of Sell / Hold / Buy against the
                                 forward return in units of sigma; the label is
                                 whichever line is highest
"""

import logging

import matplotlib
matplotlib.use("Agg")            # draw to files only, never to a screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

import config
from src.dataset_plots import CLASS_COLOURS
from src.eda_plots import GRID, MUTED, TEXT, save_figure, style_axis

log = logging.getLogger(__name__)


def plot_decision_timeline():
    """F6.1. A schematic, not data: three market days and the moments that matter."""
    figure, axis = plt.subplots(figsize=(9, 2.6))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 3)
    axis.axis("off")

    # Trading sessions (09:30-16:00) of day t, t+1, t+2 as grey bars
    sessions = [(0.3, 2.6, "day t"), (3.9, 6.2, "day t+1"), (7.5, 9.8, "day t+2")]
    for start, end, name in sessions:
        axis.add_patch(plt.Rectangle((start, 1.2), end - start, 0.5, color=GRID))
        axis.text((start + end) / 2, 1.45, name, ha="center", va="center", color=TEXT, fontsize=9)

    # Information set I_t: everything up to the close of t (and the 16:15 VIX print)
    axis.add_patch(plt.Rectangle((0.3, 1.8), 2.75, 0.25, color=CLASS_COLOURS[0], alpha=0.25))
    axis.text(0.3, 2.2, "information set $I_t$: 20-day window $x_t$, $\\sigma_t$ (VIX prints 16:15)",
              color=TEXT, fontsize=9)

    # (position, label, text alignment): decide and fill are close, so their
    # labels point away from each other
    moments = [(3.05, "decide after the close\n$a_t = \\arg\\max\\ s_t$", "right"),
               (3.9, "fill at\nopen $t{+}1$", "left"),
               (7.5, "exit at\nopen $t{+}2$", "center")]
    for x, text, alignment in moments:
        axis.plot([x, x], [1.1, 1.8], color=TEXT, linewidth=1.2)
        axis.text(x, 0.95, text, ha=alignment, va="top", color=TEXT, fontsize=9)

    arrow = FancyArrowPatch((3.9, 2.55), (7.5, 2.55), arrowstyle="<->", mutation_scale=10,
                            color=CLASS_COLOURS[2], linewidth=1.5)
    axis.add_patch(arrow)
    axis.text(5.7, 2.7, "label return $r_t = \\ln(P^o_{t+2} / P^o_{t+1})$",
              ha="center", color=TEXT, fontsize=9)
    axis.set_title("Decision timing: every input is known before the order is sent",
                   color=TEXT, fontsize=11, loc="left")
    return save_figure(figure, "t6_f1_decision_timeline.png")


def plot_utility():
    """
    F6.2. u(a) = q(a) * r - k * sigma * |q(a)| with q = -1, 0, +1, drawn in
    units of sigma (divide by sigma): u/sigma = q * (r/sigma) - k * |q|.
    """
    k = config.LABEL_K
    z = np.linspace(-2.0, 2.0, 200)               # forward return / sigma
    utilities = {
        "Sell": -z - k,
        "Hold": np.zeros_like(z),
        "Buy": z - k,
    }

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.axvspan(-k, k, color=GRID, alpha=0.8, linewidth=0)
    axis.text(0, 1.55, "Hold zone\n$|r_t| \\leq k\\sigma_t$", ha="center", color=MUTED, fontsize=9)
    for index, (name, values) in enumerate(utilities.items()):
        axis.plot(z, values, color=CLASS_COLOURS[index], linewidth=2)
    # Direct labels at the end where each line is the best action
    axis.text(-1.3, 1.35, "Sell: $-r - k\\sigma$", color=TEXT, fontsize=9)
    axis.text(1.3, 1.35, "Buy: $r - k\\sigma$", color=TEXT, fontsize=9, ha="right")
    axis.text(-1.95, 0.08, "Hold: 0", color=TEXT, fontsize=9)

    for x in (-k, k):
        axis.axvline(x, color=MUTED, linewidth=0.8, linestyle="--")
    axis.set_xlabel("forward return $r_t$ in units of $\\sigma_t$", color=TEXT, fontsize=10)
    axis.set_ylabel("utility / $\\sigma_t$", color=TEXT, fontsize=10)
    axis.set_ylim(-2.5, 2.0)
    axis.set_title("The label is the best action: k = %.1f" % k, color=TEXT, fontsize=11, loc="left")
    style_axis(axis)
    return save_figure(figure, "t6_f2_utility.png")


def make_policy_plots():
    log.info("Saving T6 figures to %s", config.FIGURE_DIR)
    plot_decision_timeline()
    plot_utility()
