"""
What the trained LSTM has learned (T7 Part C, decision D6).

The "representation" is the 128-wide output of the second LSTM on the last
day of the window: the vector the policy head turns into Sell / Hold / Buy.

  pca_2d            : project those vectors onto their two main directions
                      (principal component analysis, via numpy SVD) to see
                      how the model organises days: by risk regime or by
                      future direction?
  probe_r2          : ridge regression from the vector to known quantities
                      (volatility, VIX, 5-day return, the forward return).
                      Fitted on training windows, R-squared measured on the
                      test year. Shows *what* the vector encodes.
  activation_stats  : per layer, the range of values, the share of saturated
                      tanh outputs (|h| > 0.95) and the dead units (never
                      change). These ranges are what int8 quantisation needs
                      for calibration in the inference extension.

Abbreviations: PCA = Principal Component Analysis, SVD = Singular Value
Decomposition, R-squared = share of the target's variance explained.
"""

import logging

import numpy as np
import pandas as pd
import torch

import config

log = logging.getLogger(__name__)

# Quantities the probes try to read back from the hidden state.
PROBE_FEATURES = ["log_vol_20", "log_vix", "ret_5d"]
DEAD_UNIT_VARIANCE = 1e-6        # a unit whose output varies less than this is "dead"


def layer_outputs(model, windows):
    """
    Run the LSTM model layer by layer and keep each layer's output.
    Returns a dict of numpy arrays: every day for the sequence layers,
    the last day for the dense layer.
    """
    x = torch.from_numpy(windows)
    with torch.no_grad():
        projected = torch.relu(model.input_layer(x))
        first, _ = model.lstm_1(projected)
        second, _ = model.lstm_2(first)
        dense = torch.relu(model.dense(second[:, -1]))
    return {"input projection (ReLU)": projected.numpy(),
            "LSTM 1 output (tanh)": first.numpy(),
            "LSTM 2 output (tanh)": second.numpy(),
            "dense 128 (ReLU)": dense.numpy()}


def last_hidden_states(model, windows):
    """The vector the head sees, one row per window, float64."""
    with torch.no_grad():
        return model.last_hidden(torch.from_numpy(windows)).numpy().astype("float64")


def pca_2d(states):
    """
    Coordinates on the first two principal components and the share of
    variance each explains. Centred on the mean of these states.
    """
    centred = states - states.mean(axis=0)
    _, singular_values, directions = np.linalg.svd(centred, full_matrices=False)
    coordinates = centred @ directions[:2].T
    shares = singular_values ** 2 / np.sum(singular_values ** 2)
    return coordinates, shares[:2]


def ridge_fit(states, target, penalty):
    """Ridge regression with an intercept: weights = (X'X + penalty*I)^-1 X'y on centred data."""
    mean_x, mean_y = states.mean(axis=0), target.mean()
    centred = states - mean_x
    gram = centred.T @ centred + penalty * np.eye(states.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (target - mean_y))
    return weights, mean_x, mean_y


def probe_r2(train_states, train_target, test_states, test_target, penalty=config.RIDGE_PENALTY):
    """Fit on training windows, R-squared on test windows (can be negative if useless)."""
    weights, mean_x, mean_y = ridge_fit(train_states, train_target, penalty)
    predicted = (test_states - mean_x) @ weights + mean_y
    residual = np.sum((test_target - predicted) ** 2)
    total = np.sum((test_target - test_target.mean()) ** 2)
    return float(1.0 - residual / total)


def activation_stats(outputs):
    """One row per layer: value range, saturation and dead units."""
    rows = []
    for layer, values in outputs.items():
        flat = values.reshape(-1, values.shape[-1])          # (samples x days, units)
        is_tanh = "tanh" in layer
        rows.append({
            "layer": layer,
            "min": float(flat.min()), "max": float(flat.max()),
            "abs_p99_9": float(np.percentile(np.abs(flat), 99.9)),
            "saturated_share": float(np.mean(np.abs(flat) > config.SATURATION_LEVEL)) if is_tanh else np.nan,
            "dead_units": int(np.sum(flat.var(axis=0) < DEAD_UNIT_VARIANCE)),
            "units": flat.shape[1],
        })
    return rows


def run_representation(results, fold_datasets, seeds):
    """
    Probes and activation statistics for every fold and seed of the LSTM,
    plus the 2-D projection of the last fold, seed 0, for the figure.
    Returns (stats table, probe table, projection frame).
    """
    stat_rows, probe_rows = [], []
    for dataset in fold_datasets:
        for seed in seeds:
            model = results[("lstm", dataset.fold_number, seed)].model
            train_states = last_hidden_states(model, dataset.x_train)
            test_states = last_hidden_states(model, dataset.x_test)

            targets = {name: (dataset.x_train[:, -1, config.FEATURE_COLUMNS.index(name)],
                              dataset.x_test[:, -1, config.FEATURE_COLUMNS.index(name)])
                       for name in PROBE_FEATURES}
            targets["forward return (future)"] = (dataset.train_fwd_returns, dataset.test_fwd_returns)
            for name, (train_target, test_target) in targets.items():
                probe_rows.append({"fold": dataset.fold_number, "seed": seed, "target": name,
                                   "test_r2": probe_r2(train_states, train_target.astype("float64"),
                                                       test_states, test_target.astype("float64"))})

            for row in activation_stats(layer_outputs(model, dataset.x_test)):
                row.update({"fold": dataset.fold_number, "seed": seed})
                stat_rows.append(row)

    probes = pd.DataFrame(probe_rows)
    for name, group in probes.groupby("target", sort=False):
        log.info("    probe %-24s test R-squared %.2f (sd %.2f)", name, group["test_r2"].mean(),
                 group["test_r2"].std())
    return pd.DataFrame(stat_rows), probes, projection_for_figure(results, fold_datasets[-1], seeds[0])


def projection_for_figure(results, dataset, seed):
    """
    2-D PCA of the last fold's test states, with the VIX regime of each day.
    Regime edges are the terciles (thirds) of log VIX on that fold's training
    windows, so the test year is not used to define them.
    """
    model = results[("lstm", dataset.fold_number, seed)].model
    coordinates, shares = pca_2d(last_hidden_states(model, dataset.x_test))
    vix_column = config.FEATURE_COLUMNS.index("log_vix")
    edges = np.percentile(dataset.x_train[:, -1, vix_column], [100 / 3, 200 / 3])
    regime = np.digitize(dataset.x_test[:, -1, vix_column], edges)     # 0 low, 1 mid, 2 high
    return pd.DataFrame({"pc1": coordinates[:, 0], "pc2": coordinates[:, 1],
                         "label": dataset.y_test, "vix_regime": regime,
                         "share_pc1": shares[0], "share_pc2": shares[1],
                         "fold": dataset.fold_number, "test_year": dataset.test_year})
