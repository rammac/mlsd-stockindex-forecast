"""
Inference-aware checks on the trained LSTM (T8, decision D9), Python side.
Runs in the default `python main.py`; needs no compiler.

What happens after training:

  1. export_lstm          write each fold's seed-0 LSTM to a flat binary file
                          (outputs/inference/), plus the test year as one
                          input stream and the expected logits. The optional
                          C++ extension (extension/) reads these files.
  2. NumpyStreamingLSTM   the whole network in plain NumPy, one day at a time,
                          carrying the LSTM memory between days. This is the
                          reference the C++ code is checked against.
  3. check_parity         NumPy streaming == PyTorch streaming on every test
                          day: same action, logits within 1e-4. Stops the run
                          if not (a wrong export would make every later number
                          meaningless).
  4. int8 check           the same NumPy code with int8 weights and int8
                          activations (one scale per weight row, one per input
                          vector, int32-style sums): how often does it make
                          the same decision as fp32, and do macro-F1 and Sharpe
                          move?
  5. time_calls           latency per decision for PyTorch and NumPy, windowed
                          (re-read 20 days) and streaming (1 new day). Timings
                          depend on the machine, so they are reported, never
                          checked.
  6. read_extension_results  if C++ results were committed under
                          extension/results/, collect them into one table and
                          figure for the report. main.py never compiles.

Abbreviations: fp32 = 32-bit floating point, int8 = 8-bit integer,
MAC = multiply-accumulate, p50 / p99 = median / 99th percentile.
"""

import glob
import json
import logging
import os
import platform
import struct
import time

import numpy as np
import pandas as pd
import torch

import config
from src.evaluation import evaluate_actions
from src.metrics import macro_f1

log = logging.getLogger(__name__)

INFERENCE_DIR = os.path.join(config.OUTPUT_DIR, "inference")
EXTENSION_RESULTS_DIR = os.path.join(config.ROOT_DIR, "extension", "results")
FILE_MAGIC = b"DAPSLSTM"          # first 8 bytes of every exported model file
FILE_VERSION = 1
PARITY_TOLERANCE = 1e-4           # largest allowed logit difference, NumPy vs PyTorch
TIMING_CALLS = 2000               # calls per latency measurement
INT8_LEVELS = 127                 # symmetric int8 range used: -127 .. +127


# ---------------------------------------------------------------------------
# 1. Export
# ---------------------------------------------------------------------------

def lstm_arrays(model):
    """
    The LSTM's weights as float32 NumPy arrays, in the order of the exported
    file. Each LSTM keeps one weight matrix for its input and one for its
    memory; PyTorch's two bias vectors are added into one.
    Gate order inside each LSTM matrix (PyTorch): input, forget, cell, output.
    """
    def numpy(tensor):
        return tensor.detach().numpy().astype("float32")

    arrays = [("input_weight", numpy(model.input_layer.weight)),
              ("input_bias", numpy(model.input_layer.bias))]
    for name, layer in [("lstm1", model.lstm_1), ("lstm2", model.lstm_2)]:
        arrays += [(name + "_weight_input", numpy(layer.weight_ih_l0)),
                   (name + "_weight_memory", numpy(layer.weight_hh_l0)),
                   (name + "_bias", numpy(layer.bias_ih_l0 + layer.bias_hh_l0))]
    arrays += [("dense_weight", numpy(model.dense.weight)),
               ("dense_bias", numpy(model.dense.bias)),
               ("head_weight", numpy(model.policy_head.weight)),
               ("head_bias", numpy(model.policy_head.bias))]
    return arrays


def write_floats(path, header_numbers, arrays):
    """Binary file: magic, then int32 header numbers, then the float32 arrays, row-major."""
    with open(path, "wb") as handle:
        handle.write(FILE_MAGIC)
        handle.write(struct.pack("<%di" % len(header_numbers), *header_numbers))
        for array in arrays:
            handle.write(np.ascontiguousarray(array, dtype="<f4").tobytes())


def test_stream(dataset):
    """
    The test year as one stream of days: the 19 days before the first test
    day (to warm up the memory) followed by every test day, already scaled.
    Decision i uses stream rows up to 19 + i.
    """
    return np.concatenate([dataset.x_test[0][:-1], dataset.x_test[:, -1]]).astype("float32")


def export_lstm(result, dataset):
    """
    Write three files for one trained LSTM (fold, seed):
      <name>.bin            header (version, features, hidden size) + weights
      <name>_stream.bin     header (days, features) + the scaled input stream
      <name>_expected.bin   header (decisions, 3) + NumPy fp32 logits per test day
      <name>_expected_int8.bin  the same for the NumPy int8 version
    plus <name>.json describing the layout, for humans.
    """
    os.makedirs(INFERENCE_DIR, exist_ok=True)
    name = "lstm_fold%d_seed%d" % (result.fold_number, result.seed)
    base = os.path.join(INFERENCE_DIR, name)
    arrays = lstm_arrays(result.model)
    feature_count = arrays[0][1].shape[1]
    hidden = arrays[0][1].shape[0]
    write_floats(base + ".bin", [FILE_VERSION, feature_count, hidden], [a for _, a in arrays])

    stream = test_stream(dataset)
    write_floats(base + "_stream.bin", [FILE_VERSION, stream.shape[0], stream.shape[1]], [stream])

    expected = NumpyStreamingLSTM(arrays).run_stream(stream)[config.WINDOW_LENGTH - 1:]
    write_floats(base + "_expected.bin", [FILE_VERSION, expected.shape[0], expected.shape[1]],
                 [expected.astype("float32")])
    expected_int8 = NumpyStreamingLSTM(arrays, use_int8=True).run_stream(stream)[config.WINDOW_LENGTH - 1:]
    write_floats(base + "_expected_int8.bin", [FILE_VERSION, expected_int8.shape[0], 3],
                 [expected_int8.astype("float32")])

    layout = {"version": FILE_VERSION, "magic": FILE_MAGIC.decode(),
              "header": "int32 version, int32 features, int32 hidden",
              "arrays_in_order": [[n, list(a.shape)] for n, a in arrays],
              "gate_order": "input, forget, cell, output (PyTorch)",
              "fold": result.fold_number, "seed": result.seed, "test_year": dataset.test_year,
              "first_decision_row_in_stream": config.WINDOW_LENGTH - 1,
              "class_order": config.CLASS_NAMES}
    with open(base + ".json", "w") as handle:
        json.dump(layout, handle, indent=2)
    return base


# ---------------------------------------------------------------------------
# 2. NumPy reference, fp32 or int8
# ---------------------------------------------------------------------------

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def quantise_rows(weight):
    """
    Symmetric int8 weights, one scale per output row:
        scale = max |row| / 127,  q = round(w / scale)  in -127..127
    Returns (int8 matrix, float32 scales).
    """
    scales = np.abs(weight).max(axis=1) / INT8_LEVELS
    scales[scales == 0] = 1.0
    quantised = np.round(weight / scales[:, None]).astype("int8")
    return quantised, scales.astype("float32")


def quantise_vector(vector):
    """Same idea for one activation vector, with one scale for the whole vector."""
    scale = float(np.abs(vector).max()) / INT8_LEVELS
    if scale == 0:
        scale = 1.0
    return np.round(vector / scale).astype("int8"), scale


class Linear:
    """y = W x + b, either in fp32 or with int8 weights and int8 inputs."""

    def __init__(self, weight, bias, use_int8):
        self.use_int8 = use_int8
        self.bias = bias.astype("float32")
        if use_int8:
            self.weight, self.scales = quantise_rows(weight)
            self.weight = self.weight.astype("int32")      # int32 sums, as the C++ code does
        else:
            self.weight = weight.astype("float32")

    def __call__(self, x):
        if not self.use_int8:
            return self.weight @ x + self.bias
        quantised, x_scale = quantise_vector(x)
        sums = self.weight @ quantised.astype("int32")     # exact integer sums
        return sums.astype("float32") * (self.scales * x_scale) + self.bias


class NumpyStreamingLSTM:
    """
    The trained LSTM in plain NumPy. step(x) takes one day's 9 scaled
    features and returns the 3 logits, keeping each LSTM's memory (h, c)
    for the next call. reset() goes back to zero memory.

    One LSTM step (gates i, f, g, o):
        [i, f, g, o] = W_input x + W_memory h + b
        c = sigmoid(f) * c + sigmoid(i) * tanh(g)
        h = sigmoid(o) * tanh(c)
    """

    def __init__(self, arrays, use_int8=False):
        weights = dict(arrays)
        self.hidden = weights["input_bias"].shape[0]
        self.input_layer = Linear(weights["input_weight"], weights["input_bias"], use_int8)
        self.lstm_layers = []
        for name in ["lstm1", "lstm2"]:
            # One matrix for [input, memory] so each step is a single matrix-vector product.
            joined = np.concatenate([weights[name + "_weight_input"],
                                     weights[name + "_weight_memory"]], axis=1)
            self.lstm_layers.append(Linear(joined, weights[name + "_bias"], use_int8))
        self.dense = Linear(weights["dense_weight"], weights["dense_bias"], use_int8)
        self.head = Linear(weights["head_weight"], weights["head_bias"], use_int8)
        self.reset()

    def reset(self):
        zeros = np.zeros(self.hidden, dtype="float32")
        self.memory = [(zeros.copy(), zeros.copy()) for _ in self.lstm_layers]

    def step(self, x):
        value = np.maximum(self.input_layer(x), 0.0)
        for number, layer in enumerate(self.lstm_layers):
            h, c = self.memory[number]
            gates = layer(np.concatenate([value, h]))
            i, f, g, o = np.split(gates, 4)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
            self.memory[number] = (h, c)
            value = h
        return self.head(np.maximum(self.dense(value), 0.0))

    def run_stream(self, stream):
        """Logits for every row of a stream, starting from zero memory."""
        self.reset()
        return np.stack([self.step(row) for row in stream]).astype("float64")

    def run_window(self, window):
        """Windowed decision: zero memory, read all 20 days, logits of the last."""
        self.reset()
        for row in window:
            logits = self.step(row)
        return logits


# ---------------------------------------------------------------------------
# 3-4. Parity and int8 checks
# ---------------------------------------------------------------------------

def torch_stream_logits(model, stream):
    with torch.no_grad():
        states, _ = model.sequence_states(torch.from_numpy(stream[None, :, :]))
        return model.head(states[0]).numpy().astype("float64")


def check_parity(result, stream):
    """NumPy fp32 streaming must match PyTorch streaming on every day."""
    numpy_logits = NumpyStreamingLSTM(lstm_arrays(result.model)).run_stream(stream)
    torch_logits = torch_stream_logits(result.model, stream)
    gap = float(np.max(np.abs(numpy_logits - torch_logits)))
    same = bool(np.all(numpy_logits.argmax(axis=1) == torch_logits.argmax(axis=1)))
    if gap > PARITY_TOLERANCE or not same:
        raise AssertionError("NumPy and PyTorch disagree on fold %d seed %d (largest logit gap %.2e)"
                             % (result.fold_number, result.seed, gap))
    return gap


def int8_row(result, dataset, stream):
    """Decisions of fp32 vs int8 NumPy streaming on one run's test year."""
    arrays = lstm_arrays(result.model)
    first = config.WINDOW_LENGTH - 1
    fp32 = NumpyStreamingLSTM(arrays).run_stream(stream)[first:].argmax(axis=1)
    int8 = NumpyStreamingLSTM(arrays, use_int8=True).run_stream(stream)[first:].argmax(axis=1)
    row = {"fold": result.fold_number, "seed": result.seed, "test_year": dataset.test_year,
           "action_agreement": float(np.mean(fp32 == int8))}
    for name, actions in [("fp32", fp32), ("int8", int8)]:
        metrics, _ = evaluate_actions(actions, dataset.y_test, dataset.test_fwd_returns,
                                      "target", config.COST_BPS)
        row["macro_f1_" + name] = macro_f1(dataset.y_test, actions)
        row["sharpe_" + name] = metrics["sharpe"]
    return row


# ---------------------------------------------------------------------------
# 5. Python latency
# ---------------------------------------------------------------------------

def time_calls(function, calls=TIMING_CALLS, warmup=200):
    """Run function() many times; return (p50, p99) in microseconds."""
    for _ in range(warmup):
        function()
    durations = np.zeros(calls)
    for i in range(calls):
        start = time.perf_counter_ns()
        function()
        durations[i] = time.perf_counter_ns() - start
    return float(np.percentile(durations, 50) / 1000), float(np.percentile(durations, 99) / 1000)


def python_latency(result, stream):
    """Latency per decision for one trained LSTM, PyTorch and NumPy, windowed and streaming."""
    model = result.model
    window = torch.from_numpy(stream[None, :config.WINDOW_LENGTH])
    one_day = torch.from_numpy(stream[None, config.WINDOW_LENGTH:config.WINDOW_LENGTH + 1])
    numpy_model = NumpyStreamingLSTM(lstm_arrays(model))
    numpy_window = stream[:config.WINDOW_LENGTH]
    numpy_day = stream[config.WINDOW_LENGTH]
    with torch.inference_mode():
        _, carried = model.sequence_states(window)
        measured = [
            ("PyTorch", "windowed (20 days)", lambda: model(window)),
            ("PyTorch", "streaming (1 day)",
             lambda: model.head(model.sequence_states(one_day, carried)[0][:, -1])),
            ("NumPy", "windowed (20 days)", lambda: numpy_model.run_window(numpy_window)),
            ("NumPy", "streaming (1 day)", lambda: numpy_model.step(numpy_day)),
        ]
        rows = []
        for implementation, mode, function in measured:
            p50, p99 = time_calls(function)
            rows.append({"machine": machine_label(), "implementation": implementation,
                         "precision": "fp32", "mode": mode,
                         "p50_us": p50, "p99_us": p99})
    return rows


def machine_label():
    return "%s %s (this run)" % (platform.system(), platform.machine())


def model_cost(arrays):
    """
    Multiply-adds per decision and weight memory, worked out from the
    exported shapes (the two PyTorch biases of each LSTM are already joined).
      streaming : input layer + both LSTM steps for the new day, then the head
      windowed  : the same day-part 20 times, then the head
    int8 memory: 1 byte per matrix entry, plus fp32 biases and one fp32 scale per row.
    """
    weights = dict(arrays)
    per_day = (weights["input_weight"].size
               + weights["lstm1_weight_input"].size + weights["lstm1_weight_memory"].size
               + weights["lstm2_weight_input"].size + weights["lstm2_weight_memory"].size)
    once = weights["dense_weight"].size + weights["head_weight"].size
    matrices = [a for _, a in arrays if a.ndim == 2]
    vectors = [a for _, a in arrays if a.ndim == 1]
    fp32_bytes = 4 * sum(a.size for _, a in arrays)
    int8_bytes = sum(m.size for m in matrices) + 4 * sum(v.size for v in vectors) \
        + 4 * sum(m.shape[0] for m in matrices)
    return {"macs_streaming": per_day + once,
            "macs_windowed": config.WINDOW_LENGTH * per_day + once,
            "weights_fp32_bytes": fp32_bytes, "weights_int8_bytes": int8_bytes}


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------

def run_inference_checks(results, fold_datasets, seeds):
    """
    Export seed 0 of every fold, check NumPy against PyTorch for every run,
    the int8 decisions for every run, and time the last fold's seed-0 model.
    Returns (parity table, int8 table, latency table).
    """
    parity_rows, int8_rows = [], []
    for dataset in fold_datasets:
        stream = test_stream(dataset)
        for seed in seeds:
            result = results[("lstm", dataset.fold_number, seed)]
            gap = check_parity(result, stream)
            parity_rows.append({"fold": dataset.fold_number, "seed": seed, "max_logit_gap": gap})
            int8_rows.append(int8_row(result, dataset, stream))
            if seed == seeds[0]:
                export_lstm(result, dataset)

    parity = pd.DataFrame(parity_rows)
    int8 = pd.DataFrame(int8_rows)
    log.info("  NumPy vs PyTorch: same action on every test day of %d runs, largest logit gap %.1e",
             len(parity), parity["max_logit_gap"].max())
    log.info("  int8 vs fp32: %.1f%% same decisions (lowest run %.1f%%); macro-F1 %.3f -> %.3f, "
             "Sharpe %.2f -> %.2f",
             100 * int8["action_agreement"].mean(), 100 * int8["action_agreement"].min(),
             int8["macro_f1_fp32"].mean(), int8["macro_f1_int8"].mean(),
             int8["sharpe_fp32"].mean(), int8["sharpe_int8"].mean())
    log.info("  exported %d models and test streams to %s (input for extension/)",
             len(fold_datasets), INFERENCE_DIR)

    last = fold_datasets[-1]
    latency = pd.DataFrame(python_latency(results[("lstm", last.fold_number, seeds[0])],
                                          test_stream(last)))
    cost = model_cost(lstm_arrays(results[("lstm", last.fold_number, seeds[0])].model))
    for _, row in latency.iterrows():
        log.info("  %-8s %-20s p50 %7.1f us, p99 %7.1f us", row["implementation"], row["mode"],
                 row["p50_us"], row["p99_us"])
    log.info("  work per decision: %d multiply-adds streaming vs %d windowed; weights %.0f KB fp32, "
             "%.0f KB int8", cost["macs_streaming"], cost["macs_windowed"],
             cost["weights_fp32_bytes"] / 1024, cost["weights_int8_bytes"] / 1024)
    return parity, int8, latency


def read_extension_results():
    """
    Collect the C++ results committed under extension/results/ (one set per
    machine, written by extension/run_inference_bench.py). Returns
    (latency table, cache sweep table), or (None, None) if there are none.
    """
    latency_files = sorted(glob.glob(os.path.join(EXTENSION_RESULTS_DIR, "latency_*.csv")))
    sweep_files = sorted(glob.glob(os.path.join(EXTENSION_RESULTS_DIR, "sweep_*.csv")))
    if not latency_files:
        log.info("  no C++ results in %s yet (run extension/run_inference_bench.py)",
                 EXTENSION_RESULTS_DIR)
        return None, None, {}
    latency = pd.concat([pd.read_csv(path) for path in latency_files], ignore_index=True)
    sweep = pd.concat([pd.read_csv(path) for path in sweep_files], ignore_index=True) if sweep_files else None
    machines = {}
    for path in sorted(glob.glob(os.path.join(EXTENSION_RESULTS_DIR, "machine_*.json"))):
        with open(path) as handle:
            info = json.load(handle)
        machines[info["machine"]] = info
    log.info("  read C++ results for %d machine(s): %s", latency["machine"].nunique(),
             ", ".join(latency["machine"].unique()))
    return latency, sweep, machines
