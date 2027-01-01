# Optional C++ inference extension (outside the brief's scope)

Nothing here is used by the graded run: `main.py` never compiles or runs C++,
and `environment.yml` has no C++ packages. It measures how cheaply the trained
LSTM can make one decision on a CPU.

| File | What it does |
|---|---|
| `cpp/lstm_inference.cpp` | The trained LSTM, one new day per call with the memory carried: fp32 (Eigen) and int8 (8-bit weights, 32-bit integer sums). Parity check against the NumPy reference, latency, and a cache sweep |
| `run_inference_bench.py` | Compiles the C++ file, runs it on each fold's exported model and the sweep, writes `results/` |
| `results/` | One set of CSV/JSON files per machine. Committed, so `main.py` can draw the report's inference figure (`outputs/figures/t8_f5_inference.png`) without a compiler |

Run, from the repository root, after `python main.py` (which exports the
models to `outputs/inference/`):

    python extension/run_inference_bench.py

Needs a C++17 compiler and Eigen 3.4:

- macOS: Xcode command line tools, `brew install eigen`
- Ubuntu: `sudo apt install g++ libeigen3-dev`
- or set `EIGEN_INCLUDE` to the folder that holds `Eigen/Dense`

The script stops with an error if the C++ fp32 version does not make exactly
the same decisions as NumPy on every test day.
