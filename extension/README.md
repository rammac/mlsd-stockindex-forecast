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

## Reading the results

Two separate effects show up in the sweep, and only the second is about
cache fit:

1. **Before the weights leave the cache**, int8 and fp32 can still differ,
   for reasons of instruction width and bytes read per step, not cache fit.
   On the Apple M1 Pro int8 is 1.7x faster at our size (hidden 128: 11.3 us vs
   19.3 us), although the fp32 weights (1.1 MB) fit easily in its 12 MB L2.
   On an x86 Xeon with AVX2 the two were about equal at this size. This
   experiment does not separate the two possible causes (ARM's 128-bit
   vectors hold 8 of the 16-bit int8 products but only 4 floats; int8 also
   reads 4x fewer weight bytes per step).
2. **Once fp32 weights no longer fit in L2**, fp32 time per multiply-add
   climbs while int8, with 4x smaller weights, stays in cache longer. On the
   M1 Pro fp32 turns up between hidden 256 (4.4 MB) and 512 (17 MB) and
   int8 stays flat up to hidden 1024 (17.5 MB), where it is 3.9x faster.
