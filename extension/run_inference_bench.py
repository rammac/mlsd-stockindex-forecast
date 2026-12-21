"""
Optional C++ inference bench (T8, decision D9). Not part of the graded run:
main.py never calls this script and environment.yml has no C++ packages.

What it does, on the machine you run it on:
  1. compiles extension/cpp/lstm_inference.cpp with the system C++ compiler
     and the Eigen headers (a header-only matrix library)
  2. for each fold's exported LSTM (written by `python main.py` into
     outputs/inference/): checks that the C++ fp32 and int8 versions make the
     same decisions as the NumPy reference, then times them, streaming
     (one new day) and windowed (re-read 20 days)
  3. cache sweep: the same code with random weights of hidden size 32 to
     1024, to show where the weights stop fitting in the CPU caches
  4. writes extension/results/latency_<machine>.csv, sweep_<machine>.csv and
     machine_<machine>.json. Commit these: main.py reads them for the
     report's inference table and figure.

Run, after `python main.py`, from the repository root:
    python extension/run_inference_bench.py

Needs a C++17 compiler (Apple clang from the Xcode command line tools, or
g++) and Eigen 3.4:
    macOS : brew install eigen          (found in /opt/homebrew/include/eigen3)
    Ubuntu: sudo apt install libeigen3-dev   (found in /usr/include/eigen3)
or set EIGEN_INCLUDE to the folder that contains "Eigen/Dense".
"""

import csv
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "extension", "cpp", "lstm_inference.cpp")
BUILD_DIR = os.path.join(ROOT, "extension", "build")
BINARY = os.path.join(BUILD_DIR, "lstm_inference")
RESULTS_DIR = os.path.join(ROOT, "extension", "results")
EXPORT_DIR = os.path.join(ROOT, "outputs", "inference")

EIGEN_CANDIDATES = ["/opt/homebrew/include/eigen3",       # Homebrew on Apple Silicon
                    "/usr/local/include/eigen3",          # Homebrew on Intel Macs
                    "/usr/include/eigen3"]                # Ubuntu / Debian package
SWEEP_HIDDEN_SIZES = [32, 64, 128, 256, 512, 768, 1024]
FOLDS = [1, 2, 3, 4]


def stop(message):
    print("error: " + message)
    sys.exit(1)


def find_compiler():
    for name in [os.environ.get("CXX"), "c++", "clang++", "g++"]:
        if name and shutil.which(name):
            return shutil.which(name)
    stop("no C++ compiler found (install the Xcode command line tools or g++)")


def find_eigen():
    candidates = [os.environ.get("EIGEN_INCLUDE")] + EIGEN_CANDIDATES
    if os.environ.get("CONDA_PREFIX"):
        candidates.append(os.path.join(os.environ["CONDA_PREFIX"], "include", "eigen3"))
    for folder in candidates:
        if folder and os.path.exists(os.path.join(folder, "Eigen", "Dense")):
            return folder
    stop("Eigen not found; install it (brew install eigen / apt install libeigen3-dev) "
         "or set EIGEN_INCLUDE")


def compile_bench(compiler, eigen):
    """-O3 = full optimisation; native = use every vector instruction this CPU has."""
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    native_flag = "-mcpu=native" if is_arm else "-march=native"
    os.makedirs(BUILD_DIR, exist_ok=True)
    command = [compiler, "-std=c++17", "-O3", native_flag, "-DNDEBUG", "-I" + eigen,
               SOURCE, "-o", BINARY]
    print("compiling: " + " ".join(command))
    subprocess.run(command, check=True)
    return " ".join(command[1:5])


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def size_in_bytes(text):
    """'48 KiB (4 instances)' or '2 MiB' -> bytes of ONE instance (per core or per cluster)."""
    match = re.match(r"\s*([\d.]+)\s*([KMG]i?B)", text)
    if not match:
        return None
    unit = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[match.group(2)[0]]
    total = float(match.group(1)) * unit
    instances = re.search(r"\((\d+) instances?\)", text)
    return int(total / int(instances.group(1))) if instances else int(total)


def machine_info():
    """CPU name and cache sizes (L1 data, L2) from sysctl on macOS or lscpu on Linux."""
    info = {"system": platform.system(), "architecture": platform.machine(),
            "cpu": platform.processor(), "l1d_bytes": None, "l2_bytes": None}
    if platform.system() == "Darwin":
        info["cpu"] = command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or info["cpu"]
        # Apple Silicon reports the performance cores as perflevel0.
        for key, names in [("l1d_bytes", ["hw.perflevel0.l1dcachesize", "hw.l1dcachesize"]),
                           ("l2_bytes", ["hw.perflevel0.l2cachesize", "hw.l2cachesize"])]:
            for name in names:
                value = command_output(["sysctl", "-n", name])
                if value.isdigit():
                    info[key] = int(value)
                    break
    else:
        for line in command_output(["lscpu"]).splitlines():
            label, _, value = line.partition(":")
            label = label.strip()
            if label == "Model name":
                info["cpu"] = value.strip()
            elif label == "L1d cache":
                info["l1d_bytes"] = size_in_bytes(value)
            elif label == "L2 cache":
                info["l2_bytes"] = size_in_bytes(value)
    tag = re.sub(r"[^a-z0-9]+", "-", ("%s %s %s" % (info["system"], info["architecture"], info["cpu"])).lower())
    info["machine"] = tag.strip("-")[:60]
    return info


def run_binary(arguments):
    output = subprocess.run([BINARY] + arguments, capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(io.StringIO(output)))


def bench_models(machine):
    rows = []
    for fold in FOLDS:
        base = os.path.join(EXPORT_DIR, "lstm_fold%d_seed0" % fold)
        files = [base + ".bin", base + "_stream.bin", base + "_expected.bin", base + "_expected_int8.bin"]
        if not all(os.path.exists(f) for f in files):
            stop("exported model files missing in %s; run `python main.py` first" % EXPORT_DIR)
        for row in run_binary(files):
            row.update({"machine": machine, "fold": fold})
            rows.append(row)
        fp32 = [r for r in rows if r["fold"] == fold and r["precision"] == "fp32"][0]
        int8 = [r for r in rows if r["fold"] == fold and r["precision"] == "int8"][0]
        print("fold %d: fp32 matches NumPy on %.1f%% of days (largest logit gap %s), "
              "int8 matches NumPy int8 on %.1f%% and fp32 on %.1f%%"
              % (fold, 100 * float(fp32["agreement_with_numpy"]), fp32["max_logit_gap"],
                 100 * float(int8["agreement_with_numpy"]), 100 * float(int8["agreement_with_fp32"])))
        if float(fp32["agreement_with_numpy"]) < 1.0:
            stop("C++ fp32 does not reproduce the NumPy decisions for fold %d" % fold)
    return rows


def bench_sweep(machine):
    rows = []
    for hidden in SWEEP_HIDDEN_SIZES:
        row = run_binary(["--sweep", str(hidden)])[0]
        row["machine"] = machine
        rows.append(row)
        print("hidden %4d: weights %8.0f KB fp32 / %8.0f KB int8, step %9.1f us fp32 / %9.1f us int8"
              % (hidden, int(row["fp32_bytes"]) / 1024, int(row["int8_bytes"]) / 1024,
                 float(row["fp32_p50_us"]), float(row["int8_p50_us"])))
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote " + os.path.relpath(path, ROOT))


def main():
    compiler = find_compiler()
    eigen = find_eigen()
    flags = compile_bench(compiler, eigen)
    info = machine_info()
    info.update({"compiler": command_output([compiler, "--version"]).splitlines()[0],
                 "flags": flags, "eigen": eigen})
    print("machine: %s (L1d %s bytes, L2 %s bytes)" % (info["cpu"], info["l1d_bytes"], info["l2_bytes"]))

    latency = bench_models(info["machine"])
    sweep = bench_sweep(info["machine"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_csv(os.path.join(RESULTS_DIR, "latency_%s.csv" % info["machine"]), latency)
    write_csv(os.path.join(RESULTS_DIR, "sweep_%s.csv" % info["machine"]), sweep)
    path = os.path.join(RESULTS_DIR, "machine_%s.json" % info["machine"])
    with open(path, "w") as handle:
        json.dump(info, handle, indent=2)
    print("wrote " + os.path.relpath(path, ROOT))
    print("Commit extension/results/ so `python main.py` can build the report table and figure.")


if __name__ == "__main__":
    main()
