// Streaming inference for the trained LSTM policy, in C++ (T8, decision D9).
//
// Optional extension, outside the brief's scope: main.py never builds or runs
// this file. extension/run_inference_bench.py compiles it and collects the
// numbers for the report.
//
// Two versions of the same network, one new day per call, memory carried:
//   fp32  float weights, matrix-vector products with Eigen
//   int8  8-bit integer weights (one scale per row) and inputs rounded to
//         the same -127..127 range (one scale per vector), products summed
//         in 32-bit integers in a plain loop that the compiler turns into
//         vector instructions. The rounded inputs are kept in 16-bit slots:
//         the values are the same, but compilers turn a 16-bit x 16-bit
//         multiply-add into one fast instruction (pmaddwd on x86, smlal on
//         ARM), while an 8-bit loop measured 3x slower on x86. Weights stay
//         8-bit, which is what matters for memory and cache.
//
// Usage:
//   lstm_inference MODEL STREAM EXPECTED_FP32 EXPECTED_INT8
//       parity check against the NumPy reference, then latency of both
//       versions, streaming (1 day) and windowed (20 days)
//   lstm_inference --sweep HIDDEN
//       random weights of a given hidden size, latency per step: shows when
//       the weights stop fitting in the CPU caches
//
// Output: CSV lines on stdout (the bench script reads them).
//
// Abbreviations: fp32 = 32-bit float, int8 = 8-bit integer, LSTM = Long
// Short-Term Memory, p50 / p99 = median / 99th percentile.

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXf;

const int WINDOW_LENGTH = 20;
const int CLASS_COUNT = 3;
const int INT8_LEVELS = 127;

// ---------------------------------------------------------------------------
// Reading the files written by src/inference.py
// ---------------------------------------------------------------------------

struct FloatFile {
    std::vector<int32_t> header;   // version, then two sizes
    std::vector<float> values;
};

FloatFile read_float_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    char magic[8];
    file.read(magic, 8);
    if (std::strncmp(magic, "DAPSLSTM", 8) != 0) throw std::runtime_error("not a DAPS file: " + path);
    FloatFile result;
    result.header.resize(3);
    file.read(reinterpret_cast<char*>(result.header.data()), 3 * sizeof(int32_t));
    float value;
    while (file.read(reinterpret_cast<char*>(&value), sizeof(float))) result.values.push_back(value);
    return result;
}

// Takes the next rows x cols floats from the file, in row-major order.
Matrix take_matrix(const std::vector<float>& values, size_t& position, int rows, int cols) {
    Matrix matrix(rows, cols);
    std::memcpy(matrix.data(), values.data() + position, sizeof(float) * rows * cols);
    position += static_cast<size_t>(rows) * cols;
    return matrix;
}

Vector take_vector(const std::vector<float>& values, size_t& position, int size) {
    Vector vector(size);
    std::memcpy(vector.data(), values.data() + position, sizeof(float) * size);
    position += size;
    return vector;
}

// All weights of one LSTM model, in fp32. Each LSTM's input and memory
// matrices are joined side by side, so one step is one matrix-vector product
// on [input, memory].
struct Weights {
    int features = 0, hidden = 0;
    Matrix input_weight, lstm1_weight, lstm2_weight, dense_weight, head_weight;
    Vector input_bias, lstm1_bias, lstm2_bias, dense_bias, head_bias;
};

Matrix join(const Matrix& left, const Matrix& right) {
    Matrix joined(left.rows(), left.cols() + right.cols());
    joined << left, right;
    return joined;
}

Weights load_weights(const std::string& path) {
    FloatFile file = read_float_file(path);
    Weights w;
    w.features = file.header[1];
    w.hidden = file.header[2];
    const int h = w.hidden;
    size_t at = 0;
    w.input_weight = take_matrix(file.values, at, h, w.features);
    w.input_bias = take_vector(file.values, at, h);
    Matrix input1 = take_matrix(file.values, at, 4 * h, h);
    Matrix memory1 = take_matrix(file.values, at, 4 * h, h);
    w.lstm1_bias = take_vector(file.values, at, 4 * h);
    Matrix input2 = take_matrix(file.values, at, 4 * h, h);
    Matrix memory2 = take_matrix(file.values, at, 4 * h, h);
    w.lstm2_bias = take_vector(file.values, at, 4 * h);
    w.dense_weight = take_matrix(file.values, at, h, h);
    w.dense_bias = take_vector(file.values, at, h);
    w.head_weight = take_matrix(file.values, at, CLASS_COUNT, h);
    w.head_bias = take_vector(file.values, at, CLASS_COUNT);
    if (at != file.values.size()) throw std::runtime_error("unexpected file size: " + path);
    w.lstm1_weight = join(input1, memory1);
    w.lstm2_weight = join(input2, memory2);
    return w;
}

Weights random_weights(int features, int hidden, unsigned seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f / std::sqrt(static_cast<float>(hidden)));
    auto matrix = [&](int rows, int cols) {
        Matrix m(rows, cols);
        for (int i = 0; i < m.size(); ++i) m.data()[i] = normal(generator);
        return m;
    };
    auto vector = [&](int size) {
        Vector v(size);
        for (int i = 0; i < size; ++i) v[i] = normal(generator);
        return v;
    };
    Weights w;
    w.features = features;
    w.hidden = hidden;
    w.input_weight = matrix(hidden, features);
    w.input_bias = vector(hidden);
    w.lstm1_weight = matrix(4 * hidden, 2 * hidden);
    w.lstm1_bias = vector(4 * hidden);
    w.lstm2_weight = matrix(4 * hidden, 2 * hidden);
    w.lstm2_bias = vector(4 * hidden);
    w.dense_weight = matrix(hidden, hidden);
    w.dense_bias = vector(hidden);
    w.head_weight = matrix(CLASS_COUNT, hidden);
    w.head_bias = vector(CLASS_COUNT);
    return w;
}

// ---------------------------------------------------------------------------
// Two kinds of linear layer: y = W x + b
// ---------------------------------------------------------------------------

struct LinearFp32 {
    Matrix weight;
    Vector bias;
    LinearFp32() {}
    LinearFp32(const Matrix& w, const Vector& b) : weight(w), bias(b) {}
    void apply(const Vector& x, Vector& out) const { out.noalias() = weight * x + bias; }
    size_t bytes() const { return sizeof(float) * (weight.size() + bias.size()); }
};

struct LinearInt8 {
    int rows = 0, cols = 0;
    std::vector<int8_t> weight;        // rows x cols, row-major
    std::vector<float> scale, bias;    // one scale per row
    mutable std::vector<int16_t> x_quantised;   // values in -127..127

    LinearInt8() {}
    LinearInt8(const Matrix& w, const Vector& b)
        : rows(static_cast<int>(w.rows())), cols(static_cast<int>(w.cols())),
          weight(static_cast<size_t>(w.rows()) * w.cols()), scale(w.rows()), bias(w.rows()),
          x_quantised(w.cols()) {
        // Symmetric int8 per row: scale = max |row| / 127, q = round(w / scale).
        for (int r = 0; r < rows; ++r) {
            float largest = w.row(r).cwiseAbs().maxCoeff();
            float s = largest > 0 ? largest / INT8_LEVELS : 1.0f;
            scale[r] = s;
            bias[r] = b[r];
            for (int c = 0; c < cols; ++c)
                weight[static_cast<size_t>(r) * cols + c] =
                    static_cast<int8_t>(std::nearbyint(w(r, c) / s));
        }
    }

    void apply(const Vector& x, Vector& out) const {
        // Quantise the input vector with one scale.
        float largest = x.cwiseAbs().maxCoeff();
        float x_scale = largest > 0 ? largest / INT8_LEVELS : 1.0f;
        for (int c = 0; c < cols; ++c)
            x_quantised[c] = static_cast<int16_t>(std::nearbyint(x[c] / x_scale));
        out.resize(rows);
        const int16_t* q = x_quantised.data();
        for (int r = 0; r < rows; ++r) {
            const int8_t* row = weight.data() + static_cast<size_t>(r) * cols;
            int32_t sum = 0;
            for (int c = 0; c < cols; ++c) sum += static_cast<int16_t>(row[c]) * q[c];
            out[r] = static_cast<float>(sum) * scale[r] * x_scale + bias[r];
        }
    }
    size_t bytes() const { return weight.size() + sizeof(float) * (scale.size() + bias.size()); }
};

// ---------------------------------------------------------------------------
// The network, one day per step, memory carried between calls
// ---------------------------------------------------------------------------

template <typename Linear>
struct StreamingLSTM {
    int hidden;
    Linear input_layer, lstm1, lstm2, dense, head;
    Vector h1, c1, h2, c2;               // memory of the two LSTMs
    Vector value, joined, gates, logits; // work buffers, reused every step

    explicit StreamingLSTM(const Weights& w)
        : hidden(w.hidden), input_layer(w.input_weight, w.input_bias),
          lstm1(w.lstm1_weight, w.lstm1_bias), lstm2(w.lstm2_weight, w.lstm2_bias),
          dense(w.dense_weight, w.dense_bias), head(w.head_weight, w.head_bias),
          joined(2 * w.hidden) {
        reset();
    }

    void reset() {
        h1 = Vector::Zero(hidden); c1 = Vector::Zero(hidden);
        h2 = Vector::Zero(hidden); c2 = Vector::Zero(hidden);
    }

    static Vector sigmoid(const Vector& z) { return (1.0f + (-z.array()).exp()).inverse().matrix(); }

    // One LSTM step. Gate order (PyTorch): input, forget, cell, output.
    void lstm_step(const Linear& layer, const Vector& x, Vector& h, Vector& c) {
        joined << x, h;
        layer.apply(joined, gates);
        Vector i = sigmoid(gates.segment(0, hidden));
        Vector f = sigmoid(gates.segment(hidden, hidden));
        Vector g = gates.segment(2 * hidden, hidden).array().tanh().matrix();
        Vector o = sigmoid(gates.segment(3 * hidden, hidden));
        c = f.cwiseProduct(c) + i.cwiseProduct(g);
        h = o.cwiseProduct(c.array().tanh().matrix());
    }

    // New day in, memory updated, 3 logits out (Sell, Hold, Buy).
    const Vector& step(const Vector& day) {
        input_layer.apply(day, value);
        value = value.cwiseMax(0.0f);
        lstm_step(lstm1, value, h1, c1);
        lstm_step(lstm2, h1, h2, c2);
        dense.apply(h2, value);
        value = value.cwiseMax(0.0f);
        head.apply(value, logits);
        return logits;
    }

    size_t weight_bytes() const {
        return input_layer.bytes() + lstm1.bytes() + lstm2.bytes() + dense.bytes() + head.bytes();
    }
};

// ---------------------------------------------------------------------------
// Measurements
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

struct Timing { double p50_us, p99_us; };

Timing percentiles(std::vector<double>& nanoseconds) {
    std::sort(nanoseconds.begin(), nanoseconds.end());
    size_t n = nanoseconds.size();
    return {nanoseconds[n / 2] / 1000.0, nanoseconds[std::min(n - 1, n * 99 / 100)] / 1000.0};
}

std::vector<Vector> stream_rows(const FloatFile& file) {
    int days = file.header[1], features = file.header[2];
    std::vector<Vector> rows;
    for (int d = 0; d < days; ++d) {
        Vector row(features);
        for (int f = 0; f < features; ++f) row[f] = file.values[static_cast<size_t>(d) * features + f];
        rows.push_back(row);
    }
    return rows;
}

int argmax(const Vector& v) {
    int best = 0;
    for (int i = 1; i < v.size(); ++i) if (v[i] > v[best]) best = i;
    return best;
}

// Run the whole stream from zero memory and compare every decision with the
// NumPy logits. Returns {share of same actions, largest absolute logit gap}.
template <typename Model>
std::pair<double, double> parity(Model& model, const std::vector<Vector>& rows, const FloatFile& expected) {
    model.reset();
    int same = 0, decisions = 0;
    double gap = 0.0;
    for (size_t d = 0; d < rows.size(); ++d) {
        const Vector& logits = model.step(rows[d]);
        if (static_cast<int>(d) < WINDOW_LENGTH - 1) continue;
        const float* want = &expected.values[static_cast<size_t>(decisions) * CLASS_COUNT];
        int want_action = static_cast<int>(std::max_element(want, want + CLASS_COUNT) - want);
        same += (argmax(logits) == want_action);
        for (int k = 0; k < CLASS_COUNT; ++k) gap = std::max(gap, std::fabs(double(logits[k]) - want[k]));
        ++decisions;
    }
    return {static_cast<double>(same) / decisions, gap};
}

// Latency of one streaming step (one new day, memory carried).
template <typename Model>
Timing time_streaming(Model& model, const std::vector<Vector>& rows, int calls) {
    model.reset();
    for (int i = 0; i < 500; ++i) model.step(rows[i % rows.size()]);   // warm-up
    std::vector<double> ns(calls);
    volatile float sink = 0;
    for (int i = 0; i < calls; ++i) {
        const Vector& day = rows[i % rows.size()];
        auto start = Clock::now();
        sink = sink + model.step(day)[0];
        ns[i] = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    }
    return percentiles(ns);
}

// Latency of one windowed decision (zero memory, read 20 days).
template <typename Model>
Timing time_windowed(Model& model, const std::vector<Vector>& rows, int calls) {
    std::vector<double> ns(calls);
    volatile float sink = 0;
    int last_start = static_cast<int>(rows.size()) - WINDOW_LENGTH;
    for (int i = 0; i < calls + 50; ++i) {
        int start_row = i % (last_start + 1);
        auto start = Clock::now();
        model.reset();
        for (int d = 0; d < WINDOW_LENGTH; ++d) sink = sink + model.step(rows[start_row + d])[0];
        double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        if (i >= 50) ns[i - 50] = elapsed;                               // first 50 = warm-up
    }
    return percentiles(ns);
}

long peak_memory_kb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return usage.ru_maxrss / 1024;   // bytes on macOS
#else
    return usage.ru_maxrss;          // kilobytes on Linux
#endif
}

int run_model(const std::string& model_path, const std::string& stream_path,
              const std::string& expected_path, const std::string& expected_int8_path) {
    Weights weights = load_weights(model_path);
    FloatFile stream = read_float_file(stream_path);
    FloatFile expected = read_float_file(expected_path);
    FloatFile expected_int8 = read_float_file(expected_int8_path);
    std::vector<Vector> rows = stream_rows(stream);

    StreamingLSTM<LinearFp32> fp32(weights);
    StreamingLSTM<LinearInt8> int8(weights);

    auto fp32_check = parity(fp32, rows, expected);
    auto int8_check = parity(int8, rows, expected_int8);
    auto int8_vs_fp32 = parity(int8, rows, expected);

    std::printf("implementation,precision,mode,p50_us,p99_us,weight_bytes,"
                "agreement_with_numpy,max_logit_gap,agreement_with_fp32,peak_memory_kb\n");
    struct Row { const char* precision; const char* mode; Timing t; size_t bytes;
                 std::pair<double, double> check; double vs_fp32; };
    std::vector<Row> results = {
        {"fp32", "streaming (1 day)", time_streaming(fp32, rows, 20000), fp32.weight_bytes(), fp32_check, 1.0},
        {"fp32", "windowed (20 days)", time_windowed(fp32, rows, 2000), fp32.weight_bytes(), fp32_check, 1.0},
        {"int8", "streaming (1 day)", time_streaming(int8, rows, 20000), int8.weight_bytes(), int8_check, int8_vs_fp32.first},
        {"int8", "windowed (20 days)", time_windowed(int8, rows, 2000), int8.weight_bytes(), int8_check, int8_vs_fp32.first},
    };
    long memory = peak_memory_kb();
    for (const Row& r : results)
        std::printf("C++,%s,%s,%.3f,%.3f,%zu,%.4f,%.2e,%.4f,%ld\n", r.precision, r.mode,
                    r.t.p50_us, r.t.p99_us, r.bytes, r.check.first, r.check.second, r.vs_fp32, memory);
    return 0;
}

int run_sweep(int hidden) {
    const int features = 9;
    Weights weights = random_weights(features, hidden, 42);
    StreamingLSTM<LinearFp32> fp32(weights);
    StreamingLSTM<LinearInt8> int8(weights);
    std::vector<Vector> rows;
    std::mt19937 generator(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int d = 0; d < 256; ++d) {
        Vector row(features);
        for (int f = 0; f < features; ++f) row[f] = normal(generator);
        rows.push_back(row);
    }
    // Multiply-adds per streaming step, as in src/inference.py.
    double macs = double(hidden) * features + 2.0 * 4 * hidden * 2 * hidden + double(hidden) * hidden + 3.0 * hidden;
    int calls = static_cast<int>(std::max(300.0, std::min(20000.0, 3e9 / macs)));
    Timing t32 = time_streaming(fp32, rows, calls);
    Timing t8 = time_streaming(int8, rows, calls);
    std::printf("hidden,macs_per_step,fp32_bytes,int8_bytes,fp32_p50_us,int8_p50_us\n");
    std::printf("%d,%.0f,%zu,%zu,%.3f,%.3f\n", hidden, macs, fp32.weight_bytes(), int8.weight_bytes(),
                t32.p50_us, t8.p50_us);
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--sweep") return run_sweep(std::atoi(argv[2]));
        if (argc == 5) return run_model(argv[1], argv[2], argv[3], argv[4]);
        std::fprintf(stderr, "usage: %s MODEL STREAM EXPECTED_FP32 EXPECTED_INT8\n"
                             "       %s --sweep HIDDEN\n", argv[0], argv[0]);
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
