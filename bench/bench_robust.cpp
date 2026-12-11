#include "robust_regression.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

long long maximumRssKib() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        return usage.ru_maxrss;
    }
    return -1;
}

struct BenchCase {
    int n;
    int d;
    int contamination_percent;
    int duplicate_rows;
};

struct BenchResult {
    BenchCase config;
    double p50_ms;
    double p95_ms;
    double p99_ms;
    double min_ms;
    double max_ms;
    double mean_ms;
    std::size_t auxiliary_bytes;
    std::size_t design_bytes;
    double auxiliary_ratio;
    long long rss_kib;
    double rss_to_design_ratio;
    bool latency_passed;
    bool memory_passed;
    bool passed;
};

void generateData(const BenchCase& config, std::vector<double>& X,
                  std::vector<double>& y, std::vector<double>& true_beta) {
    const int n = config.n;
    const int d = config.d;
    std::mt19937_64 rng(0x52523035310051ULL);
    std::normal_distribution<double> noise(0.0, 0.05);
    std::uniform_real_distribution<double> uniform(-2.0, 2.0);
    std::uniform_real_distribution<double> outlier_magnitude(18.0, 55.0);

    true_beta.resize(static_cast<std::size_t>(d));
    std::vector<double> column_scale(static_cast<std::size_t>(d));
    for (int j = 0; j < d; ++j) {
        true_beta[static_cast<std::size_t>(j)] = 0.6 + 0.12 * j;
        column_scale[static_cast<std::size_t>(j)] =
            std::pow(10.0, static_cast<double>(j % 4) - 1.5);
    }

    X.resize(static_cast<std::size_t>(n) * d);
    y.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            X[static_cast<std::size_t>(i) * d + j] =
                uniform(rng) * column_scale[static_cast<std::size_t>(j)];
        }
        double prediction = 0.0;
        for (int j = 0; j < d; ++j) {
            prediction +=
                X[static_cast<std::size_t>(i) * d + j] *
                true_beta[static_cast<std::size_t>(j)];
        }
        y[static_cast<std::size_t>(i)] = prediction + noise(rng);
        if (i * 100 / n < config.contamination_percent) {
            const double sign = (rng() % 2 == 0) ? 1.0 : -1.0;
            y[static_cast<std::size_t>(i)] += sign * outlier_magnitude(rng);
            X[static_cast<std::size_t>(i) * d] +=
                sign * outlier_magnitude(rng) * 0.25;
        }
    }

    for (int duplicate = 0; duplicate < config.duplicate_rows; ++duplicate) {
        const int source = duplicate % n;
        for (int j = 0; j < d; ++j) {
            X.push_back(X[static_cast<std::size_t>(source) * d + j]);
        }
        y.push_back(y[static_cast<std::size_t>(source)]);
    }
}

double percentileMs(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const std::size_t index = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::ceil(fraction * values.size())) - 1);
    return values[index];
}

BenchResult runBenchmark(const BenchCase& config, int warmup, int repeats,
                         double latency_gate_ms) {
    std::vector<double> X;
    std::vector<double> y;
    std::vector<double> true_beta;
    generateData(config, X, y, true_beta);
    const int total_n = static_cast<int>(y.size());

    rr::Options options;
    // Use the shipped deterministic defaults in the performance gate.

    for (int warm = 0; warm < warmup; ++warm) {
        rr::Result warm_result;
        rr::Status warm_status =
            rr::fitRobustLinear(X.data(), total_n, config.d, y.data(), options,
                               warm_result);
        if (warm_status != rr::Status::Ok) {
            std::cerr << "warmup fit failed: " << rr::statusName(warm_status)
                      << '\n';
            std::exit(1);
        }
    }

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<std::size_t>(repeats));
    double total_ms = 0.0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        rr::Result result;
        const auto start = Clock::now();
        rr::Status status = rr::fitRobustLinear(
            X.data(), total_n, config.d, y.data(), options, result);
        const auto finish = Clock::now();
        if (status != rr::Status::Ok) {
            std::cerr << "timed fit failed: " << rr::statusName(status) << '\n';
            std::exit(1);
        }
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(finish - start).count();
        latencies_ms.push_back(elapsed_ms);
        total_ms += elapsed_ms;
    }

    rr::Result final_result;
    rr::fitRobustLinear(X.data(), total_n, config.d, y.data(), options,
                        final_result);
    const std::size_t design_bytes =
        static_cast<std::size_t>(total_n) * config.d * sizeof(double);
    const double auxiliary_ratio =
        static_cast<double>(final_result.auxiliary_bytes) /
        static_cast<double>(design_bytes);
    const long long rss_kib = maximumRssKib();
    const double rss_ratio =
        static_cast<double>(rss_kib * 1024) / static_cast<double>(design_bytes);
    const double p99 = percentileMs(latencies_ms, 0.99);

    BenchResult result{};
    result.config = config;
    result.p50_ms = percentileMs(latencies_ms, 0.50);
    result.p95_ms = percentileMs(latencies_ms, 0.95);
    result.p99_ms = p99;
    result.min_ms = *std::min_element(latencies_ms.begin(), latencies_ms.end());
    result.max_ms = *std::max_element(latencies_ms.begin(), latencies_ms.end());
    result.mean_ms = total_ms / static_cast<double>(repeats);
    result.auxiliary_bytes = final_result.auxiliary_bytes;
    result.design_bytes = design_bytes;
    result.auxiliary_ratio = auxiliary_ratio;
    result.rss_kib = rss_kib;
    result.rss_to_design_ratio = rss_ratio;
    result.latency_passed = p99 < latency_gate_ms;
    result.memory_passed = auxiliary_ratio <= 1.5;
    result.passed = result.latency_passed && result.memory_passed;
    return result;
}

std::string jsonNumber(double value) {
    std::ostringstream stream;
    stream << std::setprecision(12) << value;
    return stream.str();
}

void writeReport(const std::string& path,
                 const std::vector<BenchResult>& results, double gate) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        std::cerr << "cannot write benchmark report: " << path << '\n';
        std::exit(2);
    }
    out << "{\n";
    out << "  \"uid\": \"5-0051\",\n";
    out << "  \"component\": \"deterministic-lts-cstep\",\n";
    out << "  \"latency_gate_p99_ms\": " << jsonNumber(gate) << ",\n";
    out << "  \"memory_gate_auxiliary_ratio\": 1.5,\n";
    out << "  \"cases\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const BenchResult& r = results[i];
        out << "    {\n";
        out << "      \"n\": " << r.config.n + r.config.duplicate_rows << ",\n";
        out << "      \"base_n\": " << r.config.n << ",\n";
        out << "      \"d\": " << r.config.d << ",\n";
        out << "      \"contamination_percent\": "
            << r.config.contamination_percent << ",\n";
        out << "      \"duplicate_rows\": " << r.config.duplicate_rows << ",\n";
        out << "      \"warmup\": 11,\n";
        out << "      \"repeats\": 101,\n";
        out << "      \"p50_ms\": " << jsonNumber(r.p50_ms) << ",\n";
        out << "      \"p95_ms\": " << jsonNumber(r.p95_ms) << ",\n";
        out << "      \"p99_ms\": " << jsonNumber(r.p99_ms) << ",\n";
        out << "      \"min_ms\": " << jsonNumber(r.min_ms) << ",\n";
        out << "      \"mean_ms\": " << jsonNumber(r.mean_ms) << ",\n";
        out << "      \"max_ms\": " << jsonNumber(r.max_ms) << ",\n";
        out << "      \"design_matrix_bytes\": " << r.design_bytes << ",\n";
        out << "      \"auxiliary_bytes\": " << r.auxiliary_bytes << ",\n";
        out << "      \"auxiliary_to_design_ratio\": "
            << jsonNumber(r.auxiliary_ratio) << ",\n";
        out << "      \"process_max_rss_kib\": " << r.rss_kib << ",\n";
        out << "      \"rss_to_design_ratio\": "
            << jsonNumber(r.rss_to_design_ratio) << ",\n";
        out << "      \"latency_passed\": " << (r.latency_passed ? "true" : "false")
            << ",\n";
        out << "      \"memory_passed\": " << (r.memory_passed ? "true" : "false")
            << ",\n";
        out << "      \"passed\": " << (r.passed ? "true" : "false") << "\n";
        out << "    }" << (i + 1 == results.size() ? "\n" : ",\n");
    }
    out << "  ],\n";
    const bool all_passed = std::all_of(
        results.begin(), results.end(),
        [](const BenchResult& result) { return result.passed; });
    out << "  \"passed\": " << (all_passed ? "true" : "false") << "\n";
    out << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string report_path = "artifacts/benchmark-report.json";
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--json" && i + 1 < argc) {
            report_path = argv[++i];
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "usage: bench_robust [--json artifacts/benchmark-report.json]\n";
            return 0;
        }
    }

    const double gate_ms = 60.0;
    const std::vector<BenchCase> cases = {
        {1024, 4, 40, 0},
        {2048, 6, 40, 0},
        {4096, 8, 40, 0},
        {4096, 8, 40, 256},
    };

    std::vector<BenchResult> results;
    results.reserve(cases.size());
    std::cout << std::left << std::setw(18) << "case"
              << std::right << std::setw(9) << "p50"
              << std::setw(9) << "p95" << std::setw(9) << "p99"
              << std::setw(10) << "mean" << std::setw(12) << "aux/design"
              << std::setw(10) << "RSS KiB" << '\n';
    bool all_passed = true;
    for (const BenchCase& config : cases) {
        BenchResult result = runBenchmark(config, 11, 101, gate_ms);
        results.push_back(result);
        const std::string label =
            std::to_string(config.n + config.duplicate_rows) + "x" +
            std::to_string(config.d);
        std::cout << std::left << std::setw(18) << label
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(9) << result.p50_ms
                  << std::setw(9) << result.p95_ms
                  << std::setw(9) << result.p99_ms
                  << std::setw(10) << result.mean_ms
                  << std::setw(12) << result.auxiliary_ratio
                  << std::setw(10) << result.rss_kib << '\n';
        std::cout << "  gate p99<" << gate_ms << "ms: "
                  << (result.latency_passed ? "PASS" : "FAIL")
                  << "; auxiliary<=1.5x design: "
                  << (result.memory_passed ? "PASS" : "FAIL") << '\n';
        all_passed = all_passed && result.passed;
    }

    writeReport(report_path, results, gate_ms);
    std::cout << "wrote " << report_path << '\n';
    std::cout << (all_passed ? "BENCH_PASS\n" : "BENCH_FAIL\n");
    return all_passed ? 0 : 1;
}
