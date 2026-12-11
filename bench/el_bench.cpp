#include "el/empirical_likelihood.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

struct BenchConfig {
    int samples = 300;
    int n = 2000;
    int warmup = 20;
    std::string json_path;
};

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig config;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << '\n';
                std::exit(2);
            }
            return argv[++i];
        };
        if (argument == "--samples") {
            config.samples = std::stoi(require_value(argument));
        } else if (argument == "--n") {
            config.n = std::stoi(require_value(argument));
        } else if (argument == "--warmup") {
            config.warmup = std::stoi(require_value(argument));
        } else if (argument == "--json") {
            config.json_path = require_value(argument);
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "usage: el_bench [--samples N] [--n N] [--warmup N] "
                         "[--json PATH]\n";
            std::exit(0);
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            std::exit(2);
        }
    }
    if (config.samples <= 0 || config.n <= 0 || config.warmup < 0) {
        std::cerr << "benchmark dimensions must be positive\n";
        std::exit(2);
    }
    return config;
}

double percentile(std::vector<double> values, double probability) {
    std::sort(values.begin(), values.end());
    const std::size_t index = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::ceil(probability * values.size())) - 1);
    return values[index];
}

std::string json_number(double value) {
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

long long read_vm_hwm_kb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            const std::size_t first_digit = line.find_first_of("0123456789");
            if (first_digit != std::string::npos) {
                return std::stoll(line.substr(first_digit));
            }
        }
    }
    return -1;
}

} // namespace

int main(int argc, char** argv) {
    const BenchConfig config = parse_args(argc, argv);

    std::mt19937_64 rng(20261211U);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(-8.0, 8.0);
    std::uniform_real_distribution<double> weight_distribution(0.25, 4.0);

    std::vector<double> values(config.n);
    std::vector<double> weights(config.n);
    el::Options options;
    options.endpoint_tolerance = 1.0e-15;

    volatile double checksum = 0.0;

    auto generate_case = [&](int case_index) {
        const int kind = case_index % 5;
        for (int i = 0; i < config.n; ++i) {
            if (kind == 0) {
                values[i] = normal(rng);
            } else if (kind == 1) {
                values[i] = uniform(rng);
            } else if (kind == 2) {
                values[i] = std::exponential_distribution<double>(1.2)(rng);
            } else if (kind == 3) {
                values[i] = normal(rng) * 100.0;
            } else {
                values[i] = (rng() % 5 == 0) ? 1.0e8 * uniform(rng)
                                             : uniform(rng);
            }
            weights[i] = (rng() % 11 == 0) ? 0.0 : weight_distribution(rng);
        }
    };

    for (int warmup = 0; warmup < config.warmup; ++warmup) {
        generate_case(warmup);
        const el::Result result = el::estimate(values, &weights, nullptr, options);
        if (!result.converged) {
            std::cerr << "warmup case failed: " << result.message << '\n';
            return 1;
        }
        checksum += result.lower + result.upper;
    }

    std::vector<double> latency_ms;
    latency_ms.reserve(config.samples);

    for (int sample = 0; sample < config.samples; ++sample) {
        generate_case(config.warmup + sample);
        const auto start = std::chrono::steady_clock::now();
        const el::Result result = el::estimate(values, &weights, nullptr, options);
        const auto finish = std::chrono::steady_clock::now();
        if (!result.converged) {
            std::cerr << "benchmark case failed: " << result.message << '\n';
            return 1;
        }
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(finish - start).count();
        latency_ms.push_back(elapsed_ms);
        checksum += result.lower + result.upper;
    }

    const double p50 = percentile(latency_ms, 0.50);
    const double p95 = percentile(latency_ms, 0.95);
    const double p99 = percentile(latency_ms, 0.99);
    const double minimum = percentile(latency_ms, 0.0);
    const double maximum = percentile(latency_ms, 1.0);

    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    const double peak_rss_kb = static_cast<double>(usage.ru_maxrss);
    const long long vm_hwm_kb = read_vm_hwm_kb();
    const std::size_t input_state_bytes =
        static_cast<std::size_t>(config.n) * sizeof(double) * 2;
    const double measured_peak_kb =
        vm_hwm_kb > 0 ? static_cast<double>(vm_hwm_kb) : peak_rss_kb;
    const std::string memory_source =
        vm_hwm_kb > 0 ? std::string("VmHWM") : std::string("ru_maxrss");
    const double memory_ratio =
        (measured_peak_kb * 1024.0) / static_cast<double>(input_state_bytes);
    const bool passed = p95 < 80.0;

    std::cout << "samples=" << config.samples << " n=" << config.n
              << " p50_ms=" << p50 << " p95_ms=" << p95
              << " p99_ms=" << p99 << " min_ms=" << minimum
              << " max_ms=" << maximum << " peak_rss_kb="
              << usage.ru_maxrss << " input_state_bytes="
              << input_state_bytes << " rss_input_ratio=" << memory_ratio
              << " gate_p95_ms=80 passed=" << (passed ? "true" : "false")
              << '\n';

    if (!config.json_path.empty()) {
        std::filesystem::path path(config.json_path);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream output(path, std::ios::trunc);
        if (!output) {
            std::cerr << "cannot write " << config.json_path << '\n';
            return 2;
        }
        output << "{\n"
               << "  \"task\": \"uid5-0064-empirical-likelihood-interval\",\n"
               << "  \"samples\": " << config.samples << ",\n"
               << "  \"n\": " << config.n << ",\n"
               << "  \"warmup\": " << config.warmup << ",\n"
               << "  \"latency_ms\": {\n"
               << "    \"p50\": " << json_number(p50) << ",\n"
               << "    \"p95\": " << json_number(p95) << ",\n"
               << "    \"p99\": " << json_number(p99) << ",\n"
               << "    \"min\": " << json_number(minimum) << ",\n"
               << "    \"max\": " << json_number(maximum) << "\n"
               << "  },\n"
               << "  \"gate_p95_ms\": 80.0,\n"
               << "  \"passed\": " << (passed ? "true" : "false") << ",\n"
               << "  \"peak_rss_kb\": " << usage.ru_maxrss << ",\n"
               << "  \"vm_hwm_kb\": " << vm_hwm_kb << ",\n"
               << "  \"memory_peak_kb\": " << json_number(measured_peak_kb) << ",\n"
               << "  \"memory_measurement_source\": \"" << memory_source << "\",\n"
               << "  \"input_state_bytes_per_case\": " << input_state_bytes
               << ",\n"
               << "  \"rss_to_input_state_ratio\": " << json_number(memory_ratio)
               << ",\n"
               << "  \"checksum\": " << json_number(static_cast<double>(checksum))
               << "\n}\n";
    }

    return passed ? 0 : 1;
}
