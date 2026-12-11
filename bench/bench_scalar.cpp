#include "scalar_batch.h"

#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

std::uint64_t next_random(std::uint64_t state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double random_unit(std::uint64_t& state) {
    state = next_random(state);
    constexpr double scale = 1.0 / static_cast<double>(1ULL << 53);
    return -1.0 + 2.0 * static_cast<double>(state >> 11) * scale;
}

struct Options {
    std::size_t points = 2'000'000;
    std::size_t degree = 16;
    int iterations = 7;
    std::string output;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto next_value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << argument << '\n';
                std::exit(2);
            }
            return argv[++i];
        };
        if (argument == "--points") {
            options.points = static_cast<std::size_t>(std::stoull(next_value()));
        } else if (argument == "--degree") {
            options.degree = static_cast<std::size_t>(std::stoull(next_value()));
        } else if (argument == "--iterations") {
            options.iterations = std::stoi(next_value());
        } else if (argument == "--output") {
            options.output = next_value();
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "usage: bench_scalar [--points N] [--degree D] "
                         "[--iterations K] [--output FILE]\n";
            std::exit(0);
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            std::exit(2);
        }
    }
    return options;
}

std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size() + 8);
    for (char ch : value) {
        if (ch == '"' || ch == '\\') {
            escaped.push_back('\\');
            escaped.push_back(ch);
        } else if (ch == '\n') {
            escaped.push_back('\\');
            escaped.push_back('n');
        } else {
            escaped.push_back(ch);
        }
    }
    return escaped;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    if (options.points == 0 || options.iterations < 1) {
        std::cerr << "points must be positive and iterations >= 1\n";
        return 2;
    }

    std::uint64_t random_state = 50059ULL;
    std::vector<double> coefficients(options.degree + 1);
    for (double& coefficient : coefficients) {
        coefficient = 0.2 * random_unit(random_state);
    }
    std::vector<double> points(options.points);
    for (double& point : points) {
        point = random_unit(random_state);
    }
    std::vector<double> outputs(options.points);

    auto run_once = [&]() {
        const auto result = scalar_batch::evaluate_polynomial_f64(
            coefficients.data(), coefficients.size(),
            scalar_batch::CoefficientOrder::AscendingPower, points.data(),
            points.size(), outputs.data(), nullptr);
        if (result != scalar_batch::Result::Ok) {
            std::cerr << "evaluation returned invalid argument\n";
            std::exit(1);
        }
    };

    run_once();
    std::vector<double> seconds;
    seconds.reserve(static_cast<std::size_t>(options.iterations));
    for (int iteration = 0; iteration < options.iterations; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        run_once();
        const auto finish = std::chrono::steady_clock::now();
        seconds.push_back(
            std::chrono::duration<double>(finish - start).count());
    }

    double checksum = 0.0;
    const std::size_t stride = std::max<std::size_t>(1, options.points / 1000);
    for (std::size_t i = 0; i < options.points; i += stride) {
        checksum += outputs[i];
    }

    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    const std::size_t io_bytes =
        (coefficients.size() + points.size() + outputs.size()) * sizeof(double);
    const std::size_t peak_rss_bytes =
        static_cast<std::size_t>(usage.ru_maxrss) * 1024ULL;
    const std::size_t auxiliary_bytes =
        peak_rss_bytes > io_bytes ? peak_rss_bytes - io_bytes : 0;
    const double auxiliary_ratio =
        static_cast<double>(auxiliary_bytes) / static_cast<double>(io_bytes);

    double best = seconds.front();
    double median = seconds.front();
    std::vector<double> sorted = seconds;
    std::sort(sorted.begin(), sorted.end());
    best = sorted.front();
    median = sorted[sorted.size() / 2];

    std::ostringstream report;
    report << "{\n"
           << "  \"uid\": \"5-0059\",\n"
           << "  \"benchmark\": \"native_cpp_scalar_batch\",\n"
           << "  \"workload\": {\n"
           << "    \"points\": " << options.points << ",\n"
           << "    \"degree\": " << options.degree << ",\n"
           << "    \"coefficient_count\": " << coefficients.size() << ",\n"
           << "    \"iterations\": " << options.iterations << "\n"
           << "  },\n"
           << "  \"timing_seconds\": {\n"
           << "    \"best\": " << best << ",\n"
           << "    \"median\": " << median << ",\n"
           << "    \"runs\": [";
    for (std::size_t i = 0; i < seconds.size(); ++i) {
        if (i) report << ", ";
        report << seconds[i];
    }
    report << "]\n  },\n"
           << "  \"throughput_points_per_second\": {\n"
           << "    \"best\": "
           << static_cast<double>(options.points) / best << ",\n"
           << "    \"median\": "
           << static_cast<double>(options.points) / median << "\n"
           << "  },\n"
           << "  \"memory\": {\n"
           << "    \"input_output_bytes\": " << io_bytes << ",\n"
           << "    \"peak_rss_kib\": " << usage.ru_maxrss << ",\n"
           << "    \"auxiliary_bytes_above_input_output\": "
           << auxiliary_bytes << ",\n"
           << "    \"auxiliary_ratio_against_input_output\": "
           << auxiliary_ratio << "\n"
           << "  },\n"
           << "  \"checksum_sample\": " << checksum << ",\n"
           << "  \"output\": \"" << json_escape(options.output) << "\"\n"
           << "}\n";

    const std::string text = report.str();
    if (!options.output.empty()) {
        std::ofstream out(options.output);
        if (!out) {
            std::cerr << "cannot write " << options.output << '\n';
            return 2;
        }
        out << text;
    }
    std::cout << text;
    std::cout << "native median " << median * 1000.0 << " ms, "
              << static_cast<double>(options.points) / median
              << " points/s, auxiliary ratio "
              << auxiliary_ratio << '\n';
    return 0;
}
