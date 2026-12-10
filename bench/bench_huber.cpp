// Deterministic in-process throughput benchmark for the Huber C ABI.

#include "huber.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

uint64_t splitmix64(uint64_t &state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform01(uint64_t &state) {
    return static_cast<double>(splitmix64(state) >> 11) /
           9007199254740992.0;
}

void generate_data(int64_t records, std::vector<double> &values,
                   std::vector<double> &weights) {
    values.resize(static_cast<size_t>(records));
    weights.resize(static_cast<size_t>(records));
    uint64_t state = 20261211ULL;

    for (int64_t i = 0; i < records; ++i) {
        const double u = std::max(1.0e-12, uniform01(state));
        const double v = uniform01(state);
        const double normal =
            std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * kPi * v);
        const int pattern = static_cast<int>(i % 20);

        double value;
        if (pattern < 14) {
            value = normal;
        } else if (pattern < 17) {
            // Repeated rounded central values exercise tie/MAD-zero paths.
            value = std::round(normal * 4.0) / 4.0;
        } else if (pattern == 17) {
            value = 100.0 + static_cast<double>(i % 17);
        } else if (pattern == 18) {
            value = -80.0 - static_cast<double>(i % 13);
        } else {
            value = 500.0 * (uniform01(state) - 0.5);
        }
        values[static_cast<size_t>(i)] = value;

        double weight = 1.0;
        if (i % 5 == 0) {
            weight = 0.5;
        } else if (i % 7 == 0) {
            weight = 3.0;
        } else if (i % 11 == 0) {
            weight = 10.0;
        }
        weights[static_cast<size_t>(i)] = weight;
    }
}

struct Arguments {
    int64_t records = 2'000'000;
    int32_t shards = 8;
    int32_t repeats = 7;
    bool strict = false;
};

Arguments parse_arguments(int argc, char **argv) {
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        auto next_value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << option << '\n';
                std::exit(2);
            }
            return argv[++i];
        };
        if (option == "--records") {
            args.records = std::stoll(next_value());
        } else if (option == "--shards") {
            args.shards = static_cast<int32_t>(std::stoi(next_value()));
        } else if (option == "--repeats") {
            args.repeats = static_cast<int32_t>(std::stoi(next_value()));
        } else if (option == "--strict") {
            args.strict = true;
        } else if (option == "--help" || option == "-h") {
            std::cout << "usage: huber_bench [--records N] [--shards S] "
                         "[--repeats R] [--strict]\n";
            std::exit(0);
        } else {
            std::cerr << "unknown argument: " << option << '\n';
            std::exit(2);
        }
    }
    if (args.records <= 0 || args.shards <= 0 || args.repeats <= 0) {
        std::cerr << "records, shards and repeats must be positive\n";
        std::exit(2);
    }
    return args;
}

}  // namespace

int main(int argc, char **argv) {
    const Arguments args = parse_arguments(argc, argv);
    std::vector<double> values;
    std::vector<double> weights;
    generate_data(args.records, values, weights);

    std::vector<const double *> value_pointers(args.shards);
    std::vector<const double *> weight_pointers(args.shards);
    std::vector<int64_t> counts(args.shards);

    const int64_t base = args.records / args.shards;
    int64_t offset = 0;
    for (int32_t shard = 0; shard < args.shards; ++shard) {
        counts[shard] = base + (shard < args.records % args.shards ? 1 : 0);
        value_pointers[shard] = values.data() + offset;
        weight_pointers[shard] = weights.data() + offset;
        offset += counts[shard];
    }

    HuberOptions options;
    huber_options_default(&options);
    HuberResult result;

    auto run_once = [&]() {
        const double start = now_seconds();
        const int status = huber_fit_shards(
            value_pointers.data(), weight_pointers.data(), counts.data(),
            args.shards, &options, &result);
        const double elapsed = now_seconds() - start;
        if (status != HUBER_OK) {
            std::cerr << "fit failed: " << result.message << '\n';
            std::exit(1);
        }
        return elapsed;
    };

    run_once();  // warmup and code/cache initialization

    std::vector<double> rates;
    rates.reserve(args.repeats);
    volatile double checksum = 0.0;
    for (int repeat = 0; repeat < args.repeats; ++repeat) {
        const double elapsed = run_once();
        const double rate = static_cast<double>(args.records) / elapsed;
        rates.push_back(rate);
        checksum += result.location + result.scale + result.objective_mean;
        std::cout << "{\"repeat\":" << repeat
                  << ",\"seconds\":" << std::setprecision(12) << elapsed
                  << ",\"records_per_second\":" << std::setprecision(12) << rate
                  << ",\"location\":" << result.location
                  << ",\"scale\":" << result.scale << "}\n";
    }

    std::sort(rates.begin(), rates.end());
    const double median_rate = rates[rates.size() / 2];
    const bool passed = median_rate >= 2'000'000.0;
    std::cout << "{\"records\":" << args.records
              << ",\"shards\":" << args.shards
              << ",\"repeats\":" << args.repeats
              << ",\"median_records_per_second\":" << std::setprecision(12)
              << median_rate
              << ",\"gate_records_per_second\":2000000"
              << ",\"passed\":" << (passed ? "true" : "false")
              << ",\"checksum\":" << checksum << "}\n";
    return args.strict && !passed ? 3 : 0;
}
