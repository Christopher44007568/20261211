#include "text_rope/rope.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rope::MemoryInfo;
using rope::Rope;
using rope::Size;
using rope::npos;

struct Options {
    Size block_bytes = 4096;
    Size blocks = 2048;
    Size warmup = 3000;
    Size repeats = 20000;
    double p99_limit_us = 30.0;
    double memory_limit = 1.5;
    std::string json_out;
    bool verify = true;
};

std::atomic<Size> g_checksum{0};

std::uint64_t next_random(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::string make_block(Size index, Size length, std::uint64_t seed) {
    static const char alphabet[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string block;
    block.resize(length);
    std::uint64_t state = seed + index * 0xd6e8feb86659fd93ULL;
    for (Size i = 0; i < length; ++i) {
        block[i] = alphabet[next_random(state) % (sizeof(alphabet) - 1)];
    }
    return block;
}

struct Stats {
    Size samples = 0;
    double min_us = 0.0;
    double p50_us = 0.0;
    double p90_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
};

Stats summarize(std::vector<long long> nanoseconds) {
    std::sort(nanoseconds.begin(), nanoseconds.end());
    Stats stats;
    stats.samples = nanoseconds.size();
    if (nanoseconds.empty()) {
        return stats;
    }

    auto percentile = [&](double fraction) {
        const Size rank = static_cast<Size>(
            std::ceil(fraction * static_cast<double>(nanoseconds.size()))) - 1;
        return static_cast<double>(nanoseconds[std::min(rank,
                                                        nanoseconds.size() - 1)]) /
               1000.0;
    };

    long long sum = std::accumulate(nanoseconds.begin(), nanoseconds.end(), 0LL);
    stats.min_us = static_cast<double>(nanoseconds.front()) / 1000.0;
    stats.p50_us = percentile(0.50);
    stats.p90_us = percentile(0.90);
    stats.p99_us = percentile(0.99);
    stats.max_us = static_cast<double>(nanoseconds.back()) / 1000.0;
    stats.mean_us = static_cast<double>(sum) /
                    static_cast<double>(nanoseconds.size()) / 1000.0;
    return stats;
}

template <class Operation>
Stats time_operation(Size warmup, Size repeats, Operation operation) {
    for (Size i = 0; i < warmup; ++i) {
        operation(i);
    }

    std::vector<long long> samples;
    samples.reserve(repeats);
    for (Size i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        operation(i);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start)
                .count());
    }
    return summarize(std::move(samples));
}

Size read_rss_kb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream input(line);
            std::string label;
            Size value = 0;
            std::string unit;
            input >> label >> value >> unit;
            return value;
        }
    }
    return 0;
}

void print_stats(const std::string& name, const Stats& stats) {
    std::cout << std::fixed << std::setprecision(3)
              << "  " << name << ": n=" << stats.samples
              << " p50=" << stats.p50_us << " us"
              << " p90=" << stats.p90_us << " us"
              << " p99=" << stats.p99_us << " us"
              << " max=" << stats.max_us << " us"
              << " mean=" << stats.mean_us << " us\n";
}

std::string json_number(double value) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(6) << value;
    return output.str();
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program
              << " [--block-bytes N] [--blocks N] [--warmup N] [--repeats N]"
              << " [--p99-limit-us X] [--memory-limit X] [--json-out PATH]"
              << " [--no-verify]\n";
}

bool parse_size(const std::string& text, Size& value) {
    try {
        size_t consumed = 0;
        unsigned long long parsed = std::stoull(text, &consumed, 10);
        if (consumed != text.size()) {
            return false;
        }
        value = static_cast<Size>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double(const std::string& text, double& value) {
    try {
        size_t consumed = 0;
        double parsed = std::stod(text, &consumed);
        if (consumed != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << '\n';
                std::exit(2);
            }
            return argv[++i];
        };

        if (argument == "--help" || argument == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (argument == "--block-bytes") {
            if (!parse_size(need_value(argument), options.block_bytes)) {
                std::cerr << "Invalid --block-bytes\n";
                return 2;
            }
        } else if (argument == "--blocks") {
            if (!parse_size(need_value(argument), options.blocks)) {
                std::cerr << "Invalid --blocks\n";
                return 2;
            }
        } else if (argument == "--warmup") {
            if (!parse_size(need_value(argument), options.warmup)) {
                std::cerr << "Invalid --warmup\n";
                return 2;
            }
        } else if (argument == "--repeats") {
            if (!parse_size(need_value(argument), options.repeats)) {
                std::cerr << "Invalid --repeats\n";
                return 2;
            }
        } else if (argument == "--p99-limit-us") {
            if (!parse_double(need_value(argument), options.p99_limit_us)) {
                std::cerr << "Invalid --p99-limit-us\n";
                return 2;
            }
        } else if (argument == "--memory-limit") {
            if (!parse_double(need_value(argument), options.memory_limit)) {
                std::cerr << "Invalid --memory-limit\n";
                return 2;
            }
        } else if (argument == "--json-out") {
            options.json_out = need_value(argument);
        } else if (argument == "--no-verify") {
            options.verify = false;
        } else {
            std::cerr << "Unknown argument: " << argument << '\n';
            print_usage(argv[0]);
            return 2;
        }
    }

    if (options.block_bytes == 0 || options.blocks == 0 ||
        options.repeats == 0) {
        std::cerr << "Block size, block count and repeats must be positive\n";
        return 2;
    }

    std::cout << "Building rope workload: " << options.blocks
              << " blocks x " << options.block_bytes << " bytes\n";
    std::vector<Size> boundaries;
    boundaries.reserve(options.blocks + 1);
    boundaries.push_back(0);
    Size input_bytes = 0;
    std::string expected;
    expected.reserve(options.block_bytes * options.blocks);

    Rope base;
    std::uint64_t seed = 0x51a7e5c0ffeeULL;
    for (Size i = 0; i < options.blocks; ++i) {
        std::string block = make_block(i, options.block_bytes, seed);
        input_bytes += block.size();
        expected += block;
        base = base + Rope::from_owned(std::move(block));
        boundaries.push_back(input_bytes);
    }

    const Size total = base.size();
    if (total != input_bytes || expected.size() != input_bytes) {
        std::cerr << "Workload construction length mismatch\n";
        return 1;
    }

    bool correctness_pass = true;
    if (options.verify) {
        if (base.to_string() != expected) {
            std::cerr << "Full rope verification failed\n";
            correctness_pass = false;
        }

        std::mt19937_64 rng(0x123456789abcdef0ULL);
        for (Size i = 0; i < 512; ++i) {
            Size offset = rng() % total;
            Size length = 1 + rng() % (total - offset);
            Rope slice = base.slice(offset, length);
            if (slice.to_string() != expected.substr(offset, length)) {
                std::cerr << "Benchmark verification slice failed at "
                          << offset << '+' << length << '\n';
                correctness_pass = false;
                break;
            }
        }
    }

    const Size half = total / 2;
    Rope left_half = base.slice(0, half);
    Rope right_half = base.slice(half, npos);
    if (options.verify &&
        (left_half.to_string() != expected.substr(0, half) ||
         right_half.to_string() != expected.substr(half))) {
        std::cerr << "Half split verification failed\n";
        correctness_pass = false;
    }
    Rope restored = concat(left_half, right_half);
    if (options.verify && restored.to_string() != expected) {
        std::cerr << "Half concat verification failed\n";
        correctness_pass = false;
    }

    const std::string small_text = "CONCAT-SMALL-BLOCK-0123456789";
    Rope small_block(small_text);

    std::cout << "Measuring concat large-rope + small leaf\n";
    Stats concat_append = time_operation(
        options.warmup, options.repeats, [&](Size) {
            Rope result = concat(base, small_block);
            g_checksum.fetch_add(result.size() +
                                 static_cast<unsigned char>(result[0]),
                                 std::memory_order_relaxed);
        });
    print_stats("concat_append", concat_append);

    std::cout << "Measuring concat two large balanced halves\n";
    Stats concat_halves = time_operation(
        options.warmup, options.repeats, [&](Size) {
            Rope result = concat(left_half, right_half);
            g_checksum.fetch_add(result.size(),
                                 std::memory_order_relaxed);
        });
    print_stats("concat_halves", concat_halves);

    std::uint64_t slice_state = 0xabcdef1234567890ULL;
    std::cout << "Measuring random ranges and boundary ranges\n";
    Stats slice_random = time_operation(
        options.warmup, options.repeats, [&](Size iteration) {
            Size offset;
            Size length;
            if (iteration % 5 == 0) {
                Size boundary_index =
                    next_random(slice_state) % options.blocks;
                offset = boundaries[boundary_index];
                length = boundaries[boundary_index + 1] - offset;
            } else {
                offset = next_random(slice_state) % total;
                length = 1 + next_random(slice_state) % (total - offset);
            }
            Rope sliced = base.slice(offset, length);
            g_checksum.fetch_add(
                sliced.size() +
                    (sliced.empty() ? 0U
                                    : static_cast<unsigned char>(sliced[0])),
                std::memory_order_relaxed);
        });
    print_stats("slice_random", slice_random);

    std::cout << "Measuring empty slices\n";
    Stats slice_empty = time_operation(
        options.warmup / 2 + 100, options.repeats, [&](Size iteration) {
            Size offset = boundaries[iteration % boundaries.size()];
            Rope sliced = base.slice(offset, 0);
            g_checksum.fetch_add(sliced.size(), std::memory_order_relaxed);
        });
    print_stats("slice_empty", slice_empty);

    MemoryInfo memory = base.memory_info();
    const double memory_ratio =
        static_cast<double>(memory.allocated_bytes()) /
        static_cast<double>(input_bytes);
    const Size rss_kb = read_rss_kb();

    const bool concat_p99_pass =
        concat_append.p99_us < options.p99_limit_us &&
        concat_halves.p99_us < options.p99_limit_us;
    const bool slice_p99_pass =
        slice_random.p99_us < options.p99_limit_us &&
        slice_empty.p99_us < options.p99_limit_us;
    const bool memory_pass = memory_ratio < options.memory_limit;
    const bool performance_pass = concat_p99_pass && slice_p99_pass;
    const bool gate_pass =
        correctness_pass && performance_pass && memory_pass;

    std::cout << std::fixed << std::setprecision(4)
              << "Memory rope_allocated=" << memory.allocated_bytes()
              << " bytes input_text=" << input_bytes
              << " ratio=" << memory_ratio << " limit="
              << options.memory_limit << " pass=" << (memory_pass ? "true" : "false")
              << " rss=" << rss_kb << " KiB\n";
    std::cout << "Gate concat_p99=" << (concat_p99_pass ? "PASS" : "FAIL")
              << " slice_p99=" << (slice_p99_pass ? "PASS" : "FAIL")
              << " correctness=" << (correctness_pass ? "PASS" : "FAIL")
              << " memory=" << (memory_pass ? "PASS" : "FAIL") << '\n';
    std::cout << "Checksum sink=" << g_checksum.load() << '\n';

    if (!options.json_out.empty()) {
        std::ofstream output(options.json_out);
        if (!output) {
            std::cerr << "Cannot write JSON report: " << options.json_out << '\n';
            return 2;
        }
        output << "{\n";
        output << "  \"component\": \"text_rope\",\n";
        output << "  \"cxx_standard\": 17,\n";
        output << "  \"compiler\": \"" <<
#ifdef __clang__
                  "clang " __clang_version__
#elif defined(__GNUC__)
                  "g++ " << __GNUC__ << '.' << __GNUC_MINOR__ << '.'
                  << __GNUC_PATCHLEVEL__
#else
                  "unknown"
#endif
               << "\",\n";
        output << "  \"workload\": {\"block_bytes\": " << options.block_bytes
               << ", \"blocks\": " << options.blocks
               << ", \"text_bytes\": " << input_bytes << "},\n";
        output << "  \"timing_us\": {\n";
        auto write_stats = [&](const char* name, const Stats& stats,
                               bool trailing_comma) {
            output << "    \"" << name << "\": {"
                   << "\"samples\": " << stats.samples
                   << ", \"min\": " << json_number(stats.min_us)
                   << ", \"p50\": " << json_number(stats.p50_us)
                   << ", \"p90\": " << json_number(stats.p90_us)
                   << ", \"p99\": " << json_number(stats.p99_us)
                   << ", \"max\": " << json_number(stats.max_us)
                   << ", \"mean\": " << json_number(stats.mean_us) << "}";
            if (trailing_comma) {
                output << ',';
            }
            output << '\n';
        };
        write_stats("concat_append", concat_append, true);
        write_stats("concat_halves", concat_halves, true);
        write_stats("slice_random", slice_random, true);
        write_stats("slice_empty", slice_empty, false);
        output << "  },\n";
        output << "  \"limits\": {\"p99_us\": "
               << json_number(options.p99_limit_us)
               << ", \"memory_ratio\": " << json_number(options.memory_limit)
               << "},\n";
        output << "  \"gates\": {"
               << "\"correctness_pass\": " << (correctness_pass ? "true" : "false")
               << ", \"concat_p99_pass\": " << (concat_p99_pass ? "true" : "false")
               << ", \"slice_p99_pass\": " << (slice_p99_pass ? "true" : "false")
               << ", \"memory_pass\": " << (memory_pass ? "true" : "false")
               << ", \"all_pass\": " << (gate_pass ? "true" : "false") << "},\n";
        output << "  \"memory\": {"
               << "\"logical_bytes\": " << memory.logical_bytes
               << ", \"allocated_bytes\": " << memory.allocated_bytes()
               << ", \"node_allocation_bytes\": " << memory.node_allocation_bytes
               << ", \"text_allocation_bytes\": " << memory.text_allocation_bytes
               << ", \"text_capacity_bytes\": " << memory.text_capacity_bytes
               << ", \"unique_nodes\": " << memory.unique_nodes
               << ", \"unique_leaf_nodes\": " << memory.unique_leaf_nodes
               << ", \"unique_internal_nodes\": " << memory.unique_internal_nodes
               << ", \"reachable_node_references\": "
               << memory.reachable_node_references
               << ", \"leaf_references\": " << memory.leaf_references
               << ", \"input_text_bytes\": " << input_bytes
               << ", \"ratio\": " << json_number(memory_ratio)
               << ", \"rss_kb\": " << rss_kb << "}\n";
        output << "}\n";
    }

    return gate_pass ? 0 : 1;
}
