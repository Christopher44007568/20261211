#include "swq/stable_weight_queue.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using NumericQueue = swq::StableWeightQueue<std::uint64_t, std::int64_t, std::uint64_t>;
using Payload128 = std::array<std::uint64_t, 16>;
using Queue128 = swq::StableWeightQueue<std::uint64_t, std::int64_t, Payload128>;
using Payload256 = std::array<std::uint64_t, 32>;
using Queue256 = swq::StableWeightQueue<std::uint64_t, std::int64_t, Payload256>;

constexpr std::uint64_t kThroughputOperations = 5'000'000;
constexpr std::uint64_t kP99LimitNs = 8'000;
constexpr double kThroughputLimit = 5'000'000.0;
constexpr double kMemoryLimitRatio = 1.3;

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::int64_t random_weight(std::uint64_t seed) {
    return static_cast<std::int64_t>(splitmix64(seed) % 200001ULL) - 100000;
}

inline std::uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
           static_cast<std::uint64_t>(ts.tv_nsec);
}

struct Stats {
    std::size_t samples = 0;
    std::uint64_t p50 = 0;
    std::uint64_t p95 = 0;
    std::uint64_t p99 = 0;
    std::uint64_t p999 = 0;
    std::uint64_t max = 0;
    double mean_ns = 0.0;
};

Stats summarize(std::vector<std::uint64_t> samples) {
    std::sort(samples.begin(), samples.end());
    Stats result;
    result.samples = samples.size();
    if (samples.empty()) {
        return result;
    }
    auto percentile = [&](double fraction) -> std::uint64_t {
        const std::size_t index =
            std::min(samples.size() - 1,
                     static_cast<std::size_t>(fraction * static_cast<double>(samples.size())));
        return samples[index];
    };
    result.p50 = percentile(0.50);
    result.p95 = percentile(0.95);
    result.p99 = percentile(0.99);
    result.p999 = percentile(0.999);
    result.max = samples.back();
    long double sum = 0.0L;
    for (std::uint64_t value : samples) {
        sum += static_cast<long double>(value);
    }
    result.mean_ns =
        static_cast<double>(sum / static_cast<long double>(samples.size()));
    return result;
}

template <class Operation>
std::vector<std::uint64_t> collect_latencies(std::size_t count, Operation operation) {
    std::vector<std::uint64_t> samples;
    samples.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t start = now_ns();
        operation(i);
        const std::uint64_t end = now_ns();
        samples.push_back(end - start);
    }
    return samples;
}

std::string number(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << value;
    return out.str();
}

void print_stats(const std::string& name, const Stats& stats) {
    std::cout << "  " << std::left << std::setw(18) << name
              << " n=" << std::right << std::setw(7) << stats.samples
              << " p50=" << std::setw(6) << stats.p50
              << " p95=" << std::setw(6) << stats.p95
              << " p99=" << std::setw(6) << stats.p99
              << " p999=" << std::setw(7) << stats.p999
              << " max=" << std::setw(8) << stats.max << " ns\n";
}

struct ThroughputTrial {
    double seconds = 0.0;
    double ops_per_second = 0.0;
    double insert_seconds = 0.0;
    double update_seconds = 0.0;
    double pop_seconds = 0.0;
};

ThroughputTrial run_throughput_trial(std::uint64_t salt) {
    constexpr std::size_t kElements = 1'000'000;
    NumericQueue queue;
    queue.reserve(kElements);
    std::uint64_t sink = 0;

    const std::uint64_t total_start = now_ns();
    std::uint64_t phase_start = now_ns();
    for (std::uint64_t key = 1; key <= kElements; ++key) {
        queue.insert(key, random_weight(key ^ salt), splitmix64(key ^ salt ^ 0x1234ULL));
    }
    const double insert_seconds =
        static_cast<double>(now_ns() - phase_start) / 1'000'000'000.0;

    phase_start = now_ns();
    for (std::uint64_t i = 0; i < 3'000'000; ++i) {
        const std::uint64_t key = 1 + splitmix64(i ^ salt ^ 0x5151ULL) % kElements;
        queue.update_weight(key, random_weight(i ^ salt ^ 0x9999ULL));
        sink += key;
    }
    const double update_seconds =
        static_cast<double>(now_ns() - phase_start) / 1'000'000'000.0;

    phase_start = now_ns();
    NumericQueue::Record record;
    for (std::uint64_t i = 0; i < kElements; ++i) {
        if (!queue.pop_one(record)) {
            std::cerr << "throughput pop unexpectedly empty at " << i << '\n';
            std::exit(2);
        }
        sink += record.key ^ static_cast<std::uint64_t>(record.weight) ^ record.payload;
    }
    const double pop_seconds =
        static_cast<double>(now_ns() - phase_start) / 1'000'000'000.0;

    const double seconds =
        static_cast<double>(now_ns() - total_start) / 1'000'000'000.0;
    std::cout << "throughput trial salt=" << salt << " total=" << number(seconds)
              << "s rate=" << static_cast<std::uint64_t>(kThroughputOperations / seconds)
              << " ops/s phases insert=" << number(insert_seconds)
              << " update=" << number(update_seconds) << " pop=" << number(pop_seconds)
              << " sink=" << sink << '\n';
    return {seconds, kThroughputOperations / seconds, insert_seconds, update_seconds,
            pop_seconds};
}

struct LatencyReport {
    Stats insert;
    Stats update;
    Stats pop_one;
    Stats batch16;
    Stats empty_pop;
    std::uint64_t worst_p99_ns = 0;
};

LatencyReport run_latency_report() {
    constexpr std::size_t kLatencyCount = 200'000;
    std::uint64_t sink = 0;

    NumericQueue insert_queue;
    insert_queue.reserve(20'000 + kLatencyCount);
    for (std::uint64_t i = 0; i < 20'000; ++i) {
        insert_queue.insert(10'000'000ULL + i, static_cast<std::int64_t>(i % 1000) - 500, i);
    }
    Stats insert_stats = summarize(collect_latencies(kLatencyCount, [&](std::size_t i) {
        const std::uint64_t key = 20'000'000ULL + i;
        insert_queue.insert(key, random_weight(static_cast<std::uint64_t>(i) ^ 0x1111ULL),
                            static_cast<std::uint64_t>(i));
    }));

    constexpr std::size_t kElements = 1'000'000;
    NumericQueue update_queue;
    update_queue.reserve(kElements);
    for (std::uint64_t key = 1; key <= kElements; ++key) {
        update_queue.insert(key, random_weight(key ^ 0x2222ULL), key);
    }
    for (std::uint64_t i = 0; i < 100'000; ++i) {
        const std::uint64_t key = 1 + splitmix64(i ^ 0x3333ULL) % kElements;
        update_queue.update_weight(key, random_weight(i ^ 0x4444ULL));
    }
    Stats update_stats = summarize(collect_latencies(500'000, [&](std::size_t i) {
        const std::uint64_t key = 1 + splitmix64(static_cast<std::uint64_t>(i) ^ 0x5555ULL) %
                                                        kElements;
        update_queue.update_weight(key,
                                   random_weight(static_cast<std::uint64_t>(i) ^ 0x6666ULL));
        sink += key;
    }));

    NumericQueue pop_queue;
    pop_queue.reserve(kElements);
    for (std::uint64_t key = 1; key <= kElements; ++key) {
        pop_queue.insert(key, random_weight(key ^ 0x7777ULL), key);
    }
    NumericQueue::Record pop_record;
    for (std::size_t i = 0; i < 100'000; ++i) {
        pop_queue.pop_one(pop_record);
    }
    Stats pop_stats = summarize(collect_latencies(500'000, [&](std::size_t) {
        if (!pop_queue.pop_one(pop_record)) {
            std::cerr << "latency pop queue empty\n";
            std::exit(3);
        }
        sink += pop_record.key;
    }));

    constexpr std::size_t kBatchElements = 200'000;
    NumericQueue batch_queue;
    batch_queue.reserve(kBatchElements);
    for (std::uint64_t key = 1; key <= kBatchElements; ++key) {
        batch_queue.insert(key, random_weight(key ^ 0x8888ULL), key);
    }
    NumericQueue::Record batch[16];
    for (std::size_t call = 0; call < 1'000; ++call) {
        batch_queue.pop_batch(batch, 16);
    }
    Stats batch_stats = summarize(collect_latencies(10'000, [&](std::size_t) {
        const std::size_t removed = batch_queue.pop_batch(batch, 16);
        if (removed != 16) {
            std::cerr << "batch latency short read " << removed << '\n';
            std::exit(4);
        }
        sink += batch[0].key;
    }));

    NumericQueue empty_queue;
    NumericQueue::Record empty_record[1];
    Stats empty_stats = summarize(collect_latencies(100'000, [&](std::size_t) {
        if (empty_queue.pop_batch(empty_record, 1) != 0) {
            std::exit(5);
        }
    }));

    LatencyReport report{insert_stats, update_stats, pop_stats, batch_stats, empty_stats, 0};
    report.worst_p99_ns = std::max({insert_stats.p99, update_stats.p99, pop_stats.p99,
                                    batch_stats.p99, empty_stats.p99});
    std::cout << "latency steady-state samples (sink=" << sink << ")\n";
    print_stats("insert", report.insert);
    print_stats("update", report.update);
    print_stats("pop_one", report.pop_one);
    print_stats("batch16_call", report.batch16);
    print_stats("empty_pop", report.empty_pop);
    std::cout << "worst phase p99=" << report.worst_p99_ns << " ns limit=" << kP99LimitNs << '\n';
    return report;
}

struct MemoryProfile {
    std::string name;
    std::size_t elements = 0;
    std::size_t payload_bytes = 0;
    std::size_t queue_bytes = 0;
    double ratio = 0.0;
};

template <class Payload>
MemoryProfile measure_memory(const std::string& name, std::size_t elements) {
    swq::StableWeightQueue<std::uint64_t, std::int64_t, Payload> queue;
    queue.reserve(elements);
    for (std::uint64_t key = 1; key <= elements; ++key) {
        Payload payload{};
        for (std::size_t lane = 0; lane < payload.size(); ++lane) {
            payload[lane] = splitmix64(key ^ (static_cast<std::uint64_t>(lane) *
                                              0x9e3779b97f4a7c15ULL));
        }
        queue.insert(key, random_weight(key ^ 0x9999ULL), payload);
    }
    MemoryProfile profile;
    profile.name = name;
    profile.elements = elements;
    profile.payload_bytes = elements * sizeof(Payload);
    profile.queue_bytes = queue.allocated_bytes();
    profile.ratio = static_cast<double>(profile.queue_bytes) /
                    static_cast<double>(profile.payload_bytes);
    std::cout << "memory " << name << ": elements=" << elements
              << " queue_bytes=" << profile.queue_bytes
              << " payload_bytes=" << profile.payload_bytes
              << " ratio=" << number(profile.ratio) << '\n';
    return profile;
}

std::uint64_t read_vmrss_kb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            const std::size_t pos = line.find_first_of("0123456789");
            if (pos != std::string::npos) {
                return std::strtoull(line.substr(pos).c_str(), nullptr, 10);
            }
        }
    }
    return 0;
}

void write_json(const std::string& path, const std::vector<ThroughputTrial>& trials,
                double median_rate, const LatencyReport& latency,
                const MemoryProfile& memory128, const MemoryProfile& memory256,
                bool passed) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::trunc);
    out << "{\n";
    out << "  \"tool\": \"stable-weight-queue-benchmark\",\n";
    out << "  \"passed\": " << (passed ? "true" : "false") << ",\n";
    out << "  \"requirements\": {\n";
    out << "    \"throughput_ops_per_s_min\": " << number(kThroughputLimit) << ",\n";
    out << "    \"p99_latency_ns_max\": " << kP99LimitNs << ",\n";
    out << "    \"memory_payload_ratio_max\": " << number(kMemoryLimitRatio) << "\n";
    out << "  },\n";
    out << "  \"throughput\": {\n";
    out << "    \"operations_per_trial\": " << kThroughputOperations << ",\n";
    out << "    \"median_ops_per_s\": " << number(median_rate) << ",\n";
    out << "    \"trials\": [\n";
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& trial = trials[i];
        out << "      {\"seconds\": " << number(trial.seconds)
            << ", \"ops_per_s\": " << number(trial.ops_per_second)
            << ", \"insert_seconds\": " << number(trial.insert_seconds)
            << ", \"update_seconds\": " << number(trial.update_seconds)
            << ", \"pop_seconds\": " << number(trial.pop_seconds)
            << "}" << (i + 1 == trials.size() ? "\n" : ",\n");
    }
    out << "    ],\n";
    out << "    \"passed\": " << (median_rate >= kThroughputLimit ? "true" : "false") << "\n";
    out << "  },\n";
    out << "  \"latency_ns\": {\n";
    auto write_stats = [&](const std::string& name, const Stats& stats, bool trailing) {
        out << "    \"" << name << "\": {\"samples\": " << stats.samples
            << ", \"p50\": " << stats.p50 << ", \"p95\": " << stats.p95
            << ", \"p99\": " << stats.p99 << ", \"p999\": " << stats.p999
            << ", \"max\": " << stats.max << ", \"mean\": " << number(stats.mean_ns)
            << "}" << (trailing ? "" : ",") << "\n";
    };
    write_stats("insert", latency.insert, false);
    write_stats("update", latency.update, false);
    write_stats("pop_one", latency.pop_one, false);
    write_stats("batch16_call", latency.batch16, false);
    write_stats("empty_pop_call", latency.empty_pop, true);
    out << "  },\n";
    out << "  \"memory\": {\n";
    auto write_profile = [&](const std::string& key, const MemoryProfile& profile,
                             bool trailing) {
        out << "    \"" << key << "\": {\"name\": \"" << profile.name << "\""
            << ", \"elements\": " << profile.elements
            << ", \"queue_tracked_bytes\": " << profile.queue_bytes
            << ", \"payload_bytes\": " << profile.payload_bytes
            << ", \"ratio_to_payload\": " << number(profile.ratio)
            << ", \"passed\": " << (profile.ratio <= kMemoryLimitRatio ? "true" : "false")
            << "}" << (trailing ? "" : ",") << "\n";
    };
    write_profile("payload128", memory128, false);
    write_profile("payload256", memory256, true);
    out << "  },\n";
    out << "  \"vmrss_kb_at_report\": " << read_vmrss_kb() << ",\n";
    out << "  \"gates\": {\n";
    out << "    \"median_throughput_5m_ops_s\": "
        << (median_rate >= kThroughputLimit ? "true" : "false") << ",\n";
    out << "    \"all_phase_p99_below_8us\": "
        << (latency.worst_p99_ns < kP99LimitNs ? "true" : "false") << ",\n";
    out << "    \"memory_payload128_ratio_below_1_3\": "
        << (memory128.ratio <= kMemoryLimitRatio ? "true" : "false") << ",\n";
    out << "    \"memory_payload256_ratio_below_1_3\": "
        << (memory256.ratio <= kMemoryLimitRatio ? "true" : "false") << "\n";
    out << "  }\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string report_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            report_path = argv[++i];
        }
    }

    std::cout << "=== throughput: three independent 5,000,000-call workloads ===\n";
    std::vector<ThroughputTrial> trials;
    trials.reserve(3);
    for (std::uint64_t trial = 0; trial < 3; ++trial) {
        trials.push_back(run_throughput_trial(0x123456789abcdef0ULL ^ (trial * 0x9e3779b97f4a7c15ULL)));
    }
    std::vector<double> rates;
    for (const auto& trial : trials) {
        rates.push_back(trial.ops_per_second);
    }
    std::sort(rates.begin(), rates.end());
    const double median_rate = rates[rates.size() / 2];
    std::cout << "median throughput=" << static_cast<std::uint64_t>(median_rate)
              << " ops/s; range=" << static_cast<std::uint64_t>(rates.front()) << ".."
              << static_cast<std::uint64_t>(rates.back()) << '\n';

    std::cout << "\n=== steady-state latency ===\n";
    const LatencyReport latency = run_latency_report();

    std::cout << "\n=== memory budget ===\n";
    const MemoryProfile memory128 = measure_memory<Payload128>("128-byte inline payload", 200'000);
    const MemoryProfile memory256 = measure_memory<Payload256>("256-byte inline payload", 100'000);

    const bool throughput_pass = median_rate >= kThroughputLimit;
    const bool latency_pass = latency.worst_p99_ns < kP99LimitNs;
    const bool memory_pass = memory128.ratio <= kMemoryLimitRatio &&
                            memory256.ratio <= kMemoryLimitRatio;
    const bool passed = throughput_pass && latency_pass && memory_pass;

    write_json(report_path, trials, median_rate, latency, memory128, memory256, passed);

    std::cout << "\n=== GATES ===\n";
    std::cout << "throughput median >= 5,000,000 ops/s: "
              << (throughput_pass ? "PASS" : "FAIL") << " ("
              << static_cast<std::uint64_t>(median_rate) << ")\n";
    std::cout << "all measured phase p99 < 8,000 ns: "
              << (latency_pass ? "PASS" : "FAIL") << " (worst "
              << latency.worst_p99_ns << " ns)\n";
    std::cout << "memory ratio <= 1.30: " << (memory_pass ? "PASS" : "FAIL")
              << " (128B=" << number(memory128.ratio) << ", 256B=" << number(memory256.ratio)
              << ")\n";
    std::cout << "FINAL " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
