#include "hull_batch/hull_batch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using hullbatch::Point;
using Clock = std::chrono::steady_clock;

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t checksum_ids(const std::vector<uint32_t>& ids) {
    uint64_t hash = 0x123456789abcdef0ULL;
    for (uint32_t id : ids) {
        hash = splitmix64(hash);
        hash ^= static_cast<uint64_t>(id) + 0x9e3779b97f4a7c15ULL +
                (hash << 6) + (hash >> 2);
    }
    return hash;
}

std::vector<Point<int64_t>> make_parabola(size_t n) {
    std::vector<Point<int64_t>> points(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t x = static_cast<int64_t>(i);
        points[i] = {x, x * x};
    }
    return points;
}

std::vector<hullbatch::IndexedPoint<int64_t>> make_indexed_parabola(size_t n) {
    std::vector<hullbatch::IndexedPoint<int64_t>> points(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t x = static_cast<int64_t>(i);
        points[i] = {x, x * x, static_cast<uint32_t>(i)};
    }
    return points;
}

std::vector<Point<int64_t>> make_random(size_t n) {
    std::vector<Point<int64_t>> points(n);
    uint64_t state = 0x243f6a8885a308d3ULL;
    constexpr int64_t limit = 1'000'000'000LL;
    for (size_t i = 0; i < n; ++i) {
        points[i] = {
            static_cast<int64_t>(splitmix64(state) %
                                  static_cast<uint64_t>(2 * limit + 1)) -
                limit,
            static_cast<int64_t>(splitmix64(state) %
                                  static_cast<uint64_t>(2 * limit + 1)) -
                limit,
        };
    }
    return points;
}

// A direct point-by-point incremental hull. Each arriving ID is appended to the
// current cyclic polygon, then local non-left turns are removed until the
// cycle is convex. It is intentionally the simple O(n^2)-class reference used
// by the speed gate.
std::vector<uint32_t> incremental_point_by_point(
    const std::vector<Point<int64_t>>& points) {
    std::vector<uint32_t> hull;
    hull.reserve(points.size());
    for (uint32_t incoming = 0; incoming < points.size(); ++incoming) {
        hull.push_back(incoming);
        bool removed = true;
        while (removed && hull.size() >= 3) {
            removed = false;
            const size_t size = hull.size();
            for (size_t k = 0; k < size; ++k) {
                const uint32_t previous = hull[(k + size - 1) % size];
                const uint32_t current = hull[k];
                const uint32_t next = hull[(k + 1) % size];
                if (hullbatch::detail::orientation_sign(
                        points[previous], points[current], points[next]) <= 0) {
                    hull.erase(hull.begin() + static_cast<std::ptrdiff_t>(k));
                    removed = true;
                    break;
                }
            }
        }
    }
    return hull;
}

double elapsed_seconds(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double>(finish - start).count();
}

struct TimingStats {
    double minimum = 0.0;
    double median = 0.0;
    double average = 0.0;
};

template <class Function>
TimingStats time_repeats(int repeats, Function&& function) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(repeats));
    uint64_t sink = 0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto start = Clock::now();
        hullbatch::HullResult result = function();
        const auto finish = Clock::now();
        sink ^= checksum_ids(result.ids);
        samples.push_back(elapsed_seconds(start, finish));
    }
    std::sort(samples.begin(), samples.end());
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    return {samples.front(), samples[samples.size() / 2],
            sum / static_cast<double>(samples.size())};
}

long double read_vm_hwm_bytes() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream fields(line);
            std::string label;
            long double kilobytes = 0.0L;
            fields >> label >> kilobytes;
            return kilobytes * 1024.0L;
        }
    }
    return 0.0L;
}

void write_report(const std::string& path, const std::string& json) {
    if (path.empty()) {
        return;
    }
    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot write report: " + path);
    }
    output << json << '\n';
}

std::string parse_argument(int argc, char** argv, const std::string& name,
                           const std::string& fallback) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == name && i + 1 < argc) {
            return argv[++i];
        }
        const std::string prefix = name + "=";
        if (argument.rfind(prefix, 0) == 0) {
            return argument.substr(prefix.size());
        }
    }
    return fallback;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = parse_argument(argc, argv, "--mode", "ratio");
        const std::string scenario =
            parse_argument(argc, argv, "--scenario", "parabola");
        const size_t n = static_cast<size_t>(
            std::stoull(parse_argument(argc, argv, "--n", "20000")));
        const int repeats = static_cast<int>(
            std::stoi(parse_argument(argc, argv, "--repeats", "7")));
        const std::string report_path =
            parse_argument(argc, argv, "--report", "");
        const std::string api = parse_argument(argc, argv, "--api", "generic");

        const uint64_t input_bytes =
            static_cast<uint64_t>(n) * sizeof(Point<int64_t>);

        if (mode == "memory") {
            uint64_t denominator = input_bytes;
            uint64_t output_id_bytes = 0;
            size_t hull_count = 0;
            if (api == "indexed") {
                auto records = make_indexed_parabola(n);
                auto ids = hullbatch::compute_strict_hull_ids_in_place(records);
                hull_count = ids.size();
                output_id_bytes = static_cast<uint64_t>(ids.size()) *
                                  sizeof(uint32_t);
                denominator = static_cast<uint64_t>(n) *
                               sizeof(hullbatch::IndexedPoint<int64_t>);
            } else {
                auto points = (scenario == "random") ? make_random(n)
                                                     : make_parabola(n);
                const auto result = hullbatch::compute_hull(
                    points,
                    hullbatch::Options{hullbatch::CollinearMode::StrictVertices,
                                        hullbatch::DuplicateMode::LowestId});
                hull_count = result.ids.size();
                output_id_bytes = static_cast<uint64_t>(result.ids.size()) *
                                  sizeof(uint32_t);
            }
            const long double peak_rss = read_vm_hwm_bytes();
            std::ostringstream json;
            json << "{\"mode\":\"memory\",\"scenario\":\"" << scenario
                 << "\",\"api\":\"" << api << "\",\"n\":" << n
                 << ",\"input_point_bytes\":" << denominator
                 << ",\"coordinate_point_bytes\":" << input_bytes
                 << ",\"output_id_bytes\":" << output_id_bytes
                 << ",\"returned_hull_count\":" << hull_count
                 << ",\"peak_rss_bytes\":" << static_cast<uint64_t>(peak_rss)
                 << ",\"rss_to_input_ratio\":" << std::setprecision(12)
                 << peak_rss / static_cast<long double>(denominator) << "}";
            const std::string text = json.str();
            std::cout << text << '\n';
            write_report(report_path, text);
            return 0;
        }

        auto points = (scenario == "random") ? make_random(n)
                                             : make_parabola(n);
        const auto fast_stats = time_repeats(repeats, [&]() {
            return hullbatch::compute_hull(
                points,
                hullbatch::Options{hullbatch::CollinearMode::StrictVertices,
                                    hullbatch::DuplicateMode::LowestId});
        });

        const auto baseline_start = Clock::now();
        const auto baseline_hull = incremental_point_by_point(points);
        const auto baseline_finish = Clock::now();
        const double baseline_seconds =
            elapsed_seconds(baseline_start, baseline_finish);
        const uint64_t baseline_checksum = checksum_ids(baseline_hull);
        const auto fast_result = hullbatch::compute_hull(points);
        const uint64_t fast_checksum = checksum_ids(fast_result.ids);
        const double speedup = baseline_seconds / fast_stats.median;
        const bool passed = speedup >= 6.0;

        std::ostringstream json;
        json << "{\"mode\":\"ratio\",\"scenario\":\"" << scenario
             << "\",\"n\":" << n << ",\"repeats\":" << repeats
             << ",\"fast_median_seconds\":" << std::setprecision(12)
             << fast_stats.median << ",\"fast_average_seconds\":"
             << fast_stats.average << ",\"fast_min_seconds\":"
             << fast_stats.minimum
             << ",\"incremental_seconds\":" << baseline_seconds
             << ",\"speedup_vs_incremental\":" << speedup
             << ",\"required_speedup\":6.0,\"passed\":"
             << (passed ? "true" : "false")
             << ",\"fast_hull_count\":" << fast_result.ids.size()
             << ",\"incremental_hull_count\":" << baseline_hull.size()
             << ",\"fast_checksum\":" << fast_checksum
             << ",\"incremental_checksum\":" << baseline_checksum << "}";
        const std::string text = json.str();
        std::cout << text << '\n';
        write_report(report_path, text);
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "hull_bench: " << error.what() << '\n';
        return 2;
    }
}
