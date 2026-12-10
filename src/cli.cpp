#include "sliding_median/sliding_median.hpp"

#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace sliding_median;
using Clock = std::chrono::steady_clock;

namespace {

struct CommandLine {
    std::string command;
    std::map<std::string, std::string> options;
};

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine parsed;

    for (int i = 1; i < argc; ) {
        std::string argument = argv[i++];

        if (argument == "run" || argument == "bench") {
            parsed.command = argument;
            continue;
        }

        if (argument.rfind("--", 0) != 0) {
            throw std::runtime_error("unknown positional argument: " + argument);
        }

        std::string body = argument.substr(2);
        std::string key = body;
        std::string value;

        const std::size_t equals = body.find('=');
        if (equals != std::string::npos) {
            key = body.substr(0, equals);
            value = body.substr(equals + 1);
        } else if (i < argc && std::string(argv[i]).rfind("--", 0) != 0) {
            value = argv[i++];
        } else {
            value = "true";
        }

        parsed.options[key] = value;
    }

    return parsed;
}

std::string option(const std::map<std::string, std::string>& options,
                   const std::string& key,
                   const std::string& fallback) {
    auto found = options.find(key);
    return found == options.end() ? fallback : found->second;
}

std::size_t parse_size(const std::string& text, const std::string& name) {
    try {
        std::size_t value = static_cast<std::size_t>(std::stoull(text));
        if (std::to_string(value) != text && text != "0") {
            // stoull accepts leading whitespace and a sign; command-line values
            // are expected to be plain decimal sizes.
            bool plain = !text.empty() &&
                         std::all_of(text.begin(), text.end(),
                                     [](unsigned char c) { return std::isdigit(c) != 0; });
            if (!plain) {
                throw std::invalid_argument("not a plain integer");
            }
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("invalid " + name + ": " + text);
    }
}

NaNPolicy parse_policy(const std::string& text) {
    if (text == "canonical") {
        return NaNPolicy::CanonicalOrder;
    }
    if (text == "propagate") {
        return NaNPolicy::PropagateNaN;
    }
    throw std::runtime_error("policy must be canonical or propagate, got " + text);
}

std::string read_text(const std::string& path) {
    if (path.empty() || path == "-") {
        std::ostringstream buffer;
        buffer << std::cin.rdbuf();
        return buffer.str();
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open input file: " + path);
    }

    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::vector<double> parse_numeric_tokens(const std::string& text) {
    std::vector<double> values;
    const char* cursor = text.c_str();

    while (*cursor != '\0') {
        while (*cursor != '\0' &&
               std::strchr("0123456789.-+iInN", static_cast<unsigned char>(*cursor)) == nullptr) {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }

        char* end = nullptr;
        const double value = std::strtod(cursor, &end);
        if (end == cursor) {
            std::string preview(cursor);
            if (preview.size() > 48) {
                preview.resize(48);
            }
            throw std::runtime_error("cannot parse numeric token near: " + preview);
        }

        values.push_back(value);
        cursor = end;
    }

    return values;
}

std::string format_number(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "inf" : "-inf";
    }

    std::ostringstream output;
    output << std::setprecision(17) << value;
    return output.str();
}

std::string format_json_number(double value) {
    if (std::isnan(value)) {
        return "NaN";
    }
    if (std::isinf(value)) {
        return value > 0.0 ? "Infinity" : "-Infinity";
    }
    return format_number(value);
}

int run_command(const std::map<std::string, std::string>& options) {
    const std::string input_path = option(options, "input", "");
    const std::string text = read_text(input_path);
    const std::vector<double> values = parse_numeric_tokens(text);

    const std::size_t window = parse_size(option(options, "window", "1"), "window");
    const std::string mode = option(options, "mode", "complete");
    const NaNPolicy policy = parse_policy(option(options, "policy", "canonical"));
    const std::string format = option(options, "format", "csv");

    std::vector<std::optional<double>> results;
    if (mode == "complete") {
        results = fixed_window_medians(values.data(), values.size(), window, policy);
    } else if (mode == "rolling") {
        results = rolling_medians(values.data(), values.size(), window, policy);
    } else {
        throw std::runtime_error("mode must be complete or rolling, got " + mode);
    }

    std::ostringstream output;
    if (format == "csv") {
        for (const auto& median : results) {
            if (!median.has_value()) {
                output << '\n';
            } else {
                output << format_number(*median) << '\n';
            }
        }
    } else if (format == "json") {
        output << '[';
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (i != 0) {
                output << ',';
            }
            const auto& median = results[i];
            if (!median.has_value()) {
                output << "null";
            } else {
                output << format_json_number(*median);
            }
        }
        output << "]\n";
    } else {
        throw std::runtime_error("format must be csv or json, got " + format);
    }

    const std::string output_path = option(options, "output", "");
    if (output_path.empty()) {
        std::cout << output.str();
    } else {
        std::ofstream file(output_path, std::ios::binary | std::ios::trunc);
        if (!file) {
            throw std::runtime_error("cannot open output file: " + output_path);
        }
        file << output.str();
    }

    return 0;
}

struct TimedRun {
    double seconds;
    double checksum;
};

double elapsed_seconds(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double>(finish - start).count();
}

std::vector<double> generate_benchmark_values(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> real_values(-1.0e6, 1.0e6);
    std::uniform_int_distribution<int> integer_values(-1'000'000, 1'000'000);
    std::uniform_int_distribution<int> small_values(-16, 16);

    std::vector<double> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned kind = static_cast<unsigned>(rng() % 4);
        if (kind == 0) {
            values[i] = static_cast<double>(integer_values(rng));
        } else if (kind == 1) {
            values[i] = real_values(rng);
        } else if (kind == 2) {
            values[i] = static_cast<double>(small_values(rng));
        } else {
            values[i] = real_values(rng) * 0.001;
        }
    }
    return values;
}

TimedRun benchmark_naive(const std::vector<double>& values, std::size_t window) {
    double checksum = 0.0;
    const auto start = Clock::now();

    for (std::size_t begin = 0; begin + window <= values.size(); ++begin) {
        std::vector<double> range(values.begin() + static_cast<std::ptrdiff_t>(begin),
                                  values.begin() + static_cast<std::ptrdiff_t>(begin + window));
        std::sort(range.begin(), range.end(), OrderLess{});
        checksum += median_of_sorted(range, NaNPolicy::CanonicalOrder, 0);
    }

    const auto finish = Clock::now();
    return {elapsed_seconds(start, finish), checksum};
}

TimedRun benchmark_optimized(const std::vector<double>& values,
                             std::size_t window,
                             NaNPolicy policy,
                             double& memory_ratio) {
    const auto start = Clock::now();

    FixedWindowScanner scanner(window, policy);
    scanner.initialize(values.data());

    double checksum = scanner.current_median().value_or(0.0);
    for (std::size_t i = window; i < values.size(); ++i) {
        scanner.advance(values[i - window], values[i]);
        checksum += scanner.current_median().value_or(0.0);
    }

    const auto finish = Clock::now();
    memory_ratio = scanner.memory_ratio();
    return {elapsed_seconds(start, finish), checksum};
}

double median_of_numbers(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int run_benchmark(const std::map<std::string, std::string>& options) {
    const std::size_t count = parse_size(option(options, "n", "120000"), "n");
    const std::size_t window = parse_size(option(options, "window", "512"), "window");
    const std::size_t rounds = parse_size(option(options, "rounds", "3"), "rounds");
    const std::uint64_t seed = static_cast<std::uint64_t>(
        std::stoull(option(options, "seed", "20261211")));
    const NaNPolicy policy = parse_policy(option(options, "policy", "canonical"));

    if (window == 0) {
        throw std::invalid_argument("benchmark window must be positive");
    }
    if (count < window) {
        throw std::invalid_argument("benchmark n must be at least window");
    }
    if (rounds == 0) {
        throw std::invalid_argument("benchmark rounds must be positive");
    }

    const std::vector<double> values = generate_benchmark_values(count, seed);
    const std::size_t result_count = count - window + 1;

    std::vector<double> naive_seconds;
    std::vector<double> optimized_seconds;
    std::vector<double> speedups;
    double memory_ratio = 0.0;
    double naive_checksum = 0.0;
    double optimized_checksum = 0.0;

    std::ostringstream round_json;
    round_json << '[';

    for (std::size_t round = 0; round < rounds; ++round) {
        const TimedRun naive = benchmark_naive(values, window);
        double round_memory_ratio = 0.0;
        const TimedRun optimized =
            benchmark_optimized(values, window, policy, round_memory_ratio);

        memory_ratio = round_memory_ratio;
        naive_checksum += naive.checksum;
        optimized_checksum += optimized.checksum;

        const double speedup = naive.seconds / optimized.seconds;
        naive_seconds.push_back(naive.seconds);
        optimized_seconds.push_back(optimized.seconds);
        speedups.push_back(speedup);

        if (round != 0) {
            round_json << ',';
        }
        round_json << '{'
                   << "\"round\":" << (round + 1)
                   << ",\"naive_seconds\":" << std::setprecision(12) << naive.seconds
                   << ",\"optimized_seconds\":" << optimized.seconds
                   << ",\"naive_results_per_second\":" << result_count / naive.seconds
                   << ",\"optimized_results_per_second\":" << result_count / optimized.seconds
                   << ",\"speedup\":" << speedup
                   << '}';
    }
    round_json << ']';

    const double median_naive = median_of_numbers(naive_seconds);
    const double median_optimized = median_of_numbers(optimized_seconds);
    const double median_speedup = median_of_numbers(speedups);

    std::ostringstream report;
    report << std::setprecision(12);
    report << "{\n"
           << "  \"benchmark\": \"sliding-exact-median\",\n"
           << "  \"n\": " << count << ",\n"
           << "  \"window\": " << window << ",\n"
           << "  \"rounds\": " << rounds << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"nan_policy\": \"" << (policy == NaNPolicy::CanonicalOrder ? "canonical" : "propagate") << "\",\n"
           << "  \"result_count\": " << result_count << ",\n"
           << "  \"window_payload_bytes\": " << window * sizeof(double) << ",\n"
           << "  \"optimized_order_buffer_bytes\": " << window * sizeof(double) << ",\n"
           << "  \"memory_ratio\": " << memory_ratio << ",\n"
           << "  \"median_naive_seconds\": " << median_naive << ",\n"
           << "  \"median_optimized_seconds\": " << median_optimized << ",\n"
           << "  \"median_naive_results_per_second\": " << result_count / median_naive << ",\n"
           << "  \"median_optimized_results_per_second\": " << result_count / median_optimized << ",\n"
           << "  \"median_speedup\": " << median_speedup << ",\n"
           << "  \"checksum_matches\": " <<
                (std::abs(naive_checksum - optimized_checksum) < 1.0e-9 * std::max(1.0, std::abs(naive_checksum))
                     ? "true" : "false") << ",\n"
           << "  \"rounds\": " << round_json.str() << '\n'
           << "}\n";

    const std::string output_path = option(options, "output", "");
    if (output_path.empty()) {
        std::cout << report.str();
    } else {
        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("cannot open benchmark output: " + output_path);
        }
        output << report.str();
    }

    return 0;
}

void print_usage() {
    std::cerr
        << "Usage:\n"
        << "  sliding-median run --input <file> --window <W> [--mode complete|rolling]\n"
        << "                     [--policy canonical|propagate] [--format csv|json] [--output <file>]\n"
        << "  sliding-median bench [--n N] [--window W] [--rounds R] [--seed S] [--output <file>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        if (command_line.command == "run") {
            return run_command(command_line.options);
        }
        if (command_line.command == "bench") {
            return run_benchmark(command_line.options);
        }
        print_usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "sliding-median: " << error.what() << '\n';
        return 1;
    }
}
