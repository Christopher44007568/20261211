#include "brier_decomposition/brier.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using brier::Accumulator;
using brier::Record;
using brier::Report;

std::string trim_copy(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

bool parse_double(const std::string& text, double& value) {
    const std::string trimmed = trim_copy(text);
    if (trimmed.empty()) {
        return false;
    }
    try {
        std::size_t consumed = 0;
        value = std::stod(trimmed, &consumed);
        while (consumed < trimmed.size() &&
               std::isspace(static_cast<unsigned char>(trimmed[consumed]))) {
            ++consumed;
        }
        return consumed == trimmed.size() && std::isfinite(value);
    } catch (...) {
        return false;
    }
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool inside_quotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char character = line[i];
        if (inside_quotes) {
            if (character == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    inside_quotes = false;
                }
            } else {
                field.push_back(character);
            }
        } else if (character == '"') {
            inside_quotes = true;
        } else if (character == ',') {
            fields.push_back(trim_copy(field));
            field.clear();
        } else {
            field.push_back(character);
        }
    }
    fields.push_back(trim_copy(field));
    return fields;
}

std::optional<std::string> extract_json_field(const std::string& line,
                                             const std::vector<std::string>& keys) {
    for (const std::string& key : keys) {
        const std::string needle = "\"" + key + "\"";
        std::size_t search_from = 0;

        while (search_from < line.size()) {
            const std::size_t key_position = line.find(needle, search_from);
            if (key_position == std::string::npos) {
                break;
            }

            const std::size_t colon_position = line.find(':', key_position + needle.size());
            if (colon_position != std::string::npos) {
                std::size_t cursor = colon_position + 1;
                while (cursor < line.size() &&
                       std::isspace(static_cast<unsigned char>(line[cursor]))) {
                    ++cursor;
                }

                if (cursor < line.size() && line[cursor] == '"') {
                    ++cursor;
                    std::string result;
                    while (cursor < line.size()) {
                        const char character = line[cursor++];
                        if (character == '\\' && cursor < line.size()) {
                            const char escaped = line[cursor++];
                            switch (escaped) {
                                case 'n': result.push_back('\n'); break;
                                case 't': result.push_back('\t'); break;
                                case 'r': result.push_back('\r'); break;
                                case '"': result.push_back('"'); break;
                                case '\\': result.push_back('\\'); break;
                                default: result.push_back(escaped); break;
                            }
                        } else if (character == '"') {
                            return result;
                        } else {
                            result.push_back(character);
                        }
                    }
                    return std::nullopt;
                }

                const std::size_t start = cursor;
                while (cursor < line.size() &&
                       !std::isspace(static_cast<unsigned char>(line[cursor])) &&
                       line[cursor] != ',' && line[cursor] != '}') {
                    ++cursor;
                }
                if (cursor > start) {
                    return line.substr(start, cursor - start);
                }
            }
            search_from = key_position + needle.size();
        }
    }
    return std::nullopt;
}

bool is_missing_label_text(const std::string& raw) {
    const std::string value = lower_copy(trim_copy(raw));
    return value.empty() || value == "null" || value == "none" || value == "na" ||
           value == "n/a" || value == "missing" || value == "." || value == "-";
}

bool parse_label_value(const std::optional<std::string>& raw, int& label, bool& missing) {
    missing = false;
    if (!raw.has_value() || is_missing_label_text(*raw)) {
        missing = true;
        return true;
    }

    const std::string value = lower_copy(trim_copy(*raw));
    if (value == "true" || value == "yes" || value == "positive" || value == "1") {
        label = 1;
        return true;
    }
    if (value == "false" || value == "no" || value == "negative" || value == "0") {
        label = 0;
        return true;
    }

    double numeric_label = 0.0;
    if (parse_double(value, numeric_label) &&
        (numeric_label == 0.0 || numeric_label == 1.0)) {
        label = static_cast<int>(numeric_label);
        return true;
    }
    return false;
}

Record record_from_json_line(const std::string& line) {
    Record record;
    const auto probability_raw = extract_json_field(line, {"p", "prob", "probability", "prediction", "forecast"});
    if (probability_raw) {
        parse_double(*probability_raw, record.probability);
    } else {
        record.probability = std::numeric_limits<double>::quiet_NaN();
    }

    const auto weight_raw = extract_json_field(line, {"w", "weight", "sample_weight", "weights"});
    if (weight_raw && !trim_copy(*weight_raw).empty()) {
        if (!parse_double(*weight_raw, record.weight)) {
            record.weight = std::numeric_limits<double>::quiet_NaN();
        }
    }

    int label = 0;
    bool missing = false;
    const auto label_raw = extract_json_field(line, {"y", "label", "target", "actual", "outcome"});
    if (!parse_label_value(label_raw, label, missing)) {
        record.has_label = true;
        record.label = 2;
    } else {
        record.has_label = !missing;
        record.label = label;
    }
    return record;
}

struct CsvSchema {
    int probability = -1;
    int label = -1;
    int weight = -1;
};

CsvSchema build_csv_schema(const std::vector<std::string>& header) {
    CsvSchema schema;
    for (int index = 0; index < static_cast<int>(header.size()); ++index) {
        const std::string name = lower_copy(header[index]);
        if (name == "p" || name == "prob" || name == "probability" ||
            name == "prediction" || name == "forecast") {
            schema.probability = index;
        } else if (name == "y" || name == "label" || name == "target" ||
                   name == "actual" || name == "outcome") {
            schema.label = index;
        } else if (name == "w" || name == "weight" || name == "sample_weight" ||
                   name == "weights") {
            schema.weight = index;
        }
    }
    return schema;
}

Record record_from_csv_fields(const std::vector<std::string>& fields, const CsvSchema& schema) {
    Record record;
    if (schema.probability >= 0 && schema.probability < static_cast<int>(fields.size())) {
        if (!parse_double(fields[schema.probability], record.probability)) {
            record.probability = std::numeric_limits<double>::quiet_NaN();
        }
    } else {
        record.probability = std::numeric_limits<double>::quiet_NaN();
    }

    if (schema.weight >= 0 && schema.weight < static_cast<int>(fields.size())) {
        const std::string& raw = fields[schema.weight];
        if (!trim_copy(raw).empty() && !parse_double(raw, record.weight)) {
            record.weight = std::numeric_limits<double>::quiet_NaN();
        }
    }

    int label = 0;
    bool missing = false;
    std::optional<std::string> label_raw;
    if (schema.label >= 0 && schema.label < static_cast<int>(fields.size())) {
        label_raw = fields[schema.label];
    }
    if (!parse_label_value(label_raw, label, missing)) {
        record.has_label = true;
        record.label = 2;
    } else {
        record.has_label = !missing;
        record.label = label;
    }
    return record;
}

bool load_jsonl(const std::filesystem::path& path, Accumulator& accumulator) {
    std::ifstream input(path);
    if (!input) {
        return false;
    }

    std::string line;
    while (std::getline(input, line)) {
        if (trim_copy(line).empty()) {
            continue;
        }
        accumulator.add(record_from_json_line(line));
    }
    return true;
}

bool load_csv(const std::filesystem::path& path, Accumulator& accumulator) {
    std::ifstream input(path);
    if (!input) {
        return false;
    }

    std::string line;
    if (!std::getline(input, line)) {
        return true;
    }
    const CsvSchema schema = build_csv_schema(split_csv_line(line));
    if (schema.probability < 0) {
        return false;
    }

    while (std::getline(input, line)) {
        if (trim_copy(line).empty()) {
            continue;
        }
        accumulator.add(record_from_csv_fields(split_csv_line(line), schema));
    }
    return true;
}

bool load_file(const std::string& path_text, Accumulator& accumulator) {
    const std::filesystem::path path(path_text);
    std::string extension = lower_copy(path.extension().string());
    if (extension == ".csv") {
        return load_csv(path, accumulator);
    }
    return load_jsonl(path, accumulator);
}

std::string json_quote(const std::string& value) {
    std::ostringstream output;
    output << '"';
    for (const char character : value) {
        switch (character) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (static_cast<unsigned char>(character) < 0x20) {
                    output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                           << static_cast<int>(static_cast<unsigned char>(character))
                           << std::dec << std::setfill(' ');
                } else {
                    output << character;
                }
        }
    }
    output << '"';
    return output.str();
}

std::string number_long(double value) {
    std::ostringstream output;
    output << std::setprecision(17) << value;
    return output.str();
}

std::string number_long(long double value) {
    std::ostringstream output;
    output << std::setprecision(21) << value;
    return output.str();
}

std::string optional_number(const std::optional<long double>& value) {
    return value.has_value() ? number_long(*value) : std::string("null");
}

void write_report_json(std::ostream& output, const Report& report, std::uint64_t shard_count) {
    output << "{\n";
    output << "  \"schema\": \"brier-decomposition/v1\",\n";
    output << "  \"status\": " << json_quote(report.status) << ",\n";
    if (!report.empty_reason.empty()) {
        output << "  \"empty_reason\": " << json_quote(report.empty_reason) << ",\n";
    }
    output << "  \"shard_count\": " << shard_count << ",\n";
    output << "  \"counts\": {\n";
    output << "    \"input\": " << report.counts.input << ",\n";
    output << "    \"missing_label\": " << report.counts.missing_label << ",\n";
    output << "    \"invalid\": " << report.counts.invalid << ",\n";
    output << "    \"valid\": " << report.counts.valid << "\n";
    output << "  },\n";
    output << "  \"state\": {\n";
    output << "    \"distinct_probability_levels\": " << report.level_count << ",\n";
    output << "    \"active_probability_levels\": " << report.active_level_count << "\n";
    output << "  },\n";
    output << "  \"weighted\": {\n";
    output << "    \"total_weight\": " << number_long(report.total_weight) << ",\n";
    output << "    \"positive_weight\": " << number_long(report.positive_weight) << ",\n";
    output << "    \"negative_weight\": " << number_long(report.negative_weight) << ",\n";
    output << "    \"positive_rate\": " << optional_number(report.positive_rate) << "\n";
    output << "  },\n";
    output << "  \"metrics\": {\n";
    output << "    \"brier_score\": " << optional_number(report.brier_score) << ",\n";
    output << "    \"reliability\": " << optional_number(report.reliability) << ",\n";
    output << "    \"resolution\": " << optional_number(report.resolution) << ",\n";
    output << "    \"uncertainty\": " << optional_number(report.uncertainty) << ",\n";
    output << "    \"decomposition_score\": " << optional_number(report.decomposition_score) << ",\n";
    output << "    \"identity_gap\": " << optional_number(report.identity_gap) << "\n";
    output << "  },\n";
    output << "  \"levels\": [\n";

    for (std::size_t index = 0; index < report.levels.size(); ++index) {
        const brier::LevelReport& level = report.levels[index];
        output << "    {\n";
        output << "      \"probability\": " << number_long(level.probability) << ",\n";
        output << "      \"probability_bits\": " << level.probability_bits << ",\n";
        output << "      \"record_count\": " << level.record_count << ",\n";
        output << "      \"weight\": " << number_long(level.weight) << ",\n";
        output << "      \"positive_weight\": " << number_long(level.positive_weight) << ",\n";
        output << "      \"negative_weight\": " << number_long(level.negative_weight) << ",\n";
        output << "      \"observed_positive_rate\": " << optional_number(level.observed_positive_rate) << ",\n";
        output << "      \"reliability_numerator\": " << number_long(level.reliability_numerator) << ",\n";
        output << "      \"resolution_numerator\": " << number_long(level.resolution_numerator) << ",\n";
        output << "      \"empty\": " << (level.empty ? "true" : "false") << "\n";
        output << "    }" << (index + 1 == report.levels.size() ? "\n" : ",\n");
    }

    output << "  ]\n";
    output << "}\n";
}

int write_output(const std::string& output_path, const Report& report, std::uint64_t shard_count) {
    if (output_path.empty()) {
        write_report_json(std::cout, report, shard_count);
        return 0;
    }
    std::ofstream output(output_path);
    if (!output) {
        std::cerr << "cannot write output file: " << output_path << '\n';
        return 2;
    }
    write_report_json(output, report, shard_count);
    return output.good() ? 0 : 2;
}

bool get_flag_value(const std::vector<std::string>& args, const std::string& name, std::string& value) {
    const std::string prefix = "--" + name + "=";
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--" + name && i + 1 < args.size()) {
            value = args[i + 1];
            return true;
        }
        if (args[i].rfind(prefix, 0) == 0) {
            value = args[i].substr(prefix.size());
            return true;
        }
    }
    return false;
}

std::uint64_t xorshift64(std::uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

int run_benchmark(const std::vector<std::string>& args) {
    std::uint64_t record_count = 2'000'000;
    std::uint64_t level_count = 1'024;
    std::uint64_t rounds = 5;
    std::uint64_t seed = 0x53'2026'1211ULL;
    double missing_ratio = 0.0;
    std::string output_path;

    std::string value;
    if (get_flag_value(args, "records", value)) {
        record_count = std::stoull(value);
    }
    if (get_flag_value(args, "levels", value)) {
        level_count = std::stoull(value);
    }
    if (get_flag_value(args, "rounds", value)) {
        rounds = std::stoull(value);
    }
    if (get_flag_value(args, "seed", value)) {
        seed = std::stoull(value);
    }
    if (get_flag_value(args, "missing-ratio", value)) {
        missing_ratio = std::stod(value);
    }
    if (get_flag_value(args, "output", output_path)) {
    }

    if (record_count == 0 || level_count == 0 || rounds == 0) {
        std::cerr << "records, levels, and rounds must be positive\n";
        return 2;
    }

    std::vector<double> probabilities(level_count);
    for (std::uint64_t index = 0; index < level_count; ++index) {
        probabilities[index] = level_count == 1
                                   ? 0.5
                                   : static_cast<double>(index) /
                                         static_cast<double>(level_count - 1);
    }

    std::vector<Record> records;
    records.reserve(static_cast<std::size_t>(record_count));
    std::uint64_t rng_state = seed ? seed : 0x9e3779b97f4a7c15ULL;
    const double random_unit = 1.0 / static_cast<double>(std::numeric_limits<std::uint64_t>::max());

    for (std::uint64_t index = 0; index < record_count; ++index) {
        const std::uint64_t level_index = xorshift64(rng_state) % level_count;
        Record record;
        record.probability = probabilities[static_cast<std::size_t>(level_index)];

        const double missing_draw = static_cast<double>(xorshift64(rng_state)) * random_unit;
        record.has_label = !(missing_ratio > 0.0 && missing_draw < missing_ratio);
        record.label = static_cast<int>(xorshift64(rng_state) & 1ULL);
        record.weight = (xorshift64(rng_state) % 4 == 0) ? 0.5 : 1.0;
        records.push_back(record);
    }

    std::vector<double> round_seconds;
    std::vector<double> round_rates;
    Report last_report;

    for (std::uint64_t round = 0; round < rounds; ++round) {
        Accumulator accumulator;
        const auto start = std::chrono::steady_clock::now();
        for (const Record& record : records) {
            accumulator.add(record);
        }
        last_report = accumulator.finish();
        const auto finish = std::chrono::steady_clock::now();
        const double seconds =
            std::chrono::duration<double>(finish - start).count();
        round_seconds.push_back(seconds);
        round_rates.push_back(static_cast<double>(record_count) / seconds);
    }

    std::vector<double> sorted_rates = round_rates;
    std::sort(sorted_rates.begin(), sorted_rates.end());
    const double median_rate = sorted_rates[sorted_rates.size() / 2];
    const double minimum_rate = *std::min_element(round_rates.begin(), round_rates.end());
    const double maximum_rate = *std::max_element(round_rates.begin(), round_rates.end());
    const double gate = 2'000'000.0;
    const bool passed = median_rate >= gate;

    std::ostringstream output;
    output << "{\n";
    output << "  \"command\": \"benchmark\",\n";
    output << "  \"record_count\": " << record_count << ",\n";
    output << "  \"configured_levels\": " << level_count << ",\n";
    output << "  \"distinct_probability_levels\": " << last_report.level_count << ",\n";
    output << "  \"active_probability_levels\": " << last_report.active_level_count << ",\n";
    output << "  \"rounds\": " << rounds << ",\n";
    output << "  \"missing_ratio\": " << number_long(missing_ratio) << ",\n";
    output << "  \"round_seconds\": [";
    for (std::size_t i = 0; i < round_seconds.size(); ++i) {
        if (i) output << ", ";
        output << number_long(round_seconds[i]);
    }
    output << "],\n";
    output << "  \"round_records_per_second\": [";
    for (std::size_t i = 0; i < round_rates.size(); ++i) {
        if (i) output << ", ";
        output << number_long(round_rates[i]);
    }
    output << "],\n";
    output << "  \"median_records_per_second\": " << number_long(median_rate) << ",\n";
    output << "  \"minimum_records_per_second\": " << number_long(minimum_rate) << ",\n";
    output << "  \"maximum_records_per_second\": " << number_long(maximum_rate) << ",\n";
    output << "  \"gate_records_per_second\": " << number_long(gate) << ",\n";
    output << "  \"passed\": " << (passed ? "true" : "false") << "\n";
    output << "}\n";

    if (output_path.empty()) {
        std::cout << output.str();
    } else {
        std::ofstream file(output_path);
        if (!file) {
            std::cerr << "cannot write benchmark output: " << output_path << '\n';
            return 2;
        }
        file << output.str();
        if (!file) {
            return 2;
        }
    }
    return passed ? 0 : 1;
}

void print_usage() {
    std::cerr <<
        "Usage:\n"
        "  brier-decomp analyze <records.jsonl|records.csv> [--output report.json]\n"
        "  brier-decomp merge <shard1> [<shard2> ...] [--output report.json]\n"
        "  brier-decomp benchmark [--records N] [--levels K] [--rounds R]\n"
        "                         [--missing-ratio X] [--seed S] [--output report.json]\n"
        "  brier-decomp version\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }

    const std::string command = argv[1];
    std::vector<std::string> arguments;
    for (int i = 2; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
    }

    if (command == "version") {
        std::cout << "brier-decomposition 1.0.0\n";
        return 0;
    }

    if (command == "benchmark") {
        return run_benchmark(arguments);
    }

    if (command == "analyze" || command == "merge") {
        std::vector<std::string> paths;
        std::string output_path;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const std::string& argument = arguments[i];
            if (argument == "--output") {
                if (i + 1 >= arguments.size()) {
                    std::cerr << "--output requires a path\n";
                    return 2;
                }
                output_path = arguments[++i];
            } else if (argument.rfind("--output=", 0) == 0) {
                output_path = argument.substr(std::string("--output=").size());
            } else if (argument.rfind("--", 0) == 0) {
                std::cerr << "unknown option: " << argument << '\n';
                return 2;
            } else {
                paths.push_back(argument);
            }
        }

        if (paths.empty()) {
            std::cerr << "at least one input file is required\n";
            return 2;
        }

        Accumulator accumulator;
        if (command == "analyze") {
            if (paths.size() != 1) {
                std::cerr << "analyze accepts exactly one input file\n";
                return 2;
            }
            if (!load_file(paths[0], accumulator)) {
                std::cerr << "cannot read or parse input file: " << paths[0] << '\n';
                return 2;
            }
        } else {
            for (const std::string& path : paths) {
                Accumulator shard;
                if (!load_file(path, shard)) {
                    std::cerr << "cannot read or parse shard file: " << path << '\n';
                    return 2;
                }
                accumulator.merge(shard);
            }
        }

        const Report report = accumulator.finish();
        return write_output(output_path, report, static_cast<std::uint64_t>(paths.size()));
    }

    print_usage();
    return 2;
}
