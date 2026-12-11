#include "el/empirical_likelihood.hpp"

#include <cmath>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size() + 8);
    for (char c : value) {
        switch (c) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    std::ostringstream stream;
                    stream << "\\u" << std::hex << std::setw(4)
                           << std::setfill('0') << static_cast<int>(c);
                    escaped += stream.str();
                } else {
                    escaped.push_back(c);
                }
        }
    }
    return escaped;
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;
    for (char c : line) {
        if (c == '"') {
            in_quotes = !in_quotes;
        } else if (c == ',' && !in_quotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    fields.push_back(field);
    return fields;
}

double parse_number(const std::string& text) {
    const std::string trimmed = [&] {
        std::size_t begin = text.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) return std::string{};
        std::size_t end = text.find_last_not_of(" \t\r\n");
        return text.substr(begin, end - begin + 1);
    }();
    if (trimmed.empty() || trimmed == "NA" || trimmed == "NaN" ||
        trimmed == "nan" || trimmed == "null") {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::stod(trimmed);
}

void print_json(const el::Result& result) {
    std::cout << std::setprecision(17);
    std::cout << "{\n";
    std::cout << "  \"status\": \"" << el::status_name(result.status) << "\",\n";
    std::cout << "  \"converged\": " << (result.converged ? "true" : "false")
              << ",\n";
    std::cout << "  \"degenerate\": " << (result.degenerate ? "true" : "false")
              << ",\n";
    std::cout << "  \"confidence\": " << result.confidence << ",\n";
    std::cout << "  \"critical_value\": " << result.critical_value << ",\n";
    std::cout << "  \"center\": " << result.center << ",\n";
    std::cout << "  \"lower\": " << result.lower << ",\n";
    std::cout << "  \"upper\": " << result.upper << ",\n";
    std::cout << "  \"lambda_lower\": " << result.lambda_lower << ",\n";
    std::cout << "  \"lambda_upper\": " << result.lambda_upper << ",\n";
    std::cout << "  \"statistic_lower\": " << result.statistic_lower << ",\n";
    std::cout << "  \"statistic_upper\": " << result.statistic_upper << ",\n";
    std::cout << "  \"residual_lower\": " << result.residual_lower << ",\n";
    std::cout << "  \"residual_upper\": " << result.residual_upper << ",\n";
    std::cout << "  \"input_count\": " << result.input_count << ",\n";
    std::cout << "  \"valid_count\": " << result.valid_count << ",\n";
    std::cout << "  \"missing_count\": " << result.missing_count << ",\n";
    std::cout << "  \"zero_weight_count\": " << result.zero_weight_count
              << ",\n";
    std::cout << "  \"endpoint_iterations_lower\": "
              << result.endpoint_iterations_lower << ",\n";
    std::cout << "  \"endpoint_iterations_upper\": "
              << result.endpoint_iterations_upper << ",\n";
    std::cout << "  \"message\": \"" << json_escape(result.message) << "\"\n";
    std::cout << "}\n";
}

int run_csv(const std::string& path, double confidence) {
    std::ifstream input(path);
    if (!input) {
        std::cerr << "cannot open CSV file: " << path << '\n';
        return 2;
    }

    std::string line;
    std::vector<double> values;
    std::vector<double> weights;
    std::vector<std::uint8_t> observed;
    bool has_header = false;
    int value_column = 0;
    int weight_column = -1;
    int observed_column = -1;

    if (std::getline(input, line)) {
        const auto fields = split_csv_line(line);
        if (!fields.empty()) {
            const std::string first = [&] {
                std::string lower = fields[0];
                for (char& c : lower) c = static_cast<char>(std::tolower(c));
                return lower;
            }();
            has_header = (first == "value" || first == "x" || first == "observation");
            if (has_header) {
                for (std::size_t i = 0; i < fields.size(); ++i) {
                    std::string name = fields[i];
                    for (char& c : name) c = static_cast<char>(std::tolower(c));
                    if (name == "value" || name == "x" || name == "observation") {
                        value_column = static_cast<int>(i);
                    } else if (name == "weight" || name == "w" || name == "weights") {
                        weight_column = static_cast<int>(i);
                    } else if (name == "observed" || name == "mask" ||
                               name == "present") {
                        observed_column = static_cast<int>(i);
                    }
                }
            } else {
                input.clear();
                input.seekg(0);
            }
        }
    }

    while (std::getline(input, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        const auto fields = split_csv_line(line);
        if (static_cast<int>(fields.size()) <= value_column) continue;

        const double value = parse_number(fields[static_cast<std::size_t>(value_column)]);
        values.push_back(value);

        if (weight_column >= 0 &&
            static_cast<int>(fields.size()) > weight_column) {
            double weight = parse_number(
                fields[static_cast<std::size_t>(weight_column)]);
            if (!std::isfinite(weight)) {
                weight = 1.0;
            }
            weights.push_back(weight);
        } else {
            weights.push_back(1.0);
        }

        std::uint8_t is_observed = 1;
        if (observed_column >= 0 &&
            static_cast<int>(fields.size()) > observed_column) {
            const double flag = parse_number(fields[static_cast<std::size_t>(observed_column)]);
            is_observed = std::isfinite(flag) && flag != 0.0 ? 1 : 0;
        } else if (std::isnan(value)) {
            is_observed = 0;
        }
        observed.push_back(is_observed);
    }

    el::Options options;
    options.confidence = confidence;
    const el::Result result = el::estimate(
        values, &weights, &observed, options);
    print_json(result);
    return result.converged ? 0 : 1;
}

int run_demo(double confidence) {
    const std::vector<double> values = {0.0, 1.0, 2.0, 3.0, 5.0, 8.0};
    const std::vector<double> weights = {1.0, 1.0, 2.0, 1.0, 1.0, 1.0};
    el::Options options;
    options.confidence = confidence;
    print_json(el::estimate(values, &weights, nullptr, options));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string csv_path;
    double confidence = 0.95;
    bool demo = false;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (argument == "--confidence" && i + 1 < argc) {
            confidence = std::stod(argv[++i]);
        } else if (argument == "--demo") {
            demo = true;
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "usage: el_cli [--csv FILE] [--confidence 0.95] "
                         "[--demo]\n";
            return 0;
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            return 2;
        }
    }

    if (demo || csv_path.empty()) {
        return run_demo(confidence);
    }
    return run_csv(csv_path, confidence);
}
