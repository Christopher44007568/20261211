#include "hull_batch/hull_batch.hpp"
#include "hull_batch/json_min.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

using hullbatch::CollinearMode;
using hullbatch::DuplicateMode;
using hullbatch::Options;
using hullbatch::Point;
using hullbatch::HullResult;

struct CoordinateToken {
    std::string text;
    bool exact_integer = false;
    int64_t integer_value = 0;
    long double real_value = 0.0L;
};

struct CliPoint {
    CoordinateToken x;
    CoordinateToken y;
};

struct CliBatch {
    std::vector<CliPoint> points;
    Options options{};
};

CoordinateToken parse_coordinate_token(const std::string& text) {
    CoordinateToken token;
    token.text = text;

    std::string digits = text;
    if (!digits.empty() && digits[0] == '+') {
        digits.erase(digits.begin());
    }
    bool all_digits = !digits.empty();
    for (char character : digits) {
        if (character < '0' || character > '9') {
            all_digits = false;
            break;
        }
    }

    if (all_digits) {
        int64_t value = 0;
        const char* first = text.data();
        const char* last = text.data() + text.size();
        auto [pointer, error] = std::from_chars(first, last, value);
        if (error == std::errc() && pointer == last) {
            token.exact_integer = true;
            token.integer_value = value;
            token.real_value = static_cast<long double>(value);
            return token;
        }
    }

    try {
        size_t consumed = 0;
        token.real_value = std::stold(text, &consumed);
        if (consumed != text.size()) {
            throw std::invalid_argument("invalid coordinate token: " + text);
        }
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid coordinate token: " + text);
    }
    return token;
}

std::string read_all(std::istream& input) {
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
}

std::string trim_copy(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

Options options_from_json(const hullbatch::json_min::Value& object,
                         Options base) {
    if (const auto* mode = object.find("mode")) {
        const std::string value = trim_copy(mode->as_string());
        if (value == "strict" || value == "vertices" || value == "corners" ||
            value == "extreme") {
            base.collinear = CollinearMode::StrictVertices;
        } else if (value == "boundary" || value == "all" ||
                   value == "all_boundary" || value == "keep" ||
                   value == "collinear") {
            base.collinear = CollinearMode::AllBoundary;
        } else {
            throw std::invalid_argument("unknown collinear mode: " + value);
        }
    }
    if (const auto* collinear = object.find("collinear")) {
        if (collinear->type == hullbatch::json_min::Value::Type::Boolean) {
            base.collinear = collinear->boolean ? CollinearMode::AllBoundary
                                                : CollinearMode::StrictVertices;
        } else {
            const std::string value = trim_copy(collinear->as_string());
            if (value == "strict" || value == "vertices") {
                base.collinear = CollinearMode::StrictVertices;
            } else if (value == "all" || value == "boundary" ||
                       value == "keep") {
                base.collinear = CollinearMode::AllBoundary;
            } else {
                throw std::invalid_argument("unknown collinear policy: " + value);
            }
        }
    }
    if (const auto* duplicates = object.find("duplicates")) {
        const std::string value = trim_copy(duplicates->as_string());
        if (value == "lowest" || value == "first" || value == "representative" ||
            value == "none") {
            base.duplicates = DuplicateMode::LowestId;
        } else if (value == "all" || value == "all_ids" || value == "every") {
            base.duplicates = DuplicateMode::AllIds;
        } else {
            throw std::invalid_argument("unknown duplicate policy: " + value);
        }
    }
    return base;
}

CliPoint point_from_json(const hullbatch::json_min::Value& value) {
    if (value.type == hullbatch::json_min::Value::Type::Array &&
        value.array.size() >= 2) {
        return {
            parse_coordinate_token(value.array[0].number_text),
            parse_coordinate_token(value.array[1].number_text),
        };
    }
    if (value.type == hullbatch::json_min::Value::Type::Object) {
        const auto* x = value.find("x");
        const auto* y = value.find("y");
        if (x == nullptr || y == nullptr ||
            x->type != hullbatch::json_min::Value::Type::Number ||
            y->type != hullbatch::json_min::Value::Type::Number) {
            throw std::invalid_argument("JSON point must contain numeric x and y");
        }
        return {parse_coordinate_token(x->number_text),
                parse_coordinate_token(y->number_text)};
    }
    throw std::invalid_argument("JSON point must be [x, y] or {x, y}");
}

std::vector<CliBatch> parse_line_batches(const std::string& text,
                                       const Options& default_options) {
    std::istringstream input(text);
    uint64_t batch_count = 0;
    if (!(input >> batch_count)) {
        throw std::invalid_argument("line input must start with batch count");
    }
    std::vector<CliBatch> batches;
    batches.reserve(static_cast<size_t>(batch_count));
    for (uint64_t batch_index = 0; batch_index < batch_count; ++batch_index) {
        uint64_t point_count = 0;
        if (!(input >> point_count)) {
            throw std::invalid_argument("missing point count for batch " +
                                         std::to_string(batch_index));
        }
        CliBatch batch;
        batch.options = default_options;
        batch.points.reserve(static_cast<size_t>(point_count));
        for (uint64_t i = 0; i < point_count; ++i) {
            std::string x_text;
            std::string y_text;
            if (!(input >> x_text >> y_text)) {
                throw std::invalid_argument("missing coordinate in batch " +
                                            std::to_string(batch_index));
            }
            batch.points.push_back(
                {parse_coordinate_token(x_text), parse_coordinate_token(y_text)});
        }
        batches.push_back(std::move(batch));
    }
    return batches;
}

std::vector<CliBatch> parse_json_batches(const std::string& text,
                                        const Options& default_options) {
    hullbatch::json_min::Parser parser(text);
    hullbatch::json_min::Value root = parser.parse();

    std::vector<const hullbatch::json_min::Value*> batch_values;
    if (root.type == hullbatch::json_min::Value::Type::Object) {
        if (const auto* batches = root.find("batches");
            batches != nullptr &&
            batches->type == hullbatch::json_min::Value::Type::Array) {
            for (const auto& batch : batches->array) {
                batch_values.push_back(&batch);
            }
        } else if (root.find("points") != nullptr) {
            batch_values.push_back(&root);
        } else {
            throw std::invalid_argument(
                "JSON root must contain \"batches\" or a \"points\" array");
        }
    } else if (root.type == hullbatch::json_min::Value::Type::Array) {
        for (const auto& batch : root.array) {
            batch_values.push_back(&batch);
        }
    } else {
        throw std::invalid_argument("JSON root must be an object or array");
    }

    std::vector<CliBatch> batches;
    batches.reserve(batch_values.size());
    for (const auto* batch_value : batch_values) {
        if (batch_value->type != hullbatch::json_min::Value::Type::Object) {
            throw std::invalid_argument("each JSON batch must be an object");
        }
        const auto* points_value = batch_value->find("points");
        if (points_value == nullptr ||
            points_value->type != hullbatch::json_min::Value::Type::Array) {
            throw std::invalid_argument("JSON batch must contain a points array");
        }
        CliBatch batch;
        batch.options = options_from_json(*batch_value, default_options);
        batch.points.reserve(points_value->array.size());
        for (const auto& point_value : points_value->array) {
            batch.points.push_back(point_from_json(point_value));
        }
        batches.push_back(std::move(batch));
    }
    return batches;
}

template <class T>
HullResult run_typed_batch(const CliBatch& batch) {
    std::vector<Point<T>> points;
    points.reserve(batch.points.size());
    for (const CliPoint& point : batch.points) {
        if constexpr (std::is_same_v<T, int64_t>) {
            if (!point.x.exact_integer || !point.y.exact_integer) {
                throw std::logic_error("integer dispatch received a non-integer coordinate");
            }
            points.push_back({point.x.integer_value, point.y.integer_value});
        } else {
            points.push_back({static_cast<T>(point.x.real_value),
                              static_cast<T>(point.y.real_value)});
        }
    }
    return hullbatch::compute_hull(points, batch.options);
}

HullResult run_cli_batch(const CliBatch& batch) {
    bool all_exact_integers = true;
    for (const CliPoint& point : batch.points) {
        if (!point.x.exact_integer || !point.y.exact_integer) {
            all_exact_integers = false;
            break;
        }
    }
    const bool use_indexed_in_place =
        all_exact_integers &&
        batch.options.collinear == CollinearMode::StrictVertices &&
        batch.options.duplicates == DuplicateMode::LowestId;

    if (use_indexed_in_place) {
        std::vector<hullbatch::IndexedPoint<int64_t>> records;
        records.reserve(batch.points.size());
        for (uint32_t id = 0; id < batch.points.size(); ++id) {
            const CliPoint& point = batch.points[id];
            records.push_back(
                {point.x.integer_value, point.y.integer_value, id});
        }

        HullResult result;
        result.input_count = static_cast<uint32_t>(records.size());
        if (records.empty()) {
            result.empty = true;
            return result;
        }

        size_t unique_count = 0;
        result.ids = hullbatch::compute_strict_hull_ids_in_place((records),
                                                                 &unique_count);
        result.unique_count = static_cast<uint32_t>(unique_count);
        result.degenerate = result.ids.size() <= 2;

        long double area2 = 0.0L;
        if (records.size() >= 3) {
            for (size_t i = 0; i < records.size(); ++i) {
                const hullbatch::IndexedPoint<int64_t>& current = records[i];
                const hullbatch::IndexedPoint<int64_t>& next =
                    records[(i + 1) % records.size()];
                area2 += static_cast<long double>(current.x) *
                             static_cast<long double>(next.y) -
                         static_cast<long double>(current.y) *
                             static_cast<long double>(next.x);
            }
        }
        result.twice_area = area2 < 0 ? -area2 : area2;
        return result;
    }

    if (all_exact_integers) {
        return run_typed_batch<int64_t>(batch);
    }
    return run_typed_batch<long double>(batch);
}

std::string render_line(size_t batch_index, const HullResult& result) {
    std::ostringstream output;
    output << batch_index << ' ' << result.ids.size();
    for (uint32_t id : result.ids) {
        output << ' ' << id;
    }
    output << '\n';
    return output.str();
}

std::string render_json(const std::vector<CliBatch>& batches,
                       const std::vector<HullResult>& results) {
    std::ostringstream output;
    output << "{\"batches\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        const HullResult& result = results[i];
        const Options& options = batches[i].options;
        output << "{\"batch\":" << i
               << ",\"mode\":\""
               << (options.collinear == CollinearMode::StrictVertices
                       ? "strict"
                       : "boundary")
               << "\",\"duplicates\":\""
               << (options.duplicates == DuplicateMode::LowestId
                       ? "lowest"
                       : "all")
               << "\",\"input_count\":" << result.input_count
               << ",\"unique_count\":" << result.unique_count
               << ",\"empty\":" << (result.empty ? "true" : "false")
               << ",\"degenerate\":" << (result.degenerate ? "true" : "false")
               << ",\"twice_area\":"
               << std::setprecision(24) << result.twice_area
               << ",\"count\":" << result.ids.size() << ",\"ids\":[";
        for (size_t j = 0; j < result.ids.size(); ++j) {
            if (j != 0) {
                output << ',';
            }
            output << result.ids[j];
        }
        output << "]}";
    }
    output << "]}\n";
    return output.str();
}

void print_help(std::ostream& output) {
    output <<
        "hull_batch - deterministic batch convex hull processor\n\n"
        "Usage:\n"
        "  hull_batch [options] < input.txt\n"
        "  hull_batch --input batches.json --output result.json --output-format json\n\n"
        "Line input:\n"
        "  B\n"
        "  n1 x1 y1 x2 y2 ...\n"
        "  n2 x1 y1 ...\n\n"
        "JSON input:\n"
        "  {\"batches\":[{\"points\":[[x,y], ...], \"mode\":\"strict|boundary\",\n"
        "               \"duplicates\":\"lowest|all\"}]}\n\n"
        "Options:\n"
        "  -i, --input PATH          Read input from PATH (default stdin)\n"
        "  -o, --output PATH         Write output to PATH (default stdout)\n"
        "      --input-format FMT    auto, line, or json (default auto)\n"
        "      --output-format FMT  line or json (default matches input)\n"
        "      --mode MODE           strict (default) or boundary\n"
        "      --duplicates MODE     lowest (default) or all\n"
        "  -h, --help                Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string input_path;
        std::string output_path;
        std::string input_format = "auto";
        std::string output_format;
        Options options;

        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            auto require_value = [&](const std::string& name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + name);
                }
                return argv[++i];
            };
            if (argument == "-h" || argument == "--help") {
                print_help(std::cout);
                return 0;
            } else if (argument == "-i" || argument == "--input") {
                input_path = require_value(argument);
            } else if (argument == "-o" || argument == "--output") {
                output_path = require_value(argument);
            } else if (argument == "--input-format") {
                input_format = require_value(argument);
            } else if (argument == "--output-format" || argument == "--format") {
                output_format = require_value(argument);
            } else if (argument == "--mode") {
                const std::string value = require_value(argument);
                if (value == "strict" || value == "vertices") {
                    options.collinear = CollinearMode::StrictVertices;
                } else if (value == "boundary" || value == "all") {
                    options.collinear = CollinearMode::AllBoundary;
                } else {
                    throw std::invalid_argument("unknown mode: " + value);
                }
            } else if (argument == "--duplicates") {
                const std::string value = require_value(argument);
                if (value == "lowest" || value == "first") {
                    options.duplicates = DuplicateMode::LowestId;
                } else if (value == "all" || value == "all_ids") {
                    options.duplicates = DuplicateMode::AllIds;
                } else {
                    throw std::invalid_argument("unknown duplicate policy: " + value);
                }
            } else {
                throw std::invalid_argument("unknown argument: " + argument);
            }
        }

        std::ifstream input_file;
        std::istream* input = &std::cin;
        if (!input_path.empty()) {
            input_file.open(input_path, std::ios::binary);
            if (!input_file) {
                throw std::runtime_error("cannot open input file: " + input_path);
            }
            input = &input_file;
        }
        const std::string text = read_all(*input);

        if (input_format == "auto") {
            const std::string trimmed = trim_copy(text);
            input_format = (!trimmed.empty() &&
                            (trimmed.front() == '{' || trimmed.front() == '['))
                               ? "json"
                               : "line";
        }
        if (input_format != "line" && input_format != "json") {
            throw std::invalid_argument("input format must be auto, line, or json");
        }
        if (output_format.empty()) {
            output_format = (input_format == "json") ? "json" : "line";
        }
        if (output_format != "line" && output_format != "json") {
            throw std::invalid_argument("output format must be line or json");
        }

        std::vector<CliBatch> batches =
            (input_format == "json")
                ? parse_json_batches(text, options)
                : parse_line_batches(text, options);

        std::vector<HullResult> results;
        results.reserve(batches.size());
        for (const CliBatch& batch : batches) {
            results.push_back(run_cli_batch(batch));
        }

        std::ofstream output_file;
        std::ostream* output = &std::cout;
        if (!output_path.empty()) {
            output_file.open(output_path, std::ios::binary | std::ios::trunc);
            if (!output_file) {
                throw std::runtime_error("cannot open output file: " + output_path);
            }
            output = &output_file;
        }

        if (output_format == "json") {
            *output << render_json(batches, results);
        } else {
            for (size_t i = 0; i < results.size(); ++i) {
                *output << render_line(i, results[i]);
            }
        }
        if (!output_path.empty()) {
            output_file.close();
            if (!output_file) {
            throw std::runtime_error("failed to close output file: " + output_path);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hull_batch: " << error.what() << '\n';
        return 1;
    }
}
