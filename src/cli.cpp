#include "robust_regression.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) {
            return nullptr;
        }
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string text) : text_(std::move(text)) {}

    JsonValue parse() {
        skipWhitespace();
        JsonValue value = parseValue();
        skipWhitespace();
        if (position_ != text_.size()) {
            throw std::runtime_error("unexpected trailing JSON content");
        }
        return value;
    }

private:
    std::string text_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error("JSON parse error at offset " +
                                 std::to_string(position_) + ": " + message);
    }

    char peek() const {
        if (position_ >= text_.size()) {
            throw std::runtime_error("unexpected end of JSON");
        }
        return text_[position_];
    }

    void advance() { ++position_; }

    void skipWhitespace() {
        while (position_ < text_.size() &&
               std::isspace(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }

    void expect(char expected) {
        if (peek() != expected) {
            fail(std::string("expected '") + expected + "'");
        }
        advance();
    }

    JsonValue parseValue() {
        skipWhitespace();
        const char current = peek();
        if (current == '{') {
            return parseObject();
        }
        if (current == '[') {
            return parseArray();
        }
        if (current == '"') {
            JsonValue value;
            value.type = JsonValue::Type::String;
            value.string = parseString();
            return value;
        }
        if (current == 't' || current == 'f') {
            return parseBool();
        }
        if (current == 'n') {
            parseLiteral("null");
            return JsonValue{};
        }
        return parseNumber();
    }

    void parseLiteral(const char* literal) {
        const std::size_t length = std::strlen(literal);
        if (text_.compare(position_, length, literal) != 0) {
            fail("invalid JSON literal");
        }
        position_ += length;
    }

    JsonValue parseBool() {
        JsonValue value;
        value.type = JsonValue::Type::Bool;
        if (peek() == 't') {
            parseLiteral("true");
            value.boolean = true;
        } else {
            parseLiteral("false");
            value.boolean = false;
        }
        return value;
    }

    std::string parseString() {
        expect('"');
        std::string result;
        while (true) {
            const char current = peek();
            if (current == '"') {
                advance();
                return result;
            }
            if (current == '\\') {
                advance();
                const char escape = peek();
                advance();
                switch (escape) {
                case '"': result.push_back('"'); break;
                case '\\': result.push_back('\\'); break;
                case '/': result.push_back('/'); break;
                case 'b': result.push_back('\b'); break;
                case 'f': result.push_back('\f'); break;
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                case 'u': {
                    if (position_ + 4 > text_.size()) {
                        fail("invalid unicode escape");
                    }
                    const unsigned code = static_cast<unsigned>(
                        std::stoul(text_.substr(position_, 4), nullptr, 16));
                    position_ += 4;
                    if (code < 0x80) {
                        result.push_back(static_cast<char>(code));
                    } else if (code < 0x800) {
                        result.push_back(static_cast<char>(0xc0 | (code >> 6)));
                        result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
                    } else {
                        result.push_back(static_cast<char>(0xe0 | (code >> 12)));
                        result.push_back(
                            static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
                        result.push_back(
                            static_cast<char>(0x80 | (code & 0x3f)));
                    }
                    break;
                }
                default: fail("invalid string escape");
                }
            } else {
                result.push_back(current);
                advance();
            }
        }
    }

    JsonValue parseNumber() {
        const std::size_t start = position_;
        if (peek() == '-' || peek() == '+') {
            advance();
        }
        while (position_ < text_.size()) {
            const char current = text_[position_];
            if ((current >= '0' && current <= '9') || current == '.' ||
                current == 'e' || current == 'E' || current == '+' ||
                current == '-') {
                ++position_;
            } else {
                break;
            }
        }
        const std::string token = text_.substr(start, position_ - start);
        if (token.empty() || token == "-" || token == "+") {
            fail("invalid number");
        }
        JsonValue value;
        value.type = JsonValue::Type::Number;
        value.number = std::strtod(token.c_str(), nullptr);
        return value;
    }

    JsonValue parseArray() {
        expect('[');
        JsonValue value;
        value.type = JsonValue::Type::Array;
        skipWhitespace();
        if (peek() == ']') {
            advance();
            return value;
        }
        while (true) {
            value.array.push_back(parseValue());
            skipWhitespace();
            const char separator = peek();
            if (separator == ',') {
                advance();
                skipWhitespace();
            } else if (separator == ']') {
                advance();
                return value;
            } else {
                fail("expected ',' or ']' in array");
            }
        }
    }

    JsonValue parseObject() {
        expect('{');
        JsonValue value;
        value.type = JsonValue::Type::Object;
        skipWhitespace();
        if (peek() == '}') {
            advance();
            return value;
        }
        while (true) {
            skipWhitespace();
            if (peek() != '"') {
                fail("expected object key string");
            }
            const std::string key = parseString();
            skipWhitespace();
            expect(':');
            value.object[key] = parseValue();
            skipWhitespace();
            const char separator = peek();
            if (separator == ',') {
                advance();
            } else if (separator == '}') {
                advance();
                return value;
            } else {
                fail("expected ',' or '}' in object");
            }
        }
    }
};

struct Dataset {
    int n = 0;
    int d = 0;
    std::vector<double> X;
    std::vector<double> y;
};

bool isNumberToken(const std::string& token) {
    if (token.empty()) {
        return false;
    }
    char* end = nullptr;
    std::strtod(token.c_str(), &end);
    return end != token.c_str() && *end == '\0';
}

std::vector<std::string> splitDelimited(const std::string& line, char delimiter) {
    std::vector<std::string> fields;
    std::string field;
    for (char current : line) {
        if (current == delimiter) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(current);
        }
    }
    fields.push_back(field);
    return fields;
}

std::vector<std::string> splitWhitespace(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream stream(line);
    std::string field;
    while (stream >> field) {
        fields.push_back(field);
    }
    return fields;
}

void loadCsv(const std::string& path, Dataset& dataset) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open input file: " + path);
    }
    std::string line;
    bool header_skipped = false;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        char delimiter = ',';
        if (line.find('\t') != std::string::npos &&
            line.find(',') == std::string::npos) {
            delimiter = '\t';
        }
        std::vector<std::string> fields =
            delimiter == ',' ? splitDelimited(line, ',')
                              : splitDelimited(line, delimiter);
        if (delimiter == '\t') {
            for (auto& field : fields) {
                std::size_t first = field.find_first_not_of(" \t");
                std::size_t last = field.find_last_not_of(" \t");
                if (first == std::string::npos) {
                    field.clear();
                } else {
                    field = field.substr(first, last - first + 1);
                }
            }
        }
        if (fields.size() == 1) {
            fields = splitWhitespace(line);
        }
        if (fields.empty()) {
            continue;
        }
        if (!header_skipped && !isNumberToken(fields.front())) {
            header_skipped = true;
            continue;
        }
        header_skipped = true;
        if (fields.size() < 1) {
            throw std::runtime_error("CSV row has no columns");
        }
        const int columns = static_cast<int>(fields.size());
        const int row_d = columns - 1;
        if (dataset.n == 0) {
            dataset.d = row_d;
        } else if (dataset.d != row_d) {
            throw std::runtime_error("CSV rows have inconsistent column counts");
        }
        for (int j = 0; j < row_d; ++j) {
            dataset.X.push_back(std::strtod(fields[static_cast<std::size_t>(j)].c_str(),
                                           nullptr));
        }
        dataset.y.push_back(std::strtod(fields.back().c_str(), nullptr));
        ++dataset.n;
    }
}

void applyOptionJson(const JsonValue& object, rr::Options& options) {
    if (const JsonValue* value = object.find("coverage_fraction");
        value != nullptr && value->type == JsonValue::Type::Number) {
        options.coverage_fraction = value->number;
    }
    if (const JsonValue* value = object.find("seed_budget");
        value != nullptr && value->type == JsonValue::Type::Number) {
        options.seed_budget = static_cast<int>(value->number);
    }
    if (const JsonValue* value = object.find("max_refinements");
        value != nullptr && value->type == JsonValue::Type::Number) {
        options.max_refinements = static_cast<int>(value->number);
    }
    if (const JsonValue* value = object.find("polish_rounds");
        value != nullptr && value->type == JsonValue::Type::Number) {
        options.polish_rounds = static_cast<int>(value->number);
    }
    if (const JsonValue* value = object.find("coefficient_tolerance");
        value != nullptr && value->type == JsonValue::Type::Number) {
        options.coefficient_tolerance = value->number;
    }
    if (const JsonValue* value = object.find("return_residuals");
        value != nullptr && value->type == JsonValue::Type::Bool) {
        options.return_residuals = value->boolean;
    }
}

void loadJson(const std::string& path, Dataset& dataset, rr::Options& options,
              int explicit_d) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open input file: " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    JsonParser parser(buffer.str());
    JsonValue root = parser.parse();
    if (root.type != JsonValue::Type::Object) {
        throw std::runtime_error("JSON input must be an object");
    }

    if (const JsonValue* options_value = root.find("options");
        options_value != nullptr && options_value->type == JsonValue::Type::Object) {
        applyOptionJson(*options_value, options);
    }
    applyOptionJson(root, options);

    const JsonValue* X = root.find("X");
    if (X == nullptr) {
        X = root.find("x");
    }
    if (X == nullptr) {
        X = root.find("design_matrix");
    }
    const JsonValue* y = root.find("y");
    if (y == nullptr) {
        y = root.find("target");
    }
    if (y == nullptr || y->type != JsonValue::Type::Array) {
        throw std::runtime_error("JSON input requires a y/target array");
    }

    dataset.y.reserve(y->array.size());
    for (const JsonValue& value : y->array) {
        if (value.type != JsonValue::Type::Number) {
            throw std::runtime_error("y must contain numbers");
        }
        dataset.y.push_back(value.number);
    }
    dataset.n = static_cast<int>(dataset.y.size());

    if (X != nullptr && X->type == JsonValue::Type::Array && !X->array.empty()) {
        if (X->array.front().type == JsonValue::Type::Array) {
            dataset.d = static_cast<int>(X->array.front().array.size());
            for (const JsonValue& row : X->array) {
                if (row.type != JsonValue::Type::Array ||
                    static_cast<int>(row.array.size()) != dataset.d) {
                    throw std::runtime_error("X rows must have equal lengths");
                }
                for (const JsonValue& value : row.array) {
                    if (value.type != JsonValue::Type::Number) {
                        throw std::runtime_error("X must contain numbers");
                    }
                    dataset.X.push_back(value.number);
                }
            }
            if (static_cast<int>(X->array.size()) != dataset.n) {
                throw std::runtime_error("X and y have different row counts");
            }
        } else if (X->array.front().type == JsonValue::Type::Number) {
            if (explicit_d <= 0) {
                throw std::runtime_error("flat X requires --d or a d field");
            }
            dataset.d = explicit_d;
            dataset.X.reserve(X->array.size());
            for (const JsonValue& value : X->array) {
                dataset.X.push_back(value.number);
            }
            if (static_cast<int>(dataset.X.size()) != dataset.n * dataset.d) {
                throw std::runtime_error("flat X length is not n*d");
            }
        } else {
            throw std::runtime_error("unsupported X JSON shape");
        }
    } else if (explicit_d > 0) {
        dataset.d = explicit_d;
    } else if (const JsonValue* d_value = root.find("d");
               d_value != nullptr && d_value->type == JsonValue::Type::Number) {
        dataset.d = static_cast<int>(d_value->number);
    }

    if (const JsonValue* n_value = root.find("n");
        n_value != nullptr && n_value->type == JsonValue::Type::Number) {
        const int declared_n = static_cast<int>(n_value->number);
        if (declared_n != dataset.n) {
            throw std::runtime_error("declared n does not match y length");
        }
    }
    if (dataset.n == 0 && dataset.d == 0 && explicit_d > 0) {
        dataset.d = explicit_d;
    }
}

std::string numberJson(double value) {
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

std::string integerArrayJson(const std::vector<int>& values) {
    std::ostringstream stream;
    stream << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            stream << ',';
        }
        stream << values[i];
    }
    stream << ']';
    return stream.str();
}

std::string doubleArrayJson(const std::vector<double>& values) {
    std::ostringstream stream;
    stream << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            stream << ',';
        }
        stream << numberJson(values[i]);
    }
    stream << ']';
    return stream.str();
}

std::string maskString(const std::vector<std::uint8_t>& mask) {
    std::string result;
    result.reserve(mask.size());
    for (std::uint8_t value : mask) {
        result.push_back(value == 0 ? '0' : '1');
    }
    return result;
}

std::string resultJson(const rr::Result& result) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"ok\": " << (result.status == rr::Status::Ok ||
                              result.status == rr::Status::EmptyMatrix ? "true" : "false")
        << ",\n";
    out << "  \"status\": \"" << rr::statusName(result.status) << "\",\n";
    out << "  \"status_code\": " << static_cast<int>(result.status) << ",\n";
    out << "  \"message\": \"" << result.message << "\",\n";
    out << "  \"n\": " << result.n << ",\n";
    out << "  \"d\": " << result.d << ",\n";
    out << "  \"h\": " << result.h << ",\n";
    out << "  \"coefficients\": " << doubleArrayJson(result.coefficients) << ",\n";
    out << "  \"objective\": " << numberJson(result.objective) << ",\n";
    out << "  \"objective_mean\": " << numberJson(result.objective_mean) << ",\n";
    out << "  \"robust_scale\": " << numberJson(result.robust_scale) << ",\n";
    out << "  \"diagnostic_threshold\": " << numberJson(result.diagnostic_threshold)
        << ",\n";
    out << "  \"scale_floor_used\": " << (result.scale_floor_used ? "true" : "false")
        << ",\n";
    out << "  \"inlier_indices\": " << integerArrayJson(result.inlier_indices) << ",\n";
    out << "  \"inlier_mask\": \"" << maskString(result.inlier_mask) << "\",\n";
    out << "  \"seeds_evaluated\": " << result.seeds_evaluated << ",\n";
    out << "  \"selected_seed\": " << result.selected_seed << ",\n";
    out << "  \"max_cstep_rounds\": " << result.max_cstep_rounds << ",\n";
    out << "  \"total_cstep_rounds\": " << result.total_cstep_rounds << ",\n";
    out << "  \"auxiliary_bytes\": " << result.auxiliary_bytes << ",\n";
    if (!result.residuals.empty()) {
        out << "  \"residuals\": " << doubleArrayJson(result.residuals) << ",\n";
    }
    out << "  \"algorithm\": \"deterministic-lts-cstep-v1\"\n";
    out << "}\n";
    return out.str();
}

void printUsage() {
    std::cerr <<
        "Usage: rr_cli fit --input DATA.(csv|json) --output RESULT.json "
        "[--checkpoint STATE.rrcp] [--resume] "
        "[--coverage-fraction 0.5] [--seed-budget 128] "
        "[--max-refinements 32] [--d D] [--crash-after-seed K]\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string command;
    std::string input_path;
    std::string output_path;
    std::string checkpoint_path;
    bool resume = false;
    int explicit_d = 0;
    int crash_after_seed = -1;
    rr::Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto nextValue = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << '\n';
                std::exit(2);
            }
            return argv[++i];
        };
        if (argument == "fit" || argument == "run") {
            command = "fit";
        } else if (argument == "--input" || argument == "-i") {
            input_path = nextValue("--input");
        } else if (argument == "--output" || argument == "-o") {
            output_path = nextValue("--output");
        } else if (argument == "--checkpoint" || argument == "-c") {
            checkpoint_path = nextValue("--checkpoint");
        } else if (argument == "--resume") {
            resume = true;
        } else if (argument == "--d") {
            explicit_d = std::atoi(nextValue("--d").c_str());
        } else if (argument == "--coverage-fraction") {
            options.coverage_fraction = std::atof(nextValue("--coverage-fraction").c_str());
        } else if (argument == "--seed-budget") {
            options.seed_budget = std::atoi(nextValue("--seed-budget").c_str());
        } else if (argument == "--max-refinements") {
            options.max_refinements = std::atoi(nextValue("--max-refinements").c_str());
        } else if (argument == "--polish-rounds") {
            options.polish_rounds = std::atoi(nextValue("--polish-rounds").c_str());
        } else if (argument == "--coefficient-tolerance") {
            options.coefficient_tolerance = std::atof(nextValue("--coefficient-tolerance").c_str());
        } else if (argument == "--return-residuals") {
            options.return_residuals = true;
        } else if (argument == "--crash-after-seed") {
            crash_after_seed = std::atoi(nextValue("--crash-after-seed").c_str());
        } else if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            printUsage();
            return 2;
        }
    }

    if (command != "fit" || input_path.empty() || output_path.empty()) {
        printUsage();
        return 2;
    }
    if (crash_after_seed >= 0 && checkpoint_path.empty()) {
        std::cerr << "--crash-after-seed requires --checkpoint\n";
        return 2;
    }

    try {
        Dataset dataset;
        if (input_path.size() >= 5 &&
            input_path.compare(input_path.size() - 5, 5, ".json") == 0) {
            loadJson(input_path, dataset, options, explicit_d);
        } else {
            loadCsv(input_path, dataset);
            if (explicit_d > 0 && dataset.d == 0) {
                dataset.d = explicit_d;
            }
        }

        std::vector<double> X;
        std::vector<double> y;
        if (dataset.n == 0) {
            X.clear();
            y.clear();
        } else {
            X = std::move(dataset.X);
            y = std::move(dataset.y);
        }
        const int n = dataset.n;
        const int d = dataset.d;

        if (n == 0 || d == 0) {
            rr::Result result;
            rr::Status direct_status = rr::fitRobustLinear(
                X.data(), n, d, y.data(), options, result);
            const std::string json = resultJson(result);
            if (output_path == "-") {
                std::cout << json;
            } else {
                std::ofstream out(output_path, std::ios::trunc);
                if (!out) {
                    std::cerr << "cannot write output: " << output_path << '\n';
                    return 2;
                }
                out << json;
            }
            return direct_status == rr::Status::Ok ||
                           direct_status == rr::Status::EmptyMatrix
                       ? 0
                       : 1;
        }

        rr::Options session_options = options;
        rr::CheckpointState checkpoint;
        bool have_checkpoint = false;
        if (resume) {
            if (checkpoint_path.empty()) {
                std::cerr << "--resume requires --checkpoint\n";
                return 2;
            }
            rr::Status read_status = rr::readCheckpoint(checkpoint_path, checkpoint);
            if (read_status != rr::Status::Ok) {
                std::cerr << "cannot read checkpoint " << checkpoint_path
                          << ": " << rr::statusName(read_status) << '\n';
                return 2;
            }
            session_options = checkpoint.options;
            have_checkpoint = true;
        }

        rr::RobustFitSession session(X.data(), n, d, y.data(), session_options);
        rr::Status initialize_status = session.initialize();
        if (initialize_status != rr::Status::Ok) {
            rr::Result failed;
            failed.status = initialize_status;
            failed.message = rr::statusName(initialize_status);
            std::string json = resultJson(failed);
            if (output_path == "-") {
                std::cout << json;
            } else {
                std::ofstream out(output_path, std::ios::trunc);
                out << json;
            }
            return initialize_status == rr::Status::EmptyMatrix ? 0 : 1;
        }

        if (have_checkpoint) {
            rr::Status restore_status = session.restoreCheckpointState(checkpoint);
            if (restore_status != rr::Status::Ok) {
                std::cerr << "checkpoint does not match input or options: "
                          << rr::statusName(restore_status) << '\n';
                return 2;
            }
        } else if (!checkpoint_path.empty()) {
            rr::CheckpointState initial = session.checkpointState();
            rr::Status write_status = rr::writeCheckpoint(checkpoint_path, initial);
            if (write_status != rr::Status::Ok) {
                std::cerr << "cannot write initial checkpoint\n";
                return 2;
            }
        }

        while (session.runNextSeed()) {
            if (!checkpoint_path.empty()) {
                rr::CheckpointState state = session.checkpointState();
                rr::Status write_status = rr::writeCheckpoint(checkpoint_path, state);
                if (write_status != rr::Status::Ok) {
                    std::cerr << "cannot update checkpoint\n";
                    return 2;
                }
                if (crash_after_seed >= 0 && state.next_seed == crash_after_seed) {
                    std::cerr << "simulated interruption after seed "
                              << crash_after_seed << '\n';
                    std::cerr.flush();
                    std::_Exit(137);
                }
            }
        }

        rr::Result result;
        session.finish(result);
        if (!checkpoint_path.empty() && result.status == rr::Status::Ok) {
            rr::CheckpointState completed = session.checkpointState();
            completed.completed = true;
            rr::Status write_status = rr::writeCheckpoint(checkpoint_path, completed);
            if (write_status != rr::Status::Ok) {
                std::cerr << "cannot write completed checkpoint\n";
                return 2;
            }
        }

        const std::string json = resultJson(result);
        if (output_path == "-") {
            std::cout << json;
        } else {
            std::ofstream out(output_path, std::ios::trunc);
            if (!out) {
                std::cerr << "cannot write output: " << output_path << '\n';
                return 2;
            }
            out << json;
            if (!out) {
                std::cerr << "failed writing output: " << output_path << '\n';
                return 2;
            }
        }
        return result.status == rr::Status::Ok ||
                       result.status == rr::Status::EmptyMatrix
                   ? 0
                   : 1;
    } catch (const std::exception& error) {
        std::cerr << "rr_cli: " << error.what() << '\n';
        return 2;
    }
}
