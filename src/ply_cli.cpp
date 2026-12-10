#include "plystream/plystream.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <vector>

namespace plystream {
namespace {

std::string json_escape(std::string_view value) {
    std::string result;
    result.reserve(value.size() + 8);
    for (const unsigned char byte : value) {
        switch (byte) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (byte < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", byte);
                    result += buffer;
                } else {
                    result.push_back(static_cast<char>(byte));
                }
        }
    }
    return result;
}

const char* encoding_name(Encoding encoding) {
    switch (encoding) {
        case Encoding::Ascii: return "ascii";
        case Encoding::BinaryLittleEndian: return "binary_little_endian";
        case Encoding::BinaryBigEndian: return "binary_big_endian";
    }
    return "unknown";
}

std::string format_number(double value, int precision = 3) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}

uint64_t file_size(const std::string& path) {
    struct stat status {};
    if (stat(path.c_str(), &status) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(status.st_size);
}

class FaceIndexCollector final : public RecordSink {
public:
    std::vector<std::vector<uint64_t>> faces;

    void on_list_begin(
        const Element& element,
        const Property& property,
        uint64_t /*record_index*/,
        uint64_t list_length) override {
        active_ = is_face_index_property(element, property);
        if (active_) {
            faces.emplace_back();
            faces.back().reserve(static_cast<size_t>(list_length));
        }
    }

    void on_list_item(
        const Element& element,
        const Property& property,
        uint64_t /*record_index*/,
        uint64_t /*item_index*/,
        const Value& value) override {
        if (active_ && is_face_index_property(element, property)) {
            faces.back().push_back(value.unsigned_integer());
        }
    }

    void on_list_end(
        const Element& /*element*/,
        const Property& /*property*/,
        uint64_t /*record_index*/,
        uint64_t /*list_length*/) override {
        active_ = false;
    }

private:
    bool active_ = false;
};

void print_error_json(const ParseError& error) {
    std::cout << "{\"ok\":false,\"error\":{"
              << "\"code\":\"" << json_escape(error.code) << "\","
              << "\"message\":\"" << json_escape(error.message) << "\","
              << "\"offset\":" << error.offset << "}}\n";
}

void print_check_json(
    const std::string& path,
    const ParseResult& result,
    const FaceIndexCollector* faces) {
    const StreamStats& stats = result.stats;
    std::cout << "{\n";
    std::cout << "  \"ok\": true,\n";
    std::cout << "  \"file\": \"" << json_escape(path) << "\",\n";
    std::cout << "  \"format\": \"" << encoding_name(result.header.encoding) << "\",\n";
    std::cout << "  \"version\": \"" << json_escape(result.header.version) << "\",\n";
    std::cout << "  \"header_end_offset\": " << result.header.header_end_offset << ",\n";

    std::cout << "  \"comments\": [";
    for (size_t i = 0; i < result.header.comments.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << '"' << json_escape(result.header.comments[i]) << '"';
    }
    std::cout << "],\n";

    std::cout << "  \"elements\": [\n";
    for (size_t element_index = 0; element_index < result.header.elements.size();
         ++element_index) {
        const Element& element = result.header.elements[element_index];
        std::cout << "    {\"name\":\"" << json_escape(element.name) << "\","
                  << "\"count\":" << element.count << ",\"properties\":[";
        for (size_t property_index = 0; property_index < element.properties.size();
             ++property_index) {
            const Property& property = element.properties[property_index];
            if (property_index != 0) std::cout << ',';
            std::cout << '{';
            std::cout << "\"name\":\"" << json_escape(property.name) << "\",";
            if (property.is_list) {
                std::cout << "\"kind\":\"list\","
                          << "\"count_type\":\"" << type_name(property.count_type) << "\","
                          << "\"item_type\":\"" << type_name(property.value_type) << "\"";
            } else {
                std::cout << "\"kind\":\"scalar\","
                          << "\"type\":\"" << type_name(property.value_type) << "\","
                          << "\"width\":" << property.scalar_width();
            }
            std::cout << '}';
        }
        std::cout << "]}";
        if (element_index + 1 != result.header.elements.size()) std::cout << ',';
        std::cout << '\n';
    }
    std::cout << "  ],\n";

    std::cout << "  \"stats\": {\n";
    std::cout << "    \"records\": " << stats.records << ",\n";
    std::cout << "    \"scalar_values\": " << stats.scalar_values << ",\n";
    std::cout << "    \"lists\": " << stats.lists << ",\n";
    std::cout << "    \"list_items\": " << stats.list_items << ",\n";
    std::cout << "    \"face_index_count\": " << stats.face_index_count << ",\n";
    if (stats.face_index_count != 0) {
        std::cout << "    \"face_index_min\": " << stats.face_index_min << ",\n";
        std::cout << "    \"face_index_max\": " << stats.face_index_max << ",\n";
    }
    std::cout << "    \"face_bounds_checked\": "
              << (stats.face_bounds_checked ? "true" : "false") << ",\n";
    std::cout << "    \"data_fingerprint\": \"" << std::hex << std::setw(16)
              << std::setfill('0') << stats.data_fingerprint << std::dec << "\",\n";
    std::cout << "    \"face_index_fingerprint\": \"" << std::hex << std::setw(16)
              << std::setfill('0') << stats.face_index_fingerprint << std::dec << "\"\n";
    std::cout << "  },\n";

    std::cout << "  \"resource\": {\n";
    std::cout << "    \"stream_state_bytes\": " << stats.stream_state_bytes << ",\n";
    std::cout << "    \"state_limit_bytes\": " << 1024ULL * 1024ULL << ",\n";
    std::cout << "    \"within_limit\": "
              << (stats.stream_state_bytes < 1024ULL * 1024ULL ? "true" : "false") << "\n";
    std::cout << "  }";

    if (faces != nullptr) {
        std::cout << ",\n  \"face_indices\": [";
        for (size_t i = 0; i < faces->faces.size(); ++i) {
            if (i != 0) std::cout << ',';
            std::cout << '[';
            for (size_t j = 0; j < faces->faces[i].size(); ++j) {
                if (j != 0) std::cout << ',';
                std::cout << faces->faces[i][j];
            }
            std::cout << ']';
        }
        std::cout << ']';
    }

    std::cout << "\n}\n";
}

void print_check_text(const std::string& path, const ParseResult& result) {
    std::cout << "PLY stream check\n";
    std::cout << "file: " << path << '\n';
    std::cout << "format: " << encoding_name(result.header.encoding) << " "
              << result.header.version << '\n';
    std::cout << "header_end_offset: " << result.header.header_end_offset << '\n';
    for (const Element& element : result.header.elements) {
        std::cout << "element " << element.name << " count=" << element.count << '\n';
        for (const Property& property : element.properties) {
            if (property.is_list) {
                std::cout << "  list " << property.name << " count_type="
                          << type_name(property.count_type) << " item_type="
                          << type_name(property.value_type) << '\n';
            } else {
                std::cout << "  scalar " << property.name << " type="
                          << type_name(property.value_type) << " width="
                          << property.scalar_width() << '\n';
            }
        }
    }
    const StreamStats& stats = result.stats;
    std::cout << "records=" << stats.records << " scalar_values=" << stats.scalar_values
              << " lists=" << stats.lists << " list_items=" << stats.list_items << '\n';
    std::cout << "face_indices=" << stats.face_index_count
              << " bounds_checked=" << (stats.face_bounds_checked ? "yes" : "no") << '\n';
    std::cout << "face_index_fingerprint=" << std::hex << std::setw(16)
              << std::setfill('0') << stats.face_index_fingerprint << std::dec << '\n';
    std::cout << "stream_state_bytes=" << stats.stream_state_bytes << '\n';
}

std::string option_value(const std::vector<std::string>& args, const std::string& name) {
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == name && i + 1 < args.size()) {
            return args[i + 1];
        }
    }
    return {};
}

int run_check(const std::vector<std::string>& args) {
    std::string path;
    size_t buffer_kib = 64;
    bool json_output = true;
    bool emit_faces = false;
    Options options;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--json") {
            json_output = true;
        } else if (arg == "--text") {
            json_output = false;
        } else if (arg == "--emit-faces") {
            emit_faces = true;
        } else if (arg == "--no-face-bounds") {
            options.validate_face_bounds = false;
        } else if (arg == "--allow-trailing") {
            options.reject_trailing_bytes = false;
        } else if (arg == "--buffer-kib" && i + 1 < args.size()) {
            buffer_kib = static_cast<size_t>(std::stoull(args[++i]));
        } else if (!arg.rfind("--", 0)) {
            std::cerr << "unknown check option: " << arg << '\n';
            return 2;
        } else if (path.empty()) {
            path = arg;
        } else {
            std::cerr << "unexpected positional argument: " << arg << '\n';
            return 2;
        }
    }

    if (path.empty()) {
        std::cerr << "usage: plystream check <file.ply> [--json|--text] "
                     "[--emit-faces] [--buffer-kib N] [--no-face-bounds] "
                     "[--allow-trailing]\n";
        return 2;
    }
    options.buffer_size = std::max<size_t>(4096, buffer_kib * 1024);

    FaceIndexCollector collector;
    try {
        ParseResult result =
            parse_file(path, emit_faces ? &collector : nullptr, options);
        if (json_output) {
            print_check_json(path, result, emit_faces ? &collector : nullptr);
        } else {
            print_check_text(path, result);
        }
        return 0;
    } catch (const PlyException& error) {
        print_error_json(error.error());
        return 2;
    } catch (const std::exception& error) {
        print_error_json(ParseError{"InternalError", error.what(), 0});
        return 1;
    }
}

void put_u32_le(uint8_t* destination, uint32_t value) {
    destination[0] = static_cast<uint8_t>(value);
    destination[1] = static_cast<uint8_t>(value >> 8);
    destination[2] = static_cast<uint8_t>(value >> 16);
    destination[3] = static_cast<uint8_t>(value >> 24);
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool generate_benchmark_file(
    const std::string& path,
    uint64_t vertex_count,
    uint64_t face_count) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        return false;
    }

    std::fprintf(file,
                 "ply\n"
                 "format binary_little_endian 1.0\n"
                 "comment plystream deterministic throughput workload\n"
                 "element vertex %llu\n"
                 "property float x\n"
                 "property float y\n"
                 "property float z\n"
                 "property uchar red\n"
                 "property uchar green\n"
                 "property uchar blue\n"
                 "property int marker\n"
                 "element face %llu\n"
                 "property list uchar int vertex_indices\n"
                 "end_header\n",
                 static_cast<unsigned long long>(vertex_count),
                 static_cast<unsigned long long>(face_count));

    uint8_t vertex_record[19] = {};
    for (uint64_t i = 0; i < vertex_count; ++i) {
        const float coordinate = static_cast<float>((i % 1000U) - 500U) * 0.01F;
        put_u32_le(vertex_record + 0, float_bits(coordinate));
        put_u32_le(vertex_record + 4, float_bits(coordinate * 0.5F));
        put_u32_le(vertex_record + 8, float_bits(coordinate * -0.25F));
        vertex_record[12] = static_cast<uint8_t>(i % 256U);
        vertex_record[13] = static_cast<uint8_t>((i / 7U) % 256U);
        vertex_record[14] = static_cast<uint8_t>((i / 13U) % 256U);
        put_u32_le(vertex_record + 15, static_cast<uint32_t>(i));
        if (std::fwrite(vertex_record, 1, sizeof(vertex_record), file) !=
            sizeof(vertex_record)) {
            std::fclose(file);
            return false;
        }
    }

    uint8_t face_record[13] = {};
    face_record[0] = 3;
    for (uint64_t i = 0; i < face_count; ++i) {
        const uint64_t base = (3ULL * i) % std::max<uint64_t>(1, vertex_count);
        put_u32_le(face_record + 1, static_cast<uint32_t>(base % vertex_count));
        put_u32_le(face_record + 5,
                   static_cast<uint32_t>((base + 1) % vertex_count));
        put_u32_le(face_record + 9,
                   static_cast<uint32_t>((base + 2) % vertex_count));
        if (std::fwrite(face_record, 1, sizeof(face_record), file) !=
            sizeof(face_record)) {
            std::fclose(file);
            return false;
        }
    }

    return std::fclose(file) == 0;
}

int run_bench(const std::vector<std::string>& args) {
    std::string path = option_value(args, "--path");
    std::string generate_path = option_value(args, "--generate");
    std::string report_path = option_value(args, "--report");
    size_t runs = 5;
    size_t warmup = 1;
    double gate_mbps = 200.0;
    size_t buffer_kib = 64;
    uint64_t vertex_count = 3'000'000;
    uint64_t face_count = 6'000'000;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next = [&]() -> std::string { return i + 1 < args.size() ? args[++i] : ""; };
        if (arg == "--path") { path = next(); }
        else if (arg == "--generate") { generate_path = next(); }
        else if (arg == "--report") { report_path = next(); }
        else if (arg == "--runs") { runs = static_cast<size_t>(std::stoull(next())); }
        else if (arg == "--warmup") { warmup = static_cast<size_t>(std::stoull(next())); }
        else if (arg == "--gate-mbps") { gate_mbps = std::stod(next()); }
        else if (arg == "--buffer-kib") { buffer_kib = static_cast<size_t>(std::stoull(next())); }
        else if (arg == "--vertices") { vertex_count = std::stoull(next()); }
        else if (arg == "--faces") { face_count = std::stoull(next()); }
        else if (arg == "--help" || arg == "-h") {
            std::cout << "usage: plystream bench --path <file.ply> [options]\n"
                         "       plystream bench --generate <file.ply> "
                         "[--vertices N --faces N] [options]\n";
            return 0;
        } else {
            std::cerr << "unknown bench option: " << arg << '\n';
            return 2;
        }
    }

    if (!generate_path.empty()) {
        if (!generate_benchmark_file(generate_path, vertex_count, face_count)) {
            std::cerr << "failed to generate benchmark file: " << generate_path << '\n';
            return 1;
        }
        path = generate_path;
    }
    if (path.empty()) {
        std::cerr << "bench requires --path or --generate\n";
        return 2;
    }
    if (runs == 0) {
        std::cerr << "bench --runs must be at least 1\n";
        return 2;
    }
    if (!generate_path.empty() && face_count != 0 && vertex_count == 0) {
        std::cerr << "bench --vertices must be positive when --faces is positive\n";
        return 2;
    }

    Options options;
    options.buffer_size = std::max<size_t>(4096, buffer_kib * 1024);
    const uint64_t bytes = file_size(path);
    if (bytes == 0) {
        std::cerr << "bench file is missing or empty: " << path << '\n';
        return 2;
    }

    ParseResult warmup_result;
    for (size_t i = 0; i < warmup; ++i) {
        warmup_result = parse_file(path, nullptr, options);
    }

    std::vector<double> seconds;
    std::vector<double> mb_per_second;
    uint64_t stream_state_bytes = 0;
    uint64_t face_index_count = 0;
    uint64_t face_fingerprint = 0;
    uint64_t data_fingerprint = 0;

    for (size_t run = 0; run < runs; ++run) {
        const auto start = std::chrono::steady_clock::now();
        ParseResult result = parse_file(path, nullptr, options);
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(stop - start).count();
        seconds.push_back(elapsed);
        mb_per_second.push_back(static_cast<double>(bytes) / elapsed / 1'000'000.0);
        stream_state_bytes = result.stats.stream_state_bytes;
        face_index_count = result.stats.face_index_count;
        face_fingerprint = result.stats.face_index_fingerprint;
        data_fingerprint = result.stats.data_fingerprint;
        if (run > 0 &&
            (result.stats.face_index_fingerprint != face_fingerprint ||
             result.stats.data_fingerprint != data_fingerprint)) {
            std::cerr << "benchmark parse fingerprints are not stable across runs\n";
            return 1;
        }
    }

    std::vector<double> sorted_throughput = mb_per_second;
    std::sort(sorted_throughput.begin(), sorted_throughput.end());
    const double best = sorted_throughput.back();
    const double median = sorted_throughput[sorted_throughput.size() / 2];
    const double worst = sorted_throughput.front();

    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    const bool state_ok = stream_state_bytes < 1024ULL * 1024ULL;
    const bool throughput_ok = median >= gate_mbps;
    const bool passed = state_ok && throughput_ok;

    std::ostringstream report;
    report << "{\n";
    report << "  \"ok\": " << (passed ? "true" : "false") << ",\n";
    report << "  \"path\": \"" << json_escape(path) << "\",\n";
    report << "  \"bytes\": " << bytes << ",\n";
    report << "  \"runs\": " << runs << ",\n";
    report << "  \"warmup_runs\": " << warmup << ",\n";
    report << "  \"seconds\": [";
    for (size_t i = 0; i < seconds.size(); ++i) {
        if (i) report << ", ";
        report << format_number(seconds[i], 6);
    }
    report << "],\n";
    report << "  \"mb_per_second\": [";
    for (size_t i = 0; i < mb_per_second.size(); ++i) {
        if (i) report << ", ";
        report << format_number(mb_per_second[i], 2);
    }
    report << "],\n";
    report << "  \"best_mb_per_second\": " << format_number(best, 2) << ",\n";
    report << "  \"median_mb_per_second\": " << format_number(median, 2) << ",\n";
    report << "  \"worst_mb_per_second\": " << format_number(worst, 2) << ",\n";
    report << "  \"gate_mbps\": " << format_number(gate_mbps, 0) << ",\n";
    report << "  \"throughput_passed\": " << (throughput_ok ? "true" : "false") << ",\n";
    report << "  \"stream_state_bytes\": " << stream_state_bytes << ",\n";
    report << "  \"state_limit_bytes\": " << 1024ULL * 1024ULL << ",\n";
    report << "  \"state_passed\": " << (state_ok ? "true" : "false") << ",\n";
    report << "  \"max_rss_kib\": " << usage.ru_maxrss << ",\n";
    report << "  \"face_index_count\": " << face_index_count << ",\n";
    report << "  \"face_index_fingerprint\": \"" << std::hex << std::setw(16)
           << std::setfill('0') << face_fingerprint << std::dec << "\",\n";
    report << "  \"data_fingerprint\": \"" << std::hex << std::setw(16)
           << std::setfill('0') << data_fingerprint << std::dec << "\"\n";
    report << "}\n";

    const std::string report_text = report.str();
    std::cout << report_text;
    if (!report_path.empty()) {
        std::ofstream output(report_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            std::cerr << "cannot write report: " << report_path << '\n';
            return 1;
        }
        output << report_text;
        if (!output) {
            std::cerr << "failed to write report: " << report_path << '\n';
            return 1;
        }
    }
    return passed ? 0 : 3;
}

void print_usage() {
    std::cout <<
        "plystream — strict streaming PLY parser\n\n"
        "Usage:\n"
        "  plystream check <file.ply> [--json|--text] [--emit-faces]\n"
        "      [--buffer-kib N] [--no-face-bounds] [--allow-trailing]\n"
        "  plystream bench --path <file.ply> [--runs N] [--gate-mbps 200]\n"
        "      [--report artifacts/benchmark-report.json]\n"
        "  plystream bench --generate <file.ply> --vertices N --faces N ...\n";
}

}  // namespace
}  // namespace plystream

int main(int argc, char** argv) {
    if (argc < 2) {
        plystream::print_usage();
        return 2;
    }
    const std::string command = argv[1];
    std::vector<std::string> arguments;
    arguments.reserve(static_cast<size_t>(argc - 2));
    for (int i = 2; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
    }

    if (command == "check" || command == "parse") {
        return plystream::run_check(arguments);
    }
    if (command == "bench") {
        return plystream::run_bench(arguments);
    }
    if (command == "help" || command == "--help" || command == "-h") {
        plystream::print_usage();
        return 0;
    }
    std::cerr << "unknown command: " << command << '\n';
    plystream::print_usage();
    return 2;
}
