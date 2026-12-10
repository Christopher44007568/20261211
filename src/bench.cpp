#include "bencode/bencode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct ProfileReport {
    std::string name;
    uint64_t input_bytes = 0;
    int rounds = 0;
    std::vector<double> elapsed_seconds;
    std::vector<double> throughput_mbps;
    double median_mbps = 0.0;
    double best_mbps = 0.0;
    double worst_mbps = 0.0;
    double gate_mbps = 250.0;
    bool parse_ok = true;
    std::string error_code;
    uint64_t error_offset = 0;
    bool gate_passed = false;
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    if (values.empty()) {
        return 0.0;
    }
    std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[middle];
    }
    return (values[middle - 1] + values[middle]) / 2.0;
}

std::string make_mixed_workload(uint64_t records, uint64_t payload_bytes) {
    std::string data;
    data.reserve(static_cast<std::size_t>(records * (payload_bytes + 96U)) + 2U);
    data.push_back('l');

    for (uint64_t record = 0; record < records; ++record) {
        data.push_back('d');

        data += "2:id";
        data.push_back('i');
        data += std::to_string(record);
        data.push_back('e');

        std::string payload;
        payload.resize(static_cast<std::size_t>(payload_bytes));
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<char>((record * 131U + static_cast<uint64_t>(i) * 17U +
                                            static_cast<uint64_t>(i >> 3)) & 0xFFU);
        }
        data += "7:payload";
        data += std::to_string(payload.size());
        data.push_back(':');
        data += payload;

        data += "5:score";
        data.push_back('i');
        data.push_back('-');
        data += std::to_string((record % 1000U) + 1U);
        data.push_back('e');

        std::string tag = "tag-";
        tag += std::to_string(record);
        data += "3:tag";
        data += std::to_string(tag.size());
        data.push_back(':');
        data += tag;

        data.push_back('e');
    }

    data.push_back('e');
    return data;
}

std::string make_large_string_workload(uint64_t payload_bytes) {
    std::string payload;
    payload.resize(static_cast<std::size_t>(payload_bytes));
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<char>((static_cast<uint64_t>(i) * 31U + (i >> 7)) & 0xFFU);
    }

    std::string data;
    data.reserve(payload.size() + 24U);
    data += std::to_string(payload.size());
    data.push_back(':');
    data += payload;
    return data;
}

ProfileReport run_profile(const std::string& name, const std::string& data, int rounds, double gate_mbps) {
    ProfileReport report;
    report.name = name;
    report.input_bytes = data.size();
    report.rounds = rounds;
    report.gate_mbps = gate_mbps;

    bencode::Options options;
    bencode::ParseResult warmup = bencode::parse_string(data, options);
    if (!warmup.ok) {
        report.parse_ok = false;
        report.error_code = warmup.error.code_name();
        report.error_offset = warmup.error.offset;
        return report;
    }

    volatile uint64_t sink = 0;
    for (int round = 0; round < rounds; ++round) {
        auto start = std::chrono::steady_clock::now();
        bencode::ParseResult result = bencode::parse_string(data, options);
        auto stop = std::chrono::steady_clock::now();
        if (!result.ok) {
            report.parse_ok = false;
            report.error_code = result.error.code_name();
            report.error_offset = result.error.offset;
            return report;
        }
        sink += result.document.values + result.document.root.range.end;

        double seconds = std::chrono::duration<double>(stop - start).count();
        double mbps = static_cast<double>(data.size()) / seconds / 1'000'000.0;
        report.elapsed_seconds.push_back(seconds);
        report.throughput_mbps.push_back(mbps);
    }

    report.median_mbps = median(report.throughput_mbps);
    report.best_mbps = *std::max_element(report.throughput_mbps.begin(), report.throughput_mbps.end());
    report.worst_mbps = *std::min_element(report.throughput_mbps.begin(), report.throughput_mbps.end());
    report.gate_passed = report.median_mbps >= gate_mbps;
    (void)sink;
    return report;
}

std::string format_double(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.3f", value);
    return buffer;
}

std::string profile_json(const ProfileReport& report) {
    std::string json = "    {\n";
    json += "      \"name\": \"" + report.name + "\",\n";
    json += "      \"input_bytes\": " + std::to_string(report.input_bytes) + ",\n";
    json += "      \"rounds\": " + std::to_string(report.rounds) + ",\n";
    json += "      \"parse_ok\": " + std::string(report.parse_ok ? "true" : "false") + ",\n";
    if (!report.parse_ok) {
        json += "      \"error_code\": \"" + report.error_code + "\",\n";
        json += "      \"error_offset\": " + std::to_string(report.error_offset) + ",\n";
    }
    json += "      \"elapsed_seconds\": [";
    for (std::size_t i = 0; i < report.elapsed_seconds.size(); ++i) {
        if (i) json += ", ";
        json += format_double(report.elapsed_seconds[i]);
    }
    json += "],\n      \"throughput_mbps\": [";
    for (std::size_t i = 0; i < report.throughput_mbps.size(); ++i) {
        if (i) json += ", ";
        json += format_double(report.throughput_mbps[i]);
    }
    json += "],\n";
    json += "      \"median_mbps\": " + format_double(report.median_mbps) + ",\n";
    json += "      \"best_mbps\": " + format_double(report.best_mbps) + ",\n";
    json += "      \"worst_mbps\": " + format_double(report.worst_mbps) + ",\n";
    json += "      \"gate_mbps\": " + format_double(report.gate_mbps) + ",\n";
    json += "      \"gate_passed\": " + std::string(report.gate_passed ? "true" : "false") + "\n";
    json += "    }";
    return json;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t records = 65536;
    uint64_t payload_bytes = 1024;
    uint64_t large_bytes = 64ULL * 1024ULL * 1024ULL;
    int rounds = 5;
    double gate_mbps = 250.0;
    std::string output_path;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto next_value = [&](const std::string& prefix) -> std::string {
            if (argument.rfind(prefix, 0) != 0) {
                return {};
            }
            return argument.substr(prefix.size());
        };

        if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: bencode-bench [--records=N] [--payload-bytes=N] "
                         "[--large-bytes=N] [--rounds=N] [--gate-mbps=N] [--output=PATH]\n";
            return 0;
        } else if (argument.rfind("--records=", 0) == 0) {
            try {
                records = std::stoull(next_value("--records="));
            } catch (...) {
                std::cerr << "invalid --records\n";
                return 2;
            }
        } else if (argument.rfind("--payload-bytes=", 0) == 0) {
            try {
                payload_bytes = std::stoull(next_value("--payload-bytes="));
            } catch (...) {
                std::cerr << "invalid --payload-bytes\n";
                return 2;
            }
        } else if (argument.rfind("--large-bytes=", 0) == 0) {
            try {
                large_bytes = std::stoull(next_value("--large-bytes="));
            } catch (...) {
                std::cerr << "invalid --large-bytes\n";
                return 2;
            }
        } else if (argument.rfind("--rounds=", 0) == 0) {
            try {
                rounds = std::stoi(next_value("--rounds="));
            } catch (...) {
                std::cerr << "invalid --rounds\n";
                return 2;
            }
        } else if (argument.rfind("--gate-mbps=", 0) == 0) {
            try {
                gate_mbps = std::stod(next_value("--gate-mbps="));
            } catch (...) {
                std::cerr << "invalid --gate-mbps\n";
                return 2;
            }
        } else if (argument.rfind("--output=", 0) == 0) {
            output_path = next_value("--output=");
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            return 2;
        }
    }

    if (rounds <= 0) {
        std::cerr << "--rounds must be positive\n";
        return 2;
    }

    std::string mixed_data = make_mixed_workload(records, payload_bytes);
    ProfileReport mixed = run_profile("mixed-ordered-dicts", mixed_data, rounds, gate_mbps);
    mixed_data.clear();
    mixed_data.shrink_to_fit();

    std::string large_data = make_large_string_workload(large_bytes);
    ProfileReport large = run_profile("single-binary-string", large_data, rounds, gate_mbps);
    large_data.clear();
    large_data.shrink_to_fit();

    constexpr std::size_t kProbeDepth = 2048;
    std::string open_frames(kProbeDepth, 'l');
    bencode::StreamParser probe;
    probe.feed(open_frames.data(), open_frames.size());
    std::size_t active_bytes = probe.active_container_bytes();
    bool memory_passed = active_bytes < 128U * 1024U;

    bool passed = mixed.parse_ok && large.parse_ok && mixed.gate_passed && large.gate_passed &&
                  memory_passed;

    std::string json = "{\n";
    json += "  \"tool\": \"bencode-bench\",\n";
    json += "  \"gate_mbps\": " + format_double(gate_mbps) + ",\n";
    json += "  \"memory\": {\n";
    json += "    \"probe_depth\": " + std::to_string(kProbeDepth) + ",\n";
    json += "    \"active_container_bytes\": " + std::to_string(active_bytes) + ",\n";
    json += "    \"limit_bytes\": 131072,\n";
    json += "    \"passed\": " + std::string(memory_passed ? "true" : "false") + "\n";
    json += "  },\n";
    json += "  \"profiles\": [\n";
    json += profile_json(mixed);
    json += ",\n";
    json += profile_json(large);
    json += "\n  ],\n";
    json += "  \"passed\": " + std::string(passed ? "true" : "false") + "\n";
    json += "}\n";

    std::cout << json;
    if (!output_path.empty()) {
        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            std::cerr << "cannot write report: " << output_path << '\n';
            return 73;
        }
        output << json;
    }
    return passed ? 0 : 1;
}
