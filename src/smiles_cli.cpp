#include "smiles/smiles.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

using smiles::BondDirection;
using smiles::BondType;
using smiles::EventSink;
using smiles::ParseResult;
using smiles::StreamParser;

std::string json_quote(std::string_view value) {
    std::string result;
    result.push_back('"');
    for (unsigned char c : value) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    result += buffer;
                } else {
                    result.push_back(static_cast<char>(c));
                }
        }
    }
    result.push_back('"');
    return result;
}

std::string read_all_stdin() {
    std::ostringstream buffer;
    buffer << std::cin.rdbuf();
    return buffer.str();
}

std::string read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input file: " + path);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

void print_help(std::ostream& out) {
    out <<
        "smiles-stream: incremental SMILES graph parser\n\n"
        "Usage:\n"
        "  smiles_cli parse [--smiles TEXT | --file PATH | stdin]\n"
        "                  [--chunk-size N] [--pretty]\n"
        "  smiles_cli batch [--file PATH | stdin]\n"
        "  smiles_cli bench [--bytes N] [--rounds N] [--chunk-size N]\n"
        "                  [--gate-mbps N] [--state-limit N] [--output PATH]\n"
        "  smiles_cli version\n";
}

int command_parse(const std::vector<std::string>& args) {
    std::string smiles_text;
    std::string file_path;
    bool have_smiles = false;
    std::size_t chunk_size = 0;
    bool pretty = false;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--smiles") {
            if (++i >= args.size()) throw std::runtime_error("--smiles requires a value");
            smiles_text = args[i];
            have_smiles = true;
        } else if (arg == "--file") {
            if (++i >= args.size()) throw std::runtime_error("--file requires a path");
            file_path = args[i];
        } else if (arg == "--chunk-size") {
            if (++i >= args.size()) throw std::runtime_error("--chunk-size requires a value");
            chunk_size = static_cast<std::size_t>(std::stoull(args[i]));
        } else if (arg == "--pretty") {
            pretty = true;
        } else if (arg == "--help" || arg == "-h") {
            print_help(std::cout);
            return 0;
        } else {
            throw std::runtime_error("unknown parse argument: " + arg);
        }
    }

    if (!file_path.empty()) smiles_text = read_file(file_path);
    else if (!have_smiles) {
        smiles_text = read_all_stdin();
    }

    const smiles::Options options;
    ParseResult result = chunk_size == 0
                             ? smiles::parse_smiles(smiles_text, options)
                             : smiles::parse_smiles_chunks(smiles_text, chunk_size, options);
    std::cout << smiles::parse_result_to_json(result, pretty) << '\n';
    return result.ok ? 0 : 1;
}

int command_batch(const std::vector<std::string>& args) {
    std::string file_path;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--file") {
            if (++i >= args.size()) throw std::runtime_error("--file requires a path");
            file_path = args[i];
        } else if (args[i] == "--help" || args[i] == "-h") {
            print_help(std::cout);
            return 0;
        } else {
            throw std::runtime_error("unknown batch argument: " + args[i]);
        }
    }

    std::istream* input = &std::cin;
    std::ifstream file;
    if (!file_path.empty()) {
        file.open(file_path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open batch file: " + file_path);
        input = &file;
    }

    std::string line;
    while (std::getline(*input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        ParseResult result = smiles::parse_smiles(line);
        std::cout << "{\"input\":" << json_quote(line)
                  << ",\"result\":" << smiles::parse_result_to_json(result, false) << "}\n";
    }
    return 0;
}

class BenchmarkSink final : public EventSink {
public:
    uint64_t atoms = 0;
    uint64_t bonds = 0;
    uint64_t rings = 0;
    uint64_t molecules = 0;

    void on_atom(const smiles::AtomRecord&) override {
        ++atoms;
    }

    void on_bond(const smiles::BondRecord&) override {
        ++bonds;
    }

    void on_ring(const smiles::RingRecord&) override {
        ++rings;
    }

    void on_molecule(const smiles::MoleculeRecord&) override { ++molecules; }
};

std::string make_workload(uint64_t target_bytes) {
    static const std::vector<std::string> templates = {
        "C1CC(C(=O)[13N+]([O-])O)CC1",
        "c1ccc([C@@H](O)[14C](=O)[O-])cc1",
        "C%10CC%10",
        "CC(C)(C)c1ccc(Cl)cc1",
        "[13CH3][N+](C)(C)C",
        "C/C=C\\C(=O)O",
        "c1cc[nH]c1",
        "C1=CC=CC=C1",
        "[235U]O[2H]",
        "[O-].[Na+]",
        "[Cl-].[NH4+]",
        "C1CC1C1CC1",
        "O=C(O)c1ccccc1",
        "FC(F)(F)c1ccc(Br)cc1",
    };

    std::string payload;
    payload.reserve(static_cast<std::size_t>(target_bytes + 128));
    bool first = true;
    std::size_t template_index = 0;
    while (payload.size() < target_bytes) {
        const std::string& molecule = templates[template_index++ % templates.size()];
        if (!first) payload.push_back('.');
        payload += molecule;
        first = false;
    }
    return payload;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int command_bench(const std::vector<std::string>& args) {
    uint64_t target_bytes = 120000000;
    int rounds = 7;
    std::size_t chunk_size = 65536;
    double gate_mbps = 100.0;
    std::size_t state_limit = 65536;
    std::string output_path;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next_value = [&]() -> std::string {
            if (++i >= args.size()) throw std::runtime_error("bench argument requires a value");
            return args[i];
        };
        if (arg == "--bytes") target_bytes = std::stoull(next_value());
        else if (arg == "--rounds") rounds = std::stoi(next_value());
        else if (arg == "--chunk-size") chunk_size = static_cast<std::size_t>(std::stoull(next_value()));
        else if (arg == "--gate-mbps") gate_mbps = std::stod(next_value());
        else if (arg == "--state-limit") state_limit = static_cast<std::size_t>(std::stoull(next_value()));
        else if (arg == "--output") output_path = next_value();
        else if (arg == "--help" || arg == "-h") {
            print_help(std::cout);
            return 0;
        } else {
            throw std::runtime_error("unknown bench argument: " + arg);
        }
    }
    if (rounds <= 0 || chunk_size == 0) throw std::runtime_error("rounds and chunk size must be positive");

    const std::string payload = make_workload(target_bytes);
    const smiles::Options options;
    std::vector<double> seconds;
    std::vector<double> mbps;
    uint64_t state_bytes = 0;
    uint64_t max_rss_kib = 0;
    BenchmarkSink final_sink;

    auto run_round = [&]() -> bool {
        BenchmarkSink sink;
        StreamParser parser(sink, options);
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t offset = 0; offset < payload.size(); offset += chunk_size) {
            const std::size_t length = std::min(chunk_size, payload.size() - offset);
            if (!parser.feed(std::string_view(payload.data() + offset, length))) {
                std::cerr << "benchmark parse failed: " << parser.error().to_json() << '\n';
                return false;
            }
        }
        if (!parser.finish()) {
            std::cerr << "benchmark finish failed: " << parser.error().to_json() << '\n';
            return false;
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(end - start).count();
        seconds.push_back(elapsed);
        mbps.push_back(static_cast<double>(payload.size()) / 1'000'000.0 / elapsed);
        state_bytes = parser.syntax_state_bytes();
        final_sink = sink;
        struct rusage usage;
        if (getrusage(RUSAGE_SELF, &usage) == 0) max_rss_kib = static_cast<uint64_t>(usage.ru_maxrss);
        return true;
    };

    if (!run_round()) return 1;  // warmup
    seconds.clear();
    mbps.clear();
    for (int round = 0; round < rounds; ++round) {
        if (!run_round()) return 1;
    }

    const double median_mbps = median(mbps);
    const double best_mbps = *std::max_element(mbps.begin(), mbps.end());
    const bool throughput_passed = median_mbps >= gate_mbps;
    const bool state_passed = state_bytes <= state_limit;

    std::ostringstream report;
    report << "{\n";
    report << "  \"ok\": " << (throughput_passed && state_passed ? "true" : "false") << ",\n";
    report << "  \"input_bytes\": " << payload.size() << ",\n";
    report << "  \"rounds\": " << rounds << ",\n";
    report << "  \"warmup_runs\": 1,\n";
    report << "  \"chunk_size\": " << chunk_size << ",\n";
    report << "  \"seconds\": [";
    for (std::size_t i = 0; i < seconds.size(); ++i)
        report << (i ? ", " : "") << std::fixed << std::setprecision(6) << seconds[i];
    report << "],\n";
    report << "  \"mb_per_second\": [";
    for (std::size_t i = 0; i < mbps.size(); ++i)
        report << (i ? ", " : "") << std::fixed << std::setprecision(2) << mbps[i];
    report << "],\n";
    report << "  \"median_mb_per_second\": " << std::fixed << std::setprecision(2) << median_mbps << ",\n";
    report << "  \"best_mb_per_second\": " << std::fixed << std::setprecision(2) << best_mbps << ",\n";
    report << "  \"gate_mbps\": " << std::fixed << std::setprecision(2) << gate_mbps << ",\n";
    report << "  \"throughput_passed\": " << (throughput_passed ? "true" : "false") << ",\n";
    report << "  \"parser_state_bytes\": " << state_bytes << ",\n";
    report << "  \"state_limit_bytes\": " << state_limit << ",\n";
    report << "  \"state_passed\": " << (state_passed ? "true" : "false") << ",\n";
    report << "  \"max_rss_kib\": " << max_rss_kib << ",\n";
    report << "  \"atom_count\": " << final_sink.atoms << ",\n";
    report << "  \"bond_count\": " << final_sink.bonds << ",\n";
    report << "  \"ring_count\": " << final_sink.rings << ",\n";
    report << "  \"molecule_count\": " << final_sink.molecules << ",\n";
    uint64_t benchmark_fingerprint = 1469598103934665603ULL;
    benchmark_fingerprint ^= final_sink.atoms * 1099511628211ULL;
    benchmark_fingerprint ^= final_sink.bonds * 1099511628211ULL + 1;
    benchmark_fingerprint ^= final_sink.rings * 1099511628211ULL + 2;
    benchmark_fingerprint ^= final_sink.molecules * 1099511628211ULL + 3;
    char fingerprint_hex[17];
    std::snprintf(fingerprint_hex, sizeof(fingerprint_hex), "%016llx",
                  static_cast<unsigned long long>(benchmark_fingerprint));
    report << "  \"fingerprint\": \"" << fingerprint_hex << "\"\n";
    report << "}\n";

    const std::string report_text = report.str();
    if (!output_path.empty()) {
        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write report: " + output_path);
        output << report_text;
    }
    std::cout << report_text;
    return throughput_passed && state_passed ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
            print_help(std::cout);
            return argc < 2 ? 2 : 0;
        }
        const std::string command = argv[1];
        std::vector<std::string> args;
        for (int i = 2; i < argc; ++i) args.emplace_back(argv[i]);
        if (command == "parse") return command_parse(args);
        if (command == "batch") return command_batch(args);
        if (command == "bench") return command_bench(args);
        if (command == "version") {
            std::cout << "smiles-stream 1.0.0\n";
            return 0;
        }
        std::cerr << "unknown command: " << command << '\n';
        print_help(std::cerr);
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "smiles-cli: " << e.what() << '\n';
        return 2;
    }
}
