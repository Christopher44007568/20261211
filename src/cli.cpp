#include "bencode/bencode.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(std::ostream& out) {
    out << "Usage:\n"
        << "  bencode parse <path|- > [options]\n"
        << "\n"
        << "Options:\n"
        << "  --pretty                 Pretty-print JSON.\n"
        << "  --chunk-size=<bytes>     Streaming read chunk size (default 65536).\n"
        << "  --max-depth=<n>          Maximum container depth (default 2048).\n"
        << "  --reject-duplicates      Reject repeated dictionary keys.\n"
        << "  --allow-leading-zero     Accept non-canonical integer leading zeros.\n"
        << "  --help                   Show this help.\n";
}

bool parse_u64_option(const std::string& value, uint64_t* output) {
    if (value.empty()) {
        return false;
    }
    try {
        std::size_t consumed = 0;
        unsigned long long parsed = std::stoull(value, &consumed, 10);
        if (consumed != value.size()) {
            return false;
        }
        *output = static_cast<uint64_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

int run_parse(int argc, char** argv) {
    if (argc < 3) {
        print_usage(std::cerr);
        return 2;
    }

    std::string path = argv[2];
    bencode::Options options;
    bool pretty = false;
    std::size_t chunk_size = 64U * 1024U;

    for (int i = 3; i < argc; ++i) {
        std::string argument = argv[i];
        if (argument == "--help" || argument == "-h") {
            print_usage(std::cout);
            return 0;
        }
        if (argument == "--pretty") {
            pretty = true;
            continue;
        }
        if (argument == "--reject-duplicates") {
            options.reject_duplicate_keys = true;
            continue;
        }
        if (argument == "--allow-leading-zero") {
            options.strict_integer_encoding = false;
            continue;
        }
        if (argument.rfind("--chunk-size=", 0) == 0) {
            uint64_t value = 0;
            if (!parse_u64_option(argument.substr(std::strlen("--chunk-size=")), &value) ||
                value == 0 || value > (1ULL << 30)) {
                std::cerr << "invalid --chunk-size\n";
                return 2;
            }
            chunk_size = static_cast<std::size_t>(value);
            continue;
        }
        if (argument.rfind("--max-depth=", 0) == 0) {
            uint64_t value = 0;
            if (!parse_u64_option(argument.substr(std::strlen("--max-depth=")), &value) ||
                value == 0 || value > 1'000'000) {
                std::cerr << "invalid --max-depth\n";
                return 2;
            }
            options.max_depth = static_cast<std::size_t>(value);
            continue;
        }
        std::cerr << "unknown argument: " << argument << '\n';
        print_usage(std::cerr);
        return 2;
    }

    std::istream* input = &std::cin;
    std::ifstream file;
    if (path != "-") {
        file.open(path, std::ios::binary);
        if (!file) {
            std::cerr << "cannot open input file: " << path << '\n';
            return 66;
        }
        input = &file;
    }

    bencode::TreeBuilder builder;
    bencode::StreamParser parser(options, &builder);
    std::vector<char> buffer(chunk_size);
    bool feed_ok = true;

    while (*input) {
        input->read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        std::streamsize count = input->gcount();
        if (count > 0) {
            if (!parser.feed(buffer.data(), static_cast<std::size_t>(count))) {
                feed_ok = false;
                break;
            }
        }
        if (input->eof()) {
            break;
        }
        if (input->fail() && !input->eof()) {
            std::cerr << "failed reading input\n";
            return 74;
        }
    }

    if (feed_ok && !parser.finish()) {
        feed_ok = false;
    }

    if (!feed_ok) {
        std::cout << bencode::error_to_json(parser.error(), pretty) << '\n';
        return 2;
    }

    bencode::Document document = builder.take_document();
    document.bytes_consumed = parser.stats().bytes_fed;
    document.max_depth = parser.stats().max_depth;
    document.values = parser.stats().values_emitted;
    std::cout << bencode::document_to_json(document, pretty) << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "parse") == 0) {
        return run_parse(argc, argv);
    }
    if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        print_usage(std::cout);
        return 0;
    }
    print_usage(std::cerr);
    return 2;
}
