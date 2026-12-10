#include "bencode/bencode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace bencode;

namespace {

int g_checks = 0;
int g_failures = 0;

int diagnostic_value(ErrorCode code) {
    return static_cast<int>(code);
}

int diagnostic_value(Type type) {
    return static_cast<int>(type);
}

template <typename T>
const T& diagnostic_value(const T& value) {
    return value;
}

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(condition)) {                                                                    \
            ++g_failures;                                                                      \
            std::cerr << "CHECK failed: " << #condition << " at " << __FILE__ << ':'            \
                      << __LINE__ << '\n';                                                     \
        }                                                                                      \
    } while (0)

#define CHECK_EQ(actual, expected)                                                             \
    do {                                                                                       \
        auto actual_value = (actual);                                                          \
        auto expected_value = (expected);                                                      \
        ++g_checks;                                                                            \
        if (!(actual_value == expected_value)) {                                                \
            ++g_failures;                                                                      \
            std::cerr << "CHECK_EQ failed: " << #actual << " == " << #expected << " at "      \
                      << __FILE__ << ':' << __LINE__ << " ("                                  \
                      << diagnostic_value(actual_value) << " != "                              \
                      << diagnostic_value(expected_value) << ")\n";                          \
        }                                                                                      \
    } while (0)

ParseResult parse_chunks(const std::string& data, const Options& options, std::size_t chunk_size) {
    TreeBuilder builder;
    StreamParser parser(options, &builder);

    std::size_t offset = 0;
    while (offset < data.size()) {
        std::size_t size = std::min(chunk_size, data.size() - offset);
        if (!parser.feed(data.data() + offset, size)) {
            break;
        }
        offset += size;
    }
    bool finished = parser.finish();
    ParseResult result;
    result.stats = parser.stats();
    result.error = parser.error();
    result.ok = finished && parser.ok();
    if (result.ok) {
        result.document = builder.take_document();
        result.document.bytes_consumed = result.stats.bytes_fed;
        result.document.max_depth = result.stats.max_depth;
        result.document.values = result.stats.values_emitted;
    }
    return result;
}

ParseResult parse_cuts(const std::string& data, const Options& options,
                       const std::vector<std::size_t>& cuts) {
    TreeBuilder builder;
    StreamParser parser(options, &builder);

    std::size_t previous = 0;
    for (std::size_t cut : cuts) {
        if (cut <= previous || cut > data.size()) {
            continue;
        }
        if (!parser.feed(data.data() + previous, cut - previous)) {
            break;
        }
        previous = cut;
    }
    if (previous < data.size() && !parser.failed()) {
        parser.feed(data.data() + previous, data.size() - previous);
    }
    bool finished = parser.finish();
    ParseResult result;
    result.stats = parser.stats();
    result.error = parser.error();
    result.ok = finished && parser.ok();
    if (result.ok) {
        result.document = builder.take_document();
        result.document.bytes_consumed = result.stats.bytes_fed;
        result.document.max_depth = result.stats.max_depth;
        result.document.values = result.stats.values_emitted;
    }
    return result;
}

void assert_chunk_equivalence(const std::string& data, const Options& options = Options{}) {
    ParseResult whole = parse_string(data, options);
    const std::string whole_json = whole.ok ? document_to_json(whole.document) : std::string();

    const std::size_t sizes[] = {1, 2, 3, 5, 7, 16, 31, 64, 257, 4096};
    for (std::size_t chunk_size : sizes) {
        ParseResult chunked = parse_chunks(data, options, chunk_size);
        CHECK_EQ(chunked.ok, whole.ok);
        if (whole.ok) {
            CHECK(chunked.ok);
            if (chunked.ok) {
                CHECK_EQ(document_to_json(chunked.document), whole_json);
            }
        } else {
            CHECK(!chunked.ok);
            CHECK_EQ(chunked.error.code, whole.error.code);
            CHECK_EQ(chunked.error.offset, whole.error.offset);
        }
    }

    std::mt19937_64 rng(0x5eed5-0037ULL);
    for (int trial = 0; trial < 40; ++trial) {
        std::vector<std::size_t> cuts;
        std::size_t position = 0;
        while (position < data.size()) {
            position += 1 + static_cast<std::size_t>(rng() % 17);
            if (position < data.size()) {
                cuts.push_back(position);
            }
        }
        ParseResult cut_result = parse_cuts(data, options, cuts);
        CHECK_EQ(cut_result.ok, whole.ok);
        if (whole.ok && cut_result.ok) {
            CHECK_EQ(document_to_json(cut_result.document), whole_json);
        } else if (!whole.ok && !cut_result.ok) {
            CHECK_EQ(cut_result.error.code, whole.error.code);
            CHECK_EQ(cut_result.error.offset, whole.error.offset);
        }
    }

    // Every two-way cut must preserve the first error or complete tree/ranges.
    for (std::size_t cut = 1; cut < data.size(); ++cut) {
        ParseResult cut_result = parse_cuts(data, options, {cut});
        CHECK_EQ(cut_result.ok, whole.ok);
        if (whole.ok && cut_result.ok) {
            CHECK_EQ(document_to_json(cut_result.document), whole_json);
        } else if (!whole.ok && !cut_result.ok) {
            CHECK_EQ(cut_result.error.code, whole.error.code);
            CHECK_EQ(cut_result.error.offset, whole.error.offset);
        }
    }
}

void test_basic_values_and_ranges() {
    {
        ParseResult r = parse_string("i0e");
        CHECK(r.ok);
        CHECK_EQ(r.document.root.type, Type::Integer);
        CHECK_EQ(r.document.root.integer, 0);
        CHECK_EQ(r.document.root.integer_text, "0");
        CHECK_EQ(r.document.root.range.begin, 0U);
        CHECK_EQ(r.document.root.range.end, 3U);
    }
    {
        ParseResult r = parse_string("i-42e");
        CHECK(r.ok);
        CHECK_EQ(r.document.root.integer, -42);
        CHECK_EQ(r.document.root.integer_text, "-42");
        CHECK_EQ(r.document.root.range.end, 5U);
    }
    {
        ParseResult r = parse_string("i-9223372036854775808e");
        CHECK(r.ok);
        CHECK(r.document.root.integer_fits_int64);
        CHECK_EQ(r.document.root.integer, std::numeric_limits<int64_t>::min());
        CHECK_EQ(r.document.root.integer_text, "-9223372036854775808");
    }
    {
        ParseResult r = parse_string("i123456789012345678901234567890e");
        CHECK(r.ok);
        CHECK(!r.document.root.integer_fits_int64);
        CHECK_EQ(r.document.root.integer_text, "123456789012345678901234567890");
    }
    {
        const std::string input("4:\x00\x01\xfe\xff", 6);
        ParseResult r = parse_string(input);
        CHECK(r.ok);
        CHECK_EQ(r.document.root.type, Type::String);
        CHECK_EQ(r.document.root.bytes.size(), 4U);
        CHECK_EQ(static_cast<unsigned char>(r.document.root.bytes[0]), 0U);
        CHECK_EQ(static_cast<unsigned char>(r.document.root.bytes[3]), 255U);
        CHECK_EQ(r.document.root.range.begin, 0U);
        CHECK_EQ(r.document.root.range.end, 6U);
    }
    {
        ParseResult r = parse_string("0:");
        CHECK(r.ok);
        CHECK_EQ(r.document.root.bytes.size(), 0U);
        CHECK_EQ(r.document.root.range.end, 2U);
    }
    {
        ParseResult r = parse_string("li1ei2ee");
        CHECK(r.ok);
        CHECK_EQ(r.document.root.type, Type::List);
        CHECK_EQ(r.document.root.items.size(), 2U);
        CHECK_EQ(r.document.root.range.begin, 0U);
        CHECK_EQ(r.document.root.range.end, 8U);
        CHECK_EQ(r.document.root.items[0].range.begin, 1U);
        CHECK_EQ(r.document.root.items[0].range.end, 4U);
        CHECK_EQ(r.document.root.items[1].range.begin, 4U);
        CHECK_EQ(r.document.root.items[1].range.end, 7U);
    }
    {
        const std::string input = "d1:ai1e1:b3:abce";
        ParseResult r = parse_string(input);
        CHECK(r.ok);
        CHECK_EQ(r.document.root.type, Type::Dict);
        CHECK_EQ(r.document.root.entries.size(), 2U);
        CHECK_EQ(r.document.root.range.end, 16U);
        CHECK_EQ(r.document.root.entries[0].key, "a");
        CHECK_EQ(r.document.root.entries[0].key_range.begin, 1U);
        CHECK_EQ(r.document.root.entries[0].key_range.end, 4U);
        CHECK_EQ(r.document.root.entries[0].value.range.begin, 4U);
        CHECK_EQ(r.document.root.entries[0].value.range.end, 7U);
        CHECK_EQ(r.document.root.entries[1].key, "b");
        CHECK_EQ(r.document.root.entries[1].key_range.begin, 7U);
        CHECK_EQ(r.document.root.entries[1].key_range.end, 10U);
        CHECK_EQ(r.document.root.entries[1].value.bytes, "abc");
        CHECK_EQ(r.document.root.entries[1].value.range.begin, 10U);
        CHECK_EQ(r.document.root.entries[1].value.range.end, 15U);
    }

    assert_chunk_equivalence("i-42e");
    assert_chunk_equivalence("4:\x00\x01\xfe\xff");
    assert_chunk_equivalence("li1ei-2e0:3:abce");
    assert_chunk_equivalence("d1:ai1e1:b3:abce");
    assert_chunk_equivalence("d2:\x00\x01li0ee1:z4:\xff\x00\x01\x02e");
}

void test_duplicate_keys_and_order() {
    const std::string duplicate = "d1:ai1e1:ai2ee";
    ParseResult preserved = parse_string(duplicate);
    CHECK(preserved.ok);
    CHECK_EQ(preserved.document.root.entries.size(), 2U);
    CHECK_EQ(preserved.document.root.entries[0].key, "a");
    CHECK_EQ(preserved.document.root.entries[0].value.integer, 1);
    CHECK(!preserved.document.root.entries[0].duplicate);
    CHECK_EQ(preserved.document.root.entries[1].key, "a");
    CHECK_EQ(preserved.document.root.entries[1].value.integer, 2);
    CHECK(preserved.document.root.entries[1].duplicate);
    CHECK_EQ(preserved.document.duplicate_keys.size(), 1U);
    CHECK_EQ(preserved.document.duplicate_keys[0].key_range.begin, 7U);
    CHECK_EQ(preserved.document.duplicate_keys[0].first_key_range.begin, 1U);

    Options strict_duplicates;
    strict_duplicates.reject_duplicate_keys = true;
    ParseResult rejected = parse_string(duplicate, strict_duplicates);
    CHECK(!rejected.ok);
    CHECK_EQ(rejected.error.code, ErrorCode::DuplicateKey);
    CHECK_EQ(rejected.error.offset, 7U);

    const std::string out_of_order = "d1:bi1e1:ai2ee";
    ParseResult order_error = parse_string(out_of_order);
    CHECK(!order_error.ok);
    CHECK_EQ(order_error.error.code, ErrorCode::DictKeyOrder);
    CHECK_EQ(order_error.error.offset, 7U);

    const std::string binary_order("d1:\x00i0e1:\x01i1ee", 14);
    ParseResult binary_sorted = parse_string(binary_order);
    CHECK(binary_sorted.ok);
    CHECK_EQ(binary_sorted.document.root.entries.size(), 2U);

    const std::string binary_reversed("d1:\x01i0e1:\x00i1ee", 14);
    ParseResult binary_reversed_result = parse_string(binary_reversed);
    CHECK(!binary_reversed_result.ok);
    CHECK_EQ(binary_reversed_result.error.code, ErrorCode::DictKeyOrder);

    assert_chunk_equivalence(duplicate);
    assert_chunk_equivalence(out_of_order);
    assert_chunk_equivalence(binary_order);
    assert_chunk_equivalence(binary_reversed);
}

void test_errors_and_truncation() {
    struct Case {
        std::string input;
        ErrorCode code;
        uint64_t offset;
    };
    const Case cases[] = {
        {"", ErrorCode::EmptyInput, 0},
        {"x", ErrorCode::InvalidByte, 0},
        {"e", ErrorCode::UnexpectedEnd, 0},
        {"i", ErrorCode::UnexpectedEof, 1},
        {"i-", ErrorCode::UnexpectedEof, 2},
        {"i12", ErrorCode::UnexpectedEof, 3},
        {"i12x", ErrorCode::InvalidInteger, 3},
        {"i01e", ErrorCode::InvalidInteger, 2},
        {"i-0e", ErrorCode::InvalidInteger, 2},
        {"i-e", ErrorCode::InvalidInteger, 2},
        {"12", ErrorCode::UnexpectedEof, 2},
        {"1:", ErrorCode::StringTruncated, 2},
        {"3:ab", ErrorCode::StringTruncated, 4},
        {"12x:", ErrorCode::InvalidLength, 2},
        {"l", ErrorCode::UnexpectedEof, 1},
        {"ld", ErrorCode::UnexpectedEof, 2},
        {"d1:a", ErrorCode::UnexpectedEof, 4},
        {"d1:ae", ErrorCode::DictValueExpected, 4},
        {"di1ee", ErrorCode::DictKeyNotString, 1},
        {"li0e", ErrorCode::UnexpectedEof, 4},
        {"i0eX", ErrorCode::TrailingData, 3},
        {"i0ei1e", ErrorCode::TrailingData, 3},
        {"deX", ErrorCode::TrailingData, 2},
    };

    for (const Case& test_case : cases) {
        ParseResult result = parse_string(test_case.input);
        CHECK(!result.ok);
        if (!result.ok) {
            CHECK_EQ(result.error.code, test_case.code);
            CHECK_EQ(result.error.offset, test_case.offset);
            assert_chunk_equivalence(test_case.input);
        }
    }

    // Every truncation prefix of a valid nested document has the same EOF offset
    // when parsed whole and when fed one byte at a time.
    const std::string valid("d1:ali1ei2ee1:b4:\x00\x01\x02\x03" "e", 22);
    for (std::size_t cut = 0; cut <= valid.size(); ++cut) {
        std::string prefix = valid.substr(0, cut);
        ParseResult whole = parse_string(prefix);
        ParseResult byte_by_byte = parse_chunks(prefix, Options{}, 1);
        if (cut == valid.size()) {
            CHECK(whole.ok);
            CHECK(byte_by_byte.ok);
        } else {
            CHECK(!whole.ok);
            CHECK(!byte_by_byte.ok);
            CHECK_EQ(byte_by_byte.error.code, whole.error.code);
            CHECK_EQ(byte_by_byte.error.offset, whole.error.offset);
        }
    }
}

void test_depth_and_active_state() {
    const std::string deep_lists(2048, 'l');
    std::string deep_closed = deep_lists;
    deep_closed.append(2048, 'e');

    ParseResult deep = parse_string(deep_closed);
    CHECK(deep.ok);
    CHECK_EQ(deep.document.max_depth, 2048U);

    StreamParser state_parser;
    CHECK(state_parser.feed(deep_lists.data(), deep_lists.size()));
    CHECK_EQ(state_parser.stats().max_depth, 2048U);
    std::size_t active_bytes = state_parser.active_container_bytes();
    std::cout << "deep-list active container state: " << active_bytes << " bytes\n";
    CHECK(active_bytes < 128U * 1024U);
    CHECK(!state_parser.finish());

    std::string too_deep(2049, 'l');
    too_deep.append(2049, 'e');
    ParseResult too_deep_result = parse_string(too_deep);
    CHECK(!too_deep_result.ok);
    CHECK_EQ(too_deep_result.error.code, ErrorCode::DepthLimit);
    CHECK_EQ(too_deep_result.error.offset, 2048U);

    Options small_limit;
    small_limit.max_depth = 10;
    std::string ten(10, 'l');
    ten.append(10, 'e');
    CHECK(parse_string(ten, small_limit).ok);
    std::string eleven(11, 'l');
    eleven.append(11, 'e');
    ParseResult eleven_result = parse_string(eleven, small_limit);
    CHECK(!eleven_result.ok);
    CHECK_EQ(eleven_result.error.code, ErrorCode::DepthLimit);
    CHECK_EQ(eleven_result.error.offset, 10U);
}

class DeterministicGenerator {
public:
    explicit DeterministicGenerator(uint64_t seed) : rng_(seed) {}

    std::string generate(int max_depth) {
        std::string output;
        generate_value(output, max_depth);
        return output;
    }

private:
    uint64_t next_u64() { return rng_(); }

    std::string random_bytes(std::size_t maximum_length) {
        std::string result;
        std::size_t length = static_cast<std::size_t>(next_u64() % (maximum_length + 1));
        result.resize(length);
        for (char& byte : result) {
            byte = static_cast<char>(next_u64() & 0xFFU);
        }
        return result;
    }

    void append_string(std::string& output, std::string_view bytes) {
        output += std::to_string(bytes.size());
        output.push_back(':');
        output.append(bytes.data(), bytes.size());
    }

    void generate_value(std::string& output, int depth) {
        unsigned kind = static_cast<unsigned>(next_u64() % (depth >= 5 ? 2U : 4U));
        if (kind == 0) {
            uint64_t choice = next_u64() % 8;
            switch (choice) {
                case 0: output += "i0e"; break;
                case 1: output += "i-1e"; break;
                case 2: output += "i42e"; break;
                case 3: output += "i-9223372036854775808e"; break;
                case 4: output += "i9223372036854775807e"; break;
                case 5: output += "i"; output += std::to_string(static_cast<int64_t>(next_u64())); output.push_back('e'); break;
                case 6: output += "i-"; output += std::to_string(static_cast<uint64_t>(next_u64())); output.push_back('e'); break;
                default:
                    output += "i123456789012345678901234567890e";
                    break;
            }
            return;
        }
        if (kind == 1) {
            append_string(output, random_bytes(48));
            return;
        }
        if (kind == 2 && depth < 6) {
            output.push_back('l');
            std::size_t count = static_cast<std::size_t>(next_u64() % 6);
            for (std::size_t i = 0; i < count; ++i) {
                generate_value(output, depth + 1);
            }
            output.push_back('e');
            return;
        }

        if (depth < 6) {
            output.push_back('d');
            std::vector<std::string> keys;
            std::size_t count = static_cast<std::size_t>(next_u64() % 6);
            for (std::size_t i = 0; i < count; ++i) {
                keys.push_back(random_bytes(10));
            }
            std::sort(keys.begin(), keys.end());
            if (!keys.empty() && (next_u64() % 3 == 0)) {
                keys.push_back(keys[0]);
                std::sort(keys.begin(), keys.end());
            }
            for (const std::string& key : keys) {
                append_string(output, key);
                generate_value(output, depth + 1);
            }
            output.push_back('e');
            return;
        }

        append_string(output, random_bytes(16));
    }

    std::mt19937_64 rng_;
};

void test_random_corpus_chunk_equivalence() {
    DeterministicGenerator generator(0xBEEF5-0037ULL);
    for (int i = 0; i < 250; ++i) {
        std::string data = generator.generate(0);
        ParseResult whole = parse_string(data);
        CHECK(whole.ok);
        if (!whole.ok) {
            std::cerr << "generated invalid corpus #" << i << ": " << whole.error.message << '\n';
            continue;
        }
        assert_chunk_equivalence(data);
    }
}

void test_json_contains_binary_and_duplicates() {
    const std::string actual("d1:a4:\x00\x01\x02\xff" "1:ai-7ee", 18);
    ParseResult result = parse_string(actual);
    CHECK(result.ok);
    std::string json = document_to_json(result.document, false);
    CHECK(json.find("\"data_b64\":\"AAEC/w==\"") != std::string::npos);
    CHECK(json.find("\"data_hex\":\"000102ff\"") != std::string::npos);
    CHECK(json.find("\"integer\":-7") != std::string::npos);
    CHECK(json.find("\"duplicate\":true") != std::string::npos);
    CHECK(json.find("\"offset\"") == std::string::npos); // JSON uses range objects, not a top-level offset.
}

} // namespace

int main() {
    test_basic_values_and_ranges();
    test_duplicate_keys_and_order();
    test_errors_and_truncation();
    test_depth_and_active_state();
    test_random_corpus_chunk_equivalence();
    test_json_contains_binary_and_duplicates();

    std::cout << "checks=" << g_checks << " failures=" << g_failures << '\n';
    if (g_failures != 0) {
        return 1;
    }
    std::cout << "all Bencode parser tests passed\n";
    return 0;
}
