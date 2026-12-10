#include "plystream/plystream.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace plystream;

namespace {

int failures = 0;

#define CHECK(condition)                                                                          \
    do {                                                                                           \
        if (!(condition)) {                                                                       \
            std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ << ": " #condition     \
                      << '\n';                                                                     \
            ++failures;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (false)

#define CHECK_THROWS_CODE(expression, expected_code)                                               \
    do {                                                                                           \
        bool thrown = false;                                                                      \
        std::string actual_code;                                                                   \
        try {                                                                                      \
            (void)(expression);                                                                    \
        } catch (const PlyException& error) {                                                       \
            thrown = true;                                                                         \
            actual_code = error.error().code;                                                      \
        }                                                                                          \
        CHECK(thrown);                                                                             \
        CHECK(actual_code == (expected_code));                                                     \
    } while (false)

void append_u8(std::vector<uint8_t>& output, uint8_t value) {
    output.push_back(value);
}

void append_u32(std::vector<uint8_t>& output, uint32_t value, bool big_endian) {
    if (big_endian) {
        output.push_back(static_cast<uint8_t>(value >> 24));
        output.push_back(static_cast<uint8_t>(value >> 16));
        output.push_back(static_cast<uint8_t>(value >> 8));
        output.push_back(static_cast<uint8_t>(value));
    } else {
        output.push_back(static_cast<uint8_t>(value));
        output.push_back(static_cast<uint8_t>(value >> 8));
        output.push_back(static_cast<uint8_t>(value >> 16));
        output.push_back(static_cast<uint8_t>(value >> 24));
    }
}

void append_f32(std::vector<uint8_t>& output, float value, bool big_endian) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(output, bits, big_endian);
}

struct Fixture {
    std::vector<uint8_t> bytes;
    std::string header;
    size_t header_size = 0;
};

std::string mesh_header(const std::string& encoding) {
    return "ply\n"
           "format " + encoding + " 1.0\n"
                                    "comment deterministic parser fixture\n"
                                    "element vertex 3\n"
                                    "property float x\n"
                                    "property float y\n"
                                    "property float z\n"
                                    "property uchar unknown_byte\n"
                                    "property int32 custom\n"
                                    "element face 1\n"
                                    "property list uchar int vertex_indices\n"
                                    "end_header\n";
}

Fixture make_binary_mesh(bool big_endian, const std::array<uint32_t, 3>& indices = {0, 1, 2}) {
    Fixture fixture;
    fixture.header = mesh_header(big_endian ? "binary_big_endian" : "binary_little_endian");
    fixture.header_size = fixture.header.size();
    fixture.bytes.assign(fixture.header.begin(), fixture.header.end());

    const float coordinates[3][3] = {{0.0F, 1.0F, 2.0F},
                                     {3.0F, 4.0F, 5.0F},
                                     {6.0F, 7.0F, 8.0F}};
    const uint8_t unknown[3] = {10, 20, 30};
    const int32_t custom[3] = {100, -7, 200};

    for (size_t vertex = 0; vertex < 3; ++vertex) {
        append_f32(fixture.bytes, coordinates[vertex][0], big_endian);
        append_f32(fixture.bytes, coordinates[vertex][1], big_endian);
        append_f32(fixture.bytes, coordinates[vertex][2], big_endian);
        append_u8(fixture.bytes, unknown[vertex]);
        append_u32(fixture.bytes, static_cast<uint32_t>(custom[vertex]), big_endian);
    }

    append_u8(fixture.bytes, 3);
    for (uint32_t index : indices) {
        append_u32(fixture.bytes, index, big_endian);
    }
    return fixture;
}

Fixture make_ascii_mesh() {
    Fixture fixture;
    fixture.header = mesh_header("ascii");
    fixture.header_size = fixture.header.size();
    const std::string data =
        "0.0 1.0 2.0 10 100\n"
        "3.0 4.0 5.0 20 -7\n"
        "6.0 7.0 8.0 30 200\n"
        "3 0 1 2\n";
    fixture.bytes.assign(fixture.header.begin(), fixture.header.end());
    fixture.bytes.insert(fixture.bytes.end(), data.begin(), data.end());
    return fixture;
}

std::vector<uint8_t> with_header(const Fixture& fixture, const std::string& new_header) {
    std::vector<uint8_t> result(new_header.begin(), new_header.end());
    result.insert(result.end(), fixture.bytes.begin() + static_cast<ptrdiff_t>(fixture.header_size),
                  fixture.bytes.end());
    return result;
}

class RecordingSink : public RecordSink {
public:
    std::vector<Value> scalar_values;
    std::vector<std::vector<uint64_t>> face_lists;

    void on_scalar(
        const Element& /*element*/,
        const Property& /*property*/,
        uint64_t /*record_index*/,
        const Value& value) override {
        scalar_values.push_back(value);
    }

    void on_list_begin(
        const Element& element,
        const Property& property,
        uint64_t /*record_index*/,
        uint64_t /*list_length*/) override {
        recording_face_ = is_face_index_property(element, property);
        if (recording_face_) {
            face_lists.emplace_back();
        }
    }

    void on_list_item(
        const Element& element,
        const Property& property,
        uint64_t /*record_index*/,
        uint64_t /*item_index*/,
        const Value& value) override {
        if (recording_face_ && is_face_index_property(element, property)) {
            face_lists.back().push_back(value.unsigned_integer());
        }
    }

    void on_list_end(
        const Element& /*element*/,
        const Property& /*property*/,
        uint64_t /*record_index*/,
        uint64_t /*list_length*/) override {
        recording_face_ = false;
    }

private:
    bool recording_face_ = false;
};

void test_binary_le_schema_values_and_fingerprint() {
    Fixture fixture = make_binary_mesh(false);
    RecordingSink sink;
    ParseResult result = parse_memory(fixture.bytes.data(), fixture.bytes.size(), &sink);

    CHECK(result.header.encoding == Encoding::BinaryLittleEndian);
    CHECK(result.header.header_end_offset == fixture.header_size);
    CHECK(result.header.elements.size() == 2);
    CHECK(result.header.elements[0].name == "vertex");
    CHECK(result.header.elements[0].count == 3);
    CHECK(result.header.elements[0].properties.size() == 5);
    CHECK(result.header.elements[1].name == "face");
    CHECK(result.header.elements[1].count == 1);

    const StreamStats& stats = result.stats;
    CHECK(stats.records == 4);
    CHECK(stats.scalar_values == 15);
    CHECK(stats.lists == 1);
    CHECK(stats.list_items == 3);
    CHECK(stats.face_index_count == 3);
    CHECK(stats.face_index_min == 0);
    CHECK(stats.face_index_max == 2);
    CHECK(stats.face_bounds_checked);
    CHECK(stats.stream_state_bytes < 1024ULL * 1024ULL);

    CHECK(sink.scalar_values.size() == 15);
    CHECK(sink.scalar_values[0].type == ScalarType::Float32);
    CHECK(sink.scalar_values[0].bits == 0x00000000U);
    CHECK(sink.scalar_values[1].bits == 0x3f800000U);
    CHECK(sink.scalar_values[3].type == ScalarType::UInt8);
    CHECK(sink.scalar_values[3].bits == 10);
    CHECK(sink.scalar_values[4].type == ScalarType::Int32);
    CHECK(sink.scalar_values[4].signed_integer() == 100);
    CHECK(sink.scalar_values[9].signed_integer() == -7);
    CHECK(sink.face_lists.size() == 1);
    const std::vector<uint64_t> expected_face = {0, 1, 2};
    CHECK(sink.face_lists[0] == expected_face);
}

void test_encodings_and_ascii_have_same_semantic_fingerprint() {
    Fixture le = make_binary_mesh(false);
    Fixture be = make_binary_mesh(true);
    Fixture ascii = make_ascii_mesh();

    ParseResult le_result = parse_memory(le.bytes.data(), le.bytes.size());
    ParseResult be_result = parse_memory(be.bytes.data(), be.bytes.size());
    ParseResult ascii_result = parse_memory(ascii.bytes.data(), ascii.bytes.size());

    CHECK(be_result.header.encoding == Encoding::BinaryBigEndian);
    CHECK(ascii_result.header.encoding == Encoding::Ascii);
    CHECK(le_result.stats.data_fingerprint == be_result.stats.data_fingerprint);
    CHECK(le_result.stats.data_fingerprint == ascii_result.stats.data_fingerprint);
    CHECK(le_result.stats.face_index_fingerprint == be_result.stats.face_index_fingerprint);
    CHECK(le_result.stats.face_index_fingerprint == ascii_result.stats.face_index_fingerprint);
    CHECK(be_result.stats.face_index_min == 0);
    CHECK(be_result.stats.face_index_max == 2);
}

void test_unknown_property_width_keeps_next_record_aligned() {
    Fixture fixture = make_binary_mesh(false);
    // The unknown-name byte property sits between z and custom. If its width
    // were ignored, custom would decode the next vertex's x bytes.
    ParseResult result = parse_memory(fixture.bytes.data(), fixture.bytes.size());
    const Element& vertex = result.header.elements[0];
    const Property* unknown = vertex.find_property("unknown_byte");
    const Property* custom = vertex.find_property("custom");
    CHECK(unknown != nullptr);
    CHECK(custom != nullptr);
    CHECK(unknown->scalar_width() == 1);
    CHECK(custom->scalar_width() == 4);
    CHECK(result.stats.scalar_values == 15);
    CHECK(result.stats.face_index_count == 3);
}

void test_count_overflow_and_truncation_fail_stably() {
    Fixture valid = make_binary_mesh(false);
    std::string bad_vertex_count = valid.header;
    CHECK(bad_vertex_count.find("element vertex 3") != std::string::npos);
    bad_vertex_count.replace(bad_vertex_count.find("element vertex 3"),
                              std::strlen("element vertex 3"), "element vertex 9");
    CHECK(bad_vertex_count.find("element vertex 9") != std::string::npos);
    std::vector<uint8_t> too_many_vertices = with_header(valid, bad_vertex_count);
    CHECK_THROWS_CODE(parse_memory(too_many_vertices.data(), too_many_vertices.size()),
                      "ElementBlockExceedsFile");

    std::string bad_face_count = valid.header;
    CHECK(bad_face_count.find("element face 1") != std::string::npos);
    bad_face_count.replace(bad_face_count.find("element face 1"),
                           std::strlen("element face 1"), "element face 9");
    CHECK(bad_face_count.find("element face 9") != std::string::npos);
    std::vector<uint8_t> too_many_faces = with_header(valid, bad_face_count);
    CHECK_THROWS_CODE(parse_memory(too_many_faces.data(), too_many_faces.size()),
                      "TruncatedData");

    std::vector<uint8_t> truncated_list = valid.bytes;
    truncated_list.resize(truncated_list.size() - 2);
    CHECK_THROWS_CODE(parse_memory(truncated_list.data(), truncated_list.size()),
                      "TruncatedData");

    const std::string truncated_header_text = valid.header.substr(0, valid.header.size() - 1);
    std::vector<uint8_t> truncated_header(truncated_header_text.begin(),
                                         truncated_header_text.end());
    CHECK_THROWS_CODE(parse_memory(truncated_header.data(), truncated_header.size()),
                      "MissingEndHeader");
}

void test_face_bounds_and_index_changes() {
    Fixture valid = make_binary_mesh(false, {0, 1, 2});
    std::vector<uint8_t> out_of_range = valid.bytes;
    out_of_range[out_of_range.size() - 4] = 3;
    CHECK_THROWS_CODE(parse_memory(out_of_range.data(), out_of_range.size()),
                      "FaceIndexOutOfBounds");

    Fixture changed = make_binary_mesh(false, {2, 0, 1});
    ParseResult original = parse_memory(valid.bytes.data(), valid.bytes.size());
    ParseResult changed_result = parse_memory(changed.bytes.data(), changed.bytes.size());
    CHECK(original.stats.face_index_fingerprint != changed_result.stats.face_index_fingerprint);
    CHECK(original.stats.face_index_count == changed_result.stats.face_index_count);

    std::vector<uint8_t> trailing = valid.bytes;
    trailing.push_back(0x00);
    CHECK_THROWS_CODE(parse_memory(trailing.data(), trailing.size()), "TrailingData");

    Options options;
    options.reject_trailing_bytes = false;
    ParseResult accepted = parse_memory(trailing.data(), trailing.size(), nullptr, options);
    CHECK(accepted.stats.face_index_count == 3);
}

void test_endian_declaration_mutation_fails() {
    Fixture le = make_binary_mesh(false);
    std::string le_as_be_header = le.header;
    const std::string old_le = "binary_little_endian";
    const std::string new_be = "binary_big_endian";
    CHECK(le_as_be_header.find(old_le) != std::string::npos);
    le_as_be_header.replace(le_as_be_header.find(old_le), old_le.size(), new_be);
    CHECK(le_as_be_header.find(new_be) != std::string::npos);
    std::vector<uint8_t> mislabeled_le = with_header(le, le_as_be_header);
    CHECK_THROWS_CODE(parse_memory(mislabeled_le.data(), mislabeled_le.size()),
                      "FaceIndexOutOfBounds");

    Fixture be = make_binary_mesh(true);
    std::string be_as_le_header = be.header;
    const std::string old_be = "binary_big_endian";
    const std::string new_le = "binary_little_endian";
    CHECK(be_as_le_header.find(old_be) != std::string::npos);
    be_as_le_header.replace(be_as_le_header.find(old_be), old_be.size(), new_le);
    CHECK(be_as_le_header.find(new_le) != std::string::npos);
    std::vector<uint8_t> mislabeled_be = with_header(be, be_as_le_header);
    CHECK_THROWS_CODE(parse_memory(mislabeled_be.data(), mislabeled_be.size()),
                      "FaceIndexOutOfBounds");
}

void test_crlf_header_and_small_buffer() {
    Fixture le = make_binary_mesh(false);
    std::string crlf_header;
    crlf_header.reserve(le.header.size() + 32);
    for (char c : le.header) {
        if (c == '\n') {
            crlf_header.push_back('\r');
        }
        crlf_header.push_back(c);
    }
    std::vector<uint8_t> crlf_file = with_header(le, crlf_header);
    ParseResult result = parse_memory(crlf_file.data(), crlf_file.size());
    CHECK(result.header.encoding == Encoding::BinaryLittleEndian);
    CHECK(result.stats.face_index_count == 3);

    Fixture large = make_binary_mesh(false);
    // Expand the declared counts while keeping the schema and deterministic payload
    // generated below. Build a dedicated larger fixture through the public builder
    // is unnecessary here; repeatedly parse the small fixture with a 4 KiB buffer.
    Options options;
    options.buffer_size = 4096;
    ParseResult buffered = parse_memory(large.bytes.data(), large.bytes.size(), nullptr, options);
    CHECK(buffered.stats.records == 4);
    CHECK(buffered.stats.stream_state_bytes <= 4096 + buffered.header.memory_bytes());
}

void test_ascii_type_range_rejection() {
    const std::string header =
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty uchar value\n"
        "end_header\n";
    const std::string bad_data = "256\n";
    std::vector<uint8_t> file(header.begin(), header.end());
    file.insert(file.end(), bad_data.begin(), bad_data.end());
    CHECK_THROWS_CODE(parse_memory(file.data(), file.size()), "InvalidNumericValue");
}

void test_large_stream_crosses_many_buffer_boundaries() {
    const uint64_t vertex_count = 2000;
    const uint64_t face_count = 4000;
    std::string header =
        "ply\nformat binary_little_endian 1.0\n"
        "element vertex " + std::to_string(vertex_count) + "\n"
        "property float x\nproperty float y\nproperty float z\n"
        "element face " + std::to_string(face_count) + "\n"
        "property list uchar int vertex_indices\nend_header\n";
    std::vector<uint8_t> file(header.begin(), header.end());
    for (uint64_t i = 0; i < vertex_count; ++i) {
        append_f32(file, static_cast<float>(i), false);
        append_f32(file, static_cast<float>(i + 1), false);
        append_f32(file, static_cast<float>(i + 2), false);
    }
    for (uint64_t i = 0; i < face_count; ++i) {
        append_u8(file, 3);
        append_u32(file, static_cast<uint32_t>((3 * i) % vertex_count), false);
        append_u32(file, static_cast<uint32_t>((3 * i + 1) % vertex_count), false);
        append_u32(file, static_cast<uint32_t>((3 * i + 2) % vertex_count), false);
    }

    Options options;
    options.buffer_size = 4096;
    ParseResult result = parse_memory(file.data(), file.size(), nullptr, options);
    CHECK(result.stats.records == vertex_count + face_count);
    CHECK(result.stats.face_index_count == face_count * 3);
    CHECK(result.stats.face_index_max < vertex_count);
    CHECK(result.stats.stream_state_bytes < 1024ULL * 1024ULL);
}

void run_test(const char* name, void (*test)()) {
    const int before = failures;
    test();
    if (failures == before) {
        std::cout << "PASS " << name << '\n';
    } else {
        std::cerr << "FAIL " << name << '\n';
    }
}

}  // namespace

int main() {
    run_test("binary_le_schema_values_and_fingerprint",
             test_binary_le_schema_values_and_fingerprint);
    run_test("encodings_and_ascii_semantic_fingerprint",
             test_encodings_and_ascii_have_same_semantic_fingerprint);
    run_test("unknown_property_width_alignment",
             test_unknown_property_width_keeps_next_record_aligned);
    run_test("count_and_list_truncation", test_count_overflow_and_truncation_fail_stably);
    run_test("face_bounds_and_index_changes", test_face_bounds_and_index_changes);
    run_test("endian_declaration_mutation", test_endian_declaration_mutation_fails);
    run_test("crlf_and_small_buffer", test_crlf_header_and_small_buffer);
    run_test("ascii_type_range", test_ascii_type_range_rejection);
    run_test("large_stream_buffer_boundaries", test_large_stream_crosses_many_buffer_boundaries);

    if (failures != 0) {
        std::cerr << failures << " assertion failure(s)\n";
        return 1;
    }
    std::cout << "all PLY parser tests passed\n";
    return 0;
}
