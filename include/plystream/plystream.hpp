#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace plystream {

enum class Encoding {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
};

enum class ScalarType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
};

struct TypeInfo {
    ScalarType type;
    std::string_view canonical_name;
    std::string_view primary_name;
    uint8_t width;
    bool is_integer;
    bool is_signed;
};

const TypeInfo& type_info(ScalarType type);
bool parse_type_name(std::string_view name, ScalarType& type);
std::string_view type_name(ScalarType type);

struct Property {
    std::string name;
    bool is_list = false;

    // Scalar properties use value_type directly. List properties use
    // count_type for the prefix and value_type for each list item.
    ScalarType value_type = ScalarType::Float32;
    ScalarType count_type = ScalarType::UInt8;

    // Set by the parser after the header is interpreted. It identifies the
    // conventional vertex-index list used for vertex-to-face validation.
    bool face_index_role = false;

    uint64_t scalar_width() const;
    uint64_t memory_bytes() const;
};

struct Element {
    std::string name;
    uint64_t count = 0;
    std::vector<Property> properties;

    const Property* find_property(std::string_view name) const;
    bool has_variable_width_records() const;
    uint64_t fixed_record_width() const;
    uint64_t memory_bytes() const;
};

struct Header {
    Encoding encoding = Encoding::Ascii;
    std::string version = "1.0";
    std::vector<std::string> comments;
    std::vector<std::string> object_information;
    std::vector<Element> elements;
    uint64_t header_end_offset = 0;

    const Element* find_element(std::string_view name) const;
    uint64_t memory_bytes() const;
};

struct ParseError {
    std::string code;
    std::string message;
    uint64_t offset = 0;
};

class PlyException : public std::runtime_error {
public:
    explicit PlyException(ParseError error);
    const ParseError& error() const noexcept;

private:
    ParseError error_;
};

struct Value {
    ScalarType type = ScalarType::Float64;
    bool is_integer = false;
    uint64_t bits = 0;
    double floating = 0.0;

    int64_t signed_integer() const;
    uint64_t unsigned_integer() const;
};

// Sink callbacks are synchronous and the Value references are only valid during
// the callback. The default parser still maintains counts and fingerprints.
class RecordSink {
public:
    virtual ~RecordSink();

    virtual void on_header(const Header&) {}
    virtual void on_element_begin(const Element&, uint64_t) {}
    virtual void on_record_begin(const Element&, uint64_t) {}
    virtual void on_scalar(
        const Element&,
        const Property&,
        uint64_t,
        const Value&) {}
    virtual void on_list_begin(
        const Element&,
        const Property&,
        uint64_t,
        uint64_t) {}
    virtual void on_list_item(
        const Element&,
        const Property&,
        uint64_t,
        uint64_t,
        const Value&) {}
    virtual void on_list_end(
        const Element&,
        const Property&,
        uint64_t,
        uint64_t) {}
    virtual void on_record_end(const Element&, uint64_t) {}
    virtual void on_element_end(const Element&) {}
};

struct Options {
    size_t buffer_size = 64 * 1024;
    bool validate_face_bounds = true;
    bool reject_trailing_bytes = true;
};

struct StreamStats {
    uint64_t source_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t records = 0;
    uint64_t scalar_values = 0;
    uint64_t lists = 0;
    uint64_t list_items = 0;

    uint64_t face_index_count = 0;
    uint64_t face_index_min = UINT64_MAX;
    uint64_t face_index_max = 0;
    uint64_t face_index_fingerprint = 0;

    uint64_t data_fingerprint = 0;
    uint64_t stream_state_bytes = 0;
    bool face_bounds_checked = false;
};

struct ParseResult {
    Header header;
    StreamStats stats;
};

bool is_face_index_property(const Element& element, const Property& property);

ParseResult parse_file(const std::string& path, RecordSink* sink = nullptr, Options options = {});
ParseResult parse_memory(const uint8_t* data, size_t size, RecordSink* sink = nullptr, Options options = {});

// Exposed for tools and tests that want to build deterministic streams.
uint64_t fnv1a64_update(uint64_t hash, const uint8_t* data, size_t size);
uint64_t fnv1a64_u64(uint64_t hash, uint64_t value);

}  // namespace plystream
