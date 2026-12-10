#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bencode {

using Offset = uint64_t;

struct Range {
    Offset begin = 0;
    Offset end = 0;
};

enum class Type : uint8_t {
    Integer = 0,
    String = 1,
    List = 2,
    Dict = 3,
};

const char* type_name(Type type);

enum class ErrorCode : uint8_t {
    None = 0,
    EmptyInput,
    UnexpectedEof,
    InvalidByte,
    InvalidInteger,
    IntegerOverflow,
    InvalidLength,
    LengthOverflow,
    StringTruncated,
    DepthLimit,
    DictKeyNotString,
    DictKeyOrder,
    DuplicateKey,
    DictValueExpected,
    UnexpectedEnd,
    TrailingData,
    InternalError,
};

const char* error_code_name(ErrorCode code);

struct Error {
    ErrorCode code = ErrorCode::None;
    Offset offset = 0;
    std::string message;
    std::string path;

    std::string code_name() const;
};

struct Options {
    // Maximum number of simultaneously open list/dictionary containers.
    // The parser is iterative, so this is a safety bound rather than a recursion limit.
    std::size_t max_depth = 2048;

    // When false, equal keys are retained as ordered duplicate entries and reported.
    // When true, the first duplicate is accepted and the second produces DuplicateKey.
    bool reject_duplicate_keys = false;

    // Reject canonical integer forms such as i01e, i-0e, and i-01e.
    bool strict_integer_encoding = true;

    // Defensive bounds for adversarial length and token declarations.
    uint64_t max_string_length = 1ULL << 40;
    uint64_t max_integer_digits = 4096;
};

struct DictEntry;

struct Value {
    Type type = Type::Integer;
    Range range;

    // For integers, integer_text is the canonical decimal representation without
    // the leading 'i' and trailing 'e'. It preserves values outside int64 range.
    std::string integer_text;
    int64_t integer = 0;
    bool integer_fits_int64 = true;

    // Raw bytes for Bencode strings. This is binary-safe and is never UTF-8 decoded.
    std::string bytes;

    // List children in source order.
    std::vector<Value> items;

    // Dictionary entries in source/key order. Duplicate keys remain separate entries.
    std::vector<DictEntry> entries;
};

struct DictEntry {
    std::string key;
    Range key_range;
    Value value;
    bool duplicate = false;
};

struct DuplicateKeyInfo {
    std::string key;
    Range key_range;
    Range first_key_range;
    std::size_t entry_index = 0;
};

struct Document {
    Value root;
    std::vector<DuplicateKeyInfo> duplicate_keys;
    Offset bytes_consumed = 0;
    Offset max_depth = 0;
    Offset values = 0;
};

struct Stats {
    Offset bytes_fed = 0;
    Offset values_emitted = 0;
    Offset containers_opened = 0;
    Offset max_depth = 0;
    std::size_t stack_frame_bytes = 0;
    std::size_t stack_capacity_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t pending_payload_bytes = 0;
};

// Event sink for the incremental parser. All ranges are half-open [begin, end)
// and refer to offsets in the complete logical input, independent of chunk cuts.
class EventSink {
public:
    virtual ~EventSink() = default;

    virtual void on_integer(Range range, std::string_view decimal_text,
                            int64_t value, bool fits_int64) {
        (void)range;
        (void)decimal_text;
        (void)value;
        (void)fits_int64;
    }

    virtual void on_string(Range range, std::string_view bytes) {
        (void)range;
        (void)bytes;
    }

    virtual void on_list_start(Range range) { (void)range; }
    virtual void on_dict_start(Range range) { (void)range; }
    virtual void on_dict_key(Range key_range, std::string_view key, bool duplicate) {
        (void)key_range;
        (void)key;
        (void)duplicate;
    }
    virtual void on_container_end(Range range) { (void)range; }
};

// Incremental, iterative Bencode parser. One StreamParser instance represents one
// logical top-level Bencode value. Feed arbitrary chunks in any cut pattern.
class StreamParser {
public:
    StreamParser() : StreamParser(Options{}, nullptr) {}
    explicit StreamParser(Options options) : StreamParser(std::move(options), nullptr) {}
    StreamParser(Options options, EventSink* sink);

    bool feed(const void* data, std::size_t size);
    bool feed(std::string_view data);

    // Call after the final chunk. Returns false when the stream ends before a
    // complete top-level value or when an earlier error was encountered.
    bool finish();

    bool ok() const { return !failed_ && root_complete_; }
    bool failed() const { return failed_; }
    bool complete() const { return root_complete_; }
    const Error& error() const { return error_; }
    const Options& options() const { return options_; }
    const Stats& stats() const { return stats_; }

    // Approximate memory held by open-container frames and retained previous keys.
    // Completed values delivered to a sink are not part of parser container state.
    std::size_t active_container_bytes() const;

    void reset();

private:
    enum class Phase : uint8_t {
        ValueStart,
        IntegerBody,
        StringLength,
        StringPayload,
    };

    struct Frame {
        Offset start = 0;
        std::string previous_key;
        bool is_dict = false;
        bool expecting_key = true;
        bool has_previous_key = false;
    };

    bool handle_value_start(uint8_t byte, Offset position);
    bool handle_integer_byte(uint8_t byte, Offset position);
    bool handle_length_byte(uint8_t byte, Offset position);
    bool open_container(bool is_dict, Offset position);
    bool close_container(Offset end_marker_position);
    bool complete_integer(Offset end_position);
    bool complete_string(Offset end_position);
    bool mark_root_complete(Range range);
    bool fail(ErrorCode code, Offset offset, std::string message);
    void update_stack_stats();

    Options options_;
    EventSink* sink_ = nullptr;
    Error error_;
    Stats stats_;

    std::vector<Frame> frames_;
    Phase phase_ = Phase::ValueStart;
    Offset fed_offset_ = 0;
    Offset token_start_ = 0;
    Offset root_end_ = 0;

    std::string integer_digits_;
    bool integer_negative_ = false;

    std::string length_digits_;
    uint64_t string_length_ = 0;
    uint64_t payload_remaining_ = 0;
    std::string payload_;

    bool failed_ = false;
    bool root_complete_ = false;
};

// Builds the ordered value tree consumed by tests, CLI JSON, and callers that
// want a complete Document rather than event callbacks.
class TreeBuilder : public EventSink {
public:
    void on_integer(Range range, std::string_view decimal_text,
                     int64_t value, bool fits_int64) override;
    void on_string(Range range, std::string_view bytes) override;
    void on_list_start(Range range) override;
    void on_dict_start(Range range) override;
    void on_dict_key(Range key_range, std::string_view key, bool duplicate) override;
    void on_container_end(Range range) override;

    const Document& document() const { return document_; }
    Document take_document();

private:
    struct BuilderFrame {
        Value container;
        std::string pending_key;
        Range pending_key_range;
        bool pending_duplicate = false;
        bool expecting_key = true;
    };

    void submit_value(Value value);

    std::vector<BuilderFrame> stack_;
    Document document_;
    Value root_;
    bool has_root_ = false;
};

struct ParseResult {
    bool ok = false;
    Document document;
    Error error;
    Stats stats;
};

ParseResult parse_bytes(const void* data, std::size_t size, const Options& options = Options{});
ParseResult parse_string(std::string_view data, const Options& options = Options{});

// Deterministic JSON representation. Binary strings use base64 in data_b64 and
// a hexadecimal sibling field. Dictionary order and duplicate entries are preserved.
std::string to_json(const Value& value, bool pretty = false);
std::string document_to_json(const Document& document, bool pretty = false);
std::string error_to_json(const Error& error, bool pretty = false);

std::string base64_encode(std::string_view bytes);
std::string hex_encode(std::string_view bytes);

} // namespace bencode
