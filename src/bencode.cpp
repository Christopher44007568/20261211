#include "bencode/bencode.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace bencode {

const char* type_name(Type type) {
    switch (type) {
        case Type::Integer: return "integer";
        case Type::String: return "string";
        case Type::List: return "list";
        case Type::Dict: return "dict";
    }
    return "unknown";
}

const char* error_code_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::None: return "none";
        case ErrorCode::EmptyInput: return "empty_input";
        case ErrorCode::UnexpectedEof: return "unexpected_eof";
        case ErrorCode::InvalidByte: return "invalid_byte";
        case ErrorCode::InvalidInteger: return "invalid_integer";
        case ErrorCode::IntegerOverflow: return "integer_overflow";
        case ErrorCode::InvalidLength: return "invalid_string_length";
        case ErrorCode::LengthOverflow: return "string_length_overflow";
        case ErrorCode::StringTruncated: return "string_truncated";
        case ErrorCode::DepthLimit: return "depth_limit";
        case ErrorCode::DictKeyNotString: return "dict_key_not_string";
        case ErrorCode::DictKeyOrder: return "dict_key_order";
        case ErrorCode::DuplicateKey: return "duplicate_key";
        case ErrorCode::DictValueExpected: return "dict_value_expected";
        case ErrorCode::UnexpectedEnd: return "unexpected_end_marker";
        case ErrorCode::TrailingData: return "trailing_data";
        case ErrorCode::InternalError: return "internal_error";
    }
    return "unknown_error";
}

std::string Error::code_name() const {
    return error_code_name(code);
}

namespace {

constexpr char kBase64Alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void append_json_escaped(std::string* out, std::string_view text) {
    out->push_back('"');
    for (unsigned char c : text) {
        switch (c) {
            case '"': out->append("\\\""); break;
            case '\\': out->append("\\\\"); break;
            case '\b': out->append("\\b"); break;
            case '\f': out->append("\\f"); break;
            case '\n': out->append("\\n"); break;
            case '\r': out->append("\\r"); break;
            case '\t': out->append("\\t"); break;
            default:
                if (c < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out->append(buffer);
                } else {
                    out->push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out->push_back('"');
}

void append_json_escaped_string(std::ostringstream& out, std::string_view text) {
    std::string escaped;
    append_json_escaped(&escaped, text);
    out << escaped;
}

std::string indent_string(int depth) {
    return std::string(static_cast<std::size_t>(depth) * 2U, ' ');
}

std::pair<int64_t, bool> parse_decimal_integer(const std::string& digits, bool negative) {
    uint64_t magnitude = 0;
    bool overflow = false;
    for (char ch : digits) {
        uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (magnitude > (std::numeric_limits<uint64_t>::max() - digit) / 10U) {
            overflow = true;
        }
        magnitude = magnitude * 10U + digit;
    }

    if (overflow) {
        return {0, false};
    }
    if (negative) {
        const uint64_t min_magnitude =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
        if (magnitude > min_magnitude) {
            return {0, false};
        }
        if (magnitude == min_magnitude) {
            return {std::numeric_limits<int64_t>::min(), true};
        }
        return {-static_cast<int64_t>(magnitude), true};
    }
    if (magnitude > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return {0, false};
    }
    return {static_cast<int64_t>(magnitude), true};
}

uint64_t parse_decimal_length(const std::string& digits, bool* overflow) {
    uint64_t value = 0;
    *overflow = false;
    for (char ch : digits) {
        uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10U) {
            *overflow = true;
            return 0;
        }
        value = value * 10U + digit;
    }
    return value;
}

} // namespace

std::string base64_encode(std::string_view bytes) {
    std::string result;
    result.reserve(((bytes.size() + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= bytes.size()) {
        uint32_t chunk = (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
                        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8) |
                        static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
        result.push_back(kBase64Alphabet[(chunk >> 18) & 0x3F]);
        result.push_back(kBase64Alphabet[(chunk >> 12) & 0x3F]);
        result.push_back(kBase64Alphabet[(chunk >> 6) & 0x3F]);
        result.push_back(kBase64Alphabet[chunk & 0x3F]);
        i += 3;
    }
    if (i < bytes.size()) {
        uint32_t chunk = static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16;
        result.push_back(kBase64Alphabet[(chunk >> 18) & 0x3F]);
        if (i + 1 < bytes.size()) {
            chunk |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8;
            result.push_back(kBase64Alphabet[(chunk >> 12) & 0x3F]);
            result.push_back(kBase64Alphabet[(chunk >> 6) & 0x3F]);
        } else {
            result.push_back(kBase64Alphabet[(chunk >> 12) & 0x3F]);
            result.push_back('=');
        }
        result.push_back('=');
    }
    return result;
}

std::string hex_encode(std::string_view bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2U);
    for (unsigned char byte : bytes) {
        result.push_back(kHex[byte >> 4]);
        result.push_back(kHex[byte & 0x0F]);
    }
    return result;
}

StreamParser::StreamParser(Options options, EventSink* sink)
    : options_(std::move(options)), sink_(sink) {
    update_stack_stats();
}

bool StreamParser::feed(std::string_view data) {
    return feed(data.data(), data.size());
}

bool StreamParser::feed(const void* data, std::size_t size) {
    if (failed_ || size == 0) {
        return !failed_;
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    std::size_t index = 0;

    try {
        while (index < size) {
            if (root_complete_) {
                return fail(ErrorCode::TrailingData, root_end_,
                            "trailing bytes after the complete Bencode value");
            }

            if (phase_ == Phase::StringPayload) {
                uint64_t available = static_cast<uint64_t>(size - index);
                std::size_t take = static_cast<std::size_t>(std::min(payload_remaining_, available));
                payload_.append(reinterpret_cast<const char*>(bytes + index), take);
                payload_remaining_ -= static_cast<uint64_t>(take);
                index += take;
                stats_.pending_payload_bytes = payload_.size();

                if (payload_remaining_ == 0) {
                    Offset end = fed_offset_ + static_cast<Offset>(index);
                    if (!complete_string(end)) {
                        return false;
                    }
                } else {
                    break;
                }
                continue;
            }

            uint8_t byte = bytes[index];
            Offset position = fed_offset_ + static_cast<Offset>(index);
            ++index;

            switch (phase_) {
                case Phase::ValueStart:
                    if (!handle_value_start(byte, position)) {
                        return false;
                    }
                    break;
                case Phase::IntegerBody:
                    if (!handle_integer_byte(byte, position)) {
                        return false;
                    }
                    break;
                case Phase::StringLength:
                    if (!handle_length_byte(byte, position)) {
                        return false;
                    }
                    break;
                case Phase::StringPayload:
                    // Payload is handled by the bulk path above.
                    return fail(ErrorCode::InternalError, position, "invalid parser phase");
            }
        }

        fed_offset_ += static_cast<Offset>(size);
        stats_.bytes_fed += static_cast<Offset>(size);
        update_stack_stats();
        return true;
    } catch (const std::bad_alloc&) {
        return fail(ErrorCode::InternalError, fed_offset_, "out of memory while retaining a complete value");
    } catch (const std::exception& ex) {
        return fail(ErrorCode::InternalError, fed_offset_, std::string("parser exception: ") + ex.what());
    }
}

bool StreamParser::finish() {
    if (failed_) {
        return false;
    }
    if (root_complete_) {
        return true;
    }

    if (fed_offset_ == 0) {
        return fail(ErrorCode::EmptyInput, 0, "empty Bencode input: expected one value");
    }

    switch (phase_) {
        case Phase::IntegerBody:
            return fail(ErrorCode::UnexpectedEof, fed_offset_,
                        "truncated integer: missing terminating 'e'");
        case Phase::StringLength:
            return fail(ErrorCode::UnexpectedEof, fed_offset_,
                        "truncated string length: missing ':'");
        case Phase::StringPayload:
            return fail(ErrorCode::StringTruncated, fed_offset_,
                        "truncated binary string payload");
        case Phase::ValueStart:
            if (!frames_.empty()) {
                return fail(ErrorCode::UnexpectedEof, fed_offset_,
                            "truncated container: missing terminating 'e'");
            }
            return fail(ErrorCode::UnexpectedEof, fed_offset_, "truncated Bencode value");
    }
    return fail(ErrorCode::UnexpectedEof, fed_offset_, "truncated Bencode value");
}

std::size_t StreamParser::active_container_bytes() const {
    std::size_t total = frames_.capacity() * sizeof(Frame);
    const std::size_t inline_string_capacity = std::string{}.capacity();
    for (const Frame& frame : frames_) {
        if (frame.previous_key.capacity() > inline_string_capacity) {
            total += frame.previous_key.capacity();
        }
    }
    return total;
}

void StreamParser::reset() {
    Options kept_options = options_;
    EventSink* kept_sink = sink_;
    *this = StreamParser(std::move(kept_options), kept_sink);
}

bool StreamParser::fail(ErrorCode code, Offset offset, std::string message) {
    failed_ = true;
    error_ = Error{code, offset, std::move(message), std::string()};
    return false;
}

void StreamParser::update_stack_stats() {
    stats_.max_depth = std::max(stats_.max_depth, static_cast<Offset>(frames_.size()));
    stats_.stack_frame_bytes = frames_.size() * sizeof(Frame);
    stats_.stack_capacity_bytes = frames_.capacity() * sizeof(Frame);
    stats_.scratch_bytes = integer_digits_.capacity() + length_digits_.capacity() +
                           payload_.capacity();
}

bool StreamParser::handle_value_start(uint8_t byte, Offset position) {
    if (byte >= '0' && byte <= '9') {
        phase_ = Phase::StringLength;
        token_start_ = position;
        length_digits_.assign(1, static_cast<char>(byte));
        return true;
    }

    if (byte == 'e') {
        return close_container(position);
    }

    if (!frames_.empty() && frames_.back().is_dict && frames_.back().expecting_key) {
        return fail(ErrorCode::DictKeyNotString, position,
                    "Bencode dictionary keys must be length-prefixed byte strings");
    }

    if (byte == 'i') {
        phase_ = Phase::IntegerBody;
        token_start_ = position;
        integer_digits_.clear();
        integer_negative_ = false;
        return true;
    }

    if (byte == 'l') {
        return open_container(false, position);
    }
    if (byte == 'd') {
        return open_container(true, position);
    }

    return fail(ErrorCode::InvalidByte, position,
                "invalid Bencode leading byte 0x" + [&] {
                    char hex[4];
                    std::snprintf(hex, sizeof(hex), "%02x", byte);
                    return std::string(hex);
                }() + " at value start");
}

bool StreamParser::handle_integer_byte(uint8_t byte, Offset position) {
    if (byte == 'e') {
        return complete_integer(position + 1);
    }

    if (byte == '-') {
        if (integer_negative_ || !integer_digits_.empty()) {
            return fail(ErrorCode::InvalidInteger, position,
                        "unexpected '-' inside Bencode integer");
        }
        integer_negative_ = true;
        return true;
    }

    if (byte >= '0' && byte <= '9') {
        if (integer_digits_.size() >= options_.max_integer_digits) {
            return fail(ErrorCode::IntegerOverflow, position,
                        "Bencode integer digit count exceeds configured limit");
        }
        if (options_.strict_integer_encoding) {
            if (integer_digits_.empty() && integer_negative_ && byte == '0') {
                return fail(ErrorCode::InvalidInteger, position,
                            "canonical Bencode negative integer cannot be -0");
            }
            if (!integer_digits_.empty() && integer_digits_[0] == '0') {
                return fail(ErrorCode::InvalidInteger, position,
                            "Bencode integer has a leading zero");
            }
        }
        integer_digits_.push_back(static_cast<char>(byte));
        return true;
    }

    return fail(ErrorCode::InvalidInteger, position,
                "invalid byte inside Bencode integer");
}

bool StreamParser::handle_length_byte(uint8_t byte, Offset position) {
    if (byte == ':') {
        bool overflow = false;
        uint64_t length = parse_decimal_length(length_digits_, &overflow);
        if (overflow) {
            return fail(ErrorCode::LengthOverflow, position,
                        "Bencode string length exceeds uint64 range");
        }
        if (length > options_.max_string_length) {
            return fail(ErrorCode::LengthOverflow, token_start_,
                        "Bencode string length exceeds configured maximum");
        }

        string_length_ = length;
        payload_remaining_ = length;
        payload_.clear();
        if (length <= 16U * 1024U * 1024U) {
            payload_.reserve(static_cast<std::size_t>(length));
        }
        phase_ = Phase::StringPayload;
        stats_.pending_payload_bytes = payload_.size();

        if (length == 0) {
            return complete_string(position + 1);
        }
        return true;
    }

    if (byte >= '0' && byte <= '9') {
        if (length_digits_.size() >= 20U) {
            return fail(ErrorCode::LengthOverflow, position,
                        "Bencode string length has too many decimal digits");
        }
        length_digits_.push_back(static_cast<char>(byte));
        return true;
    }

    return fail(ErrorCode::InvalidLength, position,
                "invalid byte in Bencode string length");
}

bool StreamParser::open_container(bool is_dict, Offset position) {
    if (frames_.size() >= options_.max_depth) {
        return fail(ErrorCode::DepthLimit, position,
                    "Bencode container depth exceeds configured maximum");
    }

    Frame frame;
    frame.start = position;
    frame.is_dict = is_dict;
    frame.expecting_key = true;
    frames_.push_back(std::move(frame));

    stats_.containers_opened += 1;
    if (sink_ != nullptr) {
        Range range{position, 0};
        if (is_dict) {
            sink_->on_dict_start(range);
        } else {
            sink_->on_list_start(range);
        }
    }
    update_stack_stats();
    return true;
}

bool StreamParser::close_container(Offset end_marker_position) {
    if (frames_.empty()) {
        return fail(ErrorCode::UnexpectedEnd, end_marker_position,
                    "unexpected 'e' without an open list or dictionary");
    }

    Frame frame = std::move(frames_.back());
    frames_.pop_back();

    Range range{frame.start, end_marker_position + 1};
    if (frame.is_dict && !frame.expecting_key) {
        return fail(ErrorCode::DictValueExpected, end_marker_position,
                    "dictionary key has no complete value before 'e'");
    }

    if (sink_ != nullptr) {
        sink_->on_container_end(range);
    }
    update_stack_stats();

    if (frames_.empty()) {
        return mark_root_complete(range);
    }

    Frame& parent = frames_.back();
    if (parent.is_dict && !parent.expecting_key) {
        parent.expecting_key = true;
    }
    return true;
}

bool StreamParser::complete_integer(Offset end_position) {
    if (integer_digits_.empty()) {
        return fail(ErrorCode::InvalidInteger, end_position - 1,
                    "Bencode integer has no digits");
    }

    Range range{token_start_, end_position};
    auto [value, fits] = parse_decimal_integer(integer_digits_, integer_negative_);
    std::string decimal_text;
    if (integer_negative_) {
        decimal_text.push_back('-');
    }
    decimal_text += integer_digits_;

    if (sink_ != nullptr) {
        sink_->on_integer(range, decimal_text, value, fits);
    }
    stats_.values_emitted += 1;
    phase_ = Phase::ValueStart;

    if (frames_.empty()) {
        return mark_root_complete(range);
    }

    Frame& parent = frames_.back();
    if (parent.is_dict && parent.expecting_key) {
        return fail(ErrorCode::DictKeyNotString, range.begin,
                    "Bencode dictionary keys must be byte strings");
    }
    if (parent.is_dict && !parent.expecting_key) {
        parent.expecting_key = true;
    }
    return true;
}

bool StreamParser::complete_string(Offset end_position) {
    Range range{token_start_, end_position};
    phase_ = Phase::ValueStart;
    stats_.pending_payload_bytes = 0;

    if (!frames_.empty() && frames_.back().is_dict && frames_.back().expecting_key) {
        Frame& frame = frames_.back();
        std::string key = std::move(payload_);
        bool duplicate = false;

        if (frame.has_previous_key) {
            int order = key.compare(frame.previous_key);
            if (order < 0) {
                return fail(ErrorCode::DictKeyOrder, range.begin,
                            "dictionary keys are not sorted by raw byte order");
            }
            if (order == 0) {
                if (options_.reject_duplicate_keys) {
                    return fail(ErrorCode::DuplicateKey, range.begin,
                                "duplicate dictionary key");
                }
                duplicate = true;
            }
        }

        frame.previous_key = std::move(key);
        frame.has_previous_key = true;
        frame.expecting_key = false;

        if (sink_ != nullptr) {
            sink_->on_dict_key(range, frame.previous_key, duplicate);
        }
        stats_.values_emitted += 1;
        return true;
    }

    std::string bytes = std::move(payload_);
    if (sink_ != nullptr) {
        sink_->on_string(range, bytes);
    }
    stats_.values_emitted += 1;

    if (frames_.empty()) {
        return mark_root_complete(range);
    }

    Frame& parent = frames_.back();
    if (parent.is_dict && !parent.expecting_key) {
        parent.expecting_key = true;
    }
    return true;
}

bool StreamParser::mark_root_complete(Range range) {
    root_complete_ = true;
    root_end_ = range.end;
    return true;
}

void TreeBuilder::on_integer(Range range, std::string_view decimal_text,
                             int64_t value, bool fits_int64) {
    Value value_node;
    value_node.type = Type::Integer;
    value_node.range = range;
    value_node.integer_text = std::string(decimal_text);
    value_node.integer = value;
    value_node.integer_fits_int64 = fits_int64;
    submit_value(std::move(value_node));
}

void TreeBuilder::on_string(Range range, std::string_view bytes) {
    Value value_node;
    value_node.type = Type::String;
    value_node.range = range;
    value_node.bytes = std::string(bytes);
    submit_value(std::move(value_node));
}

void TreeBuilder::on_list_start(Range range) {
    BuilderFrame frame;
    frame.container.type = Type::List;
    frame.container.range.begin = range.begin;
    stack_.push_back(std::move(frame));
}

void TreeBuilder::on_dict_start(Range range) {
    BuilderFrame frame;
    frame.container.type = Type::Dict;
    frame.container.range.begin = range.begin;
    stack_.push_back(std::move(frame));
}

void TreeBuilder::on_dict_key(Range key_range, std::string_view key, bool duplicate) {
    if (stack_.empty()) {
        return;
    }
    BuilderFrame& frame = stack_.back();
    frame.pending_key = std::string(key);
    frame.pending_key_range = key_range;
    frame.pending_duplicate = duplicate;
    frame.expecting_key = false;

    if (duplicate) {
        Range first_range = key_range;
        for (auto it = frame.container.entries.rbegin(); it != frame.container.entries.rend(); ++it) {
            if (it->key == key) {
                first_range = it->key_range;
                break;
            }
        }
        document_.duplicate_keys.push_back(
            DuplicateKeyInfo{std::string(key), key_range, first_range,
                             frame.container.entries.size()});
    }
}

void TreeBuilder::on_container_end(Range range) {
    if (stack_.empty()) {
        return;
    }
    BuilderFrame frame = std::move(stack_.back());
    stack_.pop_back();
    frame.container.range.end = range.end;
    submit_value(std::move(frame.container));
}

void TreeBuilder::submit_value(Value value) {
    if (stack_.empty()) {
        root_ = std::move(value);
        has_root_ = true;
        return;
    }

    BuilderFrame& frame = stack_.back();
    if (frame.container.type == Type::List) {
        frame.container.items.push_back(std::move(value));
        return;
    }

    DictEntry entry;
    entry.key = std::move(frame.pending_key);
    entry.key_range = frame.pending_key_range;
    entry.value = std::move(value);
    entry.duplicate = frame.pending_duplicate;
    frame.container.entries.push_back(std::move(entry));

    frame.pending_key.clear();
    frame.pending_key_range = Range{};
    frame.pending_duplicate = false;
    frame.expecting_key = true;
}

Document TreeBuilder::take_document() {
    document_.root = std::move(root_);
    return std::move(document_);
}

ParseResult parse_bytes(const void* data, std::size_t size, const Options& options) {
    ParseResult result;
    TreeBuilder builder;
    StreamParser parser(options, &builder);

    bool fed = parser.feed(data, size);
    bool finished = fed && parser.finish();
    result.stats = parser.stats();

    if (!finished) {
        result.ok = false;
        result.error = parser.error();
        return result;
    }

    result.document = builder.take_document();
    result.document.bytes_consumed = parser.stats().bytes_fed;
    result.document.max_depth = parser.stats().max_depth;
    result.document.values = parser.stats().values_emitted;
    result.ok = true;
    return result;
}

ParseResult parse_string(std::string_view data, const Options& options) {
    return parse_bytes(data.data(), data.size(), options);
}

namespace {

void write_range_json(std::ostringstream& out, const Range& range, bool pretty, int depth) {
    const std::string pad = pretty ? indent_string(depth) : std::string();
    const std::string newline = pretty ? "\n" : "";
    const std::string colon = pretty ? ": " : ":";
    out << "{" << newline
        << pad << "\"begin\"" << colon << range.begin << ',' << newline
        << pad << "\"end\"" << colon << range.end << newline
        << (pretty ? indent_string(depth - 1) : "") << '}';
}

void write_value_json(std::ostringstream& out, const Value& value, bool pretty, int depth) {
    const std::string pad = pretty ? indent_string(depth) : std::string();
    const std::string child_pad = pretty ? indent_string(depth + 1) : std::string();
    const std::string newline = pretty ? "\n" : "";
    const std::string colon = pretty ? ": " : ":";
    const std::string comma = ",";

    out << '{' << newline;
    out << child_pad << "\"type\"" << colon << '"' << type_name(value.type) << '"' << comma << newline;
    out << child_pad << "\"range\"" << colon;
    write_range_json(out, value.range, pretty, depth + 1);
    out << comma << newline;

    if (value.type == Type::Integer) {
        out << child_pad << "\"integer_text\"" << colon;
        append_json_escaped_string(out, value.integer_text);
        out << comma << newline;
        out << child_pad << "\"integer_fits_int64\"" << colon
            << (value.integer_fits_int64 ? "true" : "false") << comma << newline;
        out << child_pad << "\"integer\"" << colon;
        if (value.integer_fits_int64) {
            out << value.integer;
        } else {
            out << "null";
        }
        out << newline << pad << '}';
        return;
    }

    if (value.type == Type::String) {
        out << child_pad << "\"length\"" << colon << value.bytes.size() << comma << newline;
        out << child_pad << "\"data_b64\"" << colon;
        append_json_escaped_string(out, base64_encode(value.bytes));
        out << comma << newline;
        out << child_pad << "\"data_hex\"" << colon;
        append_json_escaped_string(out, hex_encode(value.bytes));
        out << newline << pad << '}';
        return;
    }

    if (value.type == Type::List) {
        out << child_pad << "\"items\"" << colon << '[';
        if (value.items.empty()) {
            out << ']';
        } else if (pretty) {
            out << newline;
            for (std::size_t i = 0; i < value.items.size(); ++i) {
                out << indent_string(depth + 2);
                write_value_json(out, value.items[i], true, depth + 2);
                if (i + 1 != value.items.size()) {
                    out << ',';
                }
                out << newline;
            }
            out << child_pad << ']';
        } else {
            for (std::size_t i = 0; i < value.items.size(); ++i) {
                if (i != 0) {
                    out << ',';
                }
                write_value_json(out, value.items[i], false, depth + 1);
            }
            out << ']';
        }
        out << newline << pad << '}';
        return;
    }

    out << child_pad << "\"entries\"" << colon << '[';
    if (value.entries.empty()) {
        out << ']';
    } else if (pretty) {
        out << newline;
        for (std::size_t i = 0; i < value.entries.size(); ++i) {
            const DictEntry& entry = value.entries[i];
            out << indent_string(depth + 2) << '{';
            out << newline << indent_string(depth + 3) << "\"key_b64\"" << colon;
            append_json_escaped_string(out, base64_encode(entry.key));
            out << comma << newline;
            out << indent_string(depth + 3) << "\"key_hex\"" << colon;
            append_json_escaped_string(out, hex_encode(entry.key));
            out << comma << newline;
            out << indent_string(depth + 3) << "\"key_range\"" << colon;
            write_range_json(out, entry.key_range, true, depth + 3);
            out << comma << newline;
            out << indent_string(depth + 3) << "\"duplicate\"" << colon
                << (entry.duplicate ? "true" : "false") << comma << newline;
            out << indent_string(depth + 3) << "\"value\"" << colon;
            write_value_json(out, entry.value, true, depth + 3);
            out << newline << indent_string(depth + 2) << '}';
            if (i + 1 != value.entries.size()) {
                out << ',';
            }
            out << newline;
        }
        out << child_pad << ']';
    } else {
        for (std::size_t i = 0; i < value.entries.size(); ++i) {
            const DictEntry& entry = value.entries[i];
            if (i != 0) {
                out << ',';
            }
            out << '{';
            out << "\"key_b64\"" << colon;
            append_json_escaped_string(out, base64_encode(entry.key));
            out << comma << "\"key_hex\"" << colon;
            append_json_escaped_string(out, hex_encode(entry.key));
            out << comma << "\"key_range\"" << colon;
            write_range_json(out, entry.key_range, false, depth + 1);
            out << comma << "\"duplicate\"" << colon << (entry.duplicate ? "true" : "false");
            out << comma << "\"value\"" << colon;
            write_value_json(out, entry.value, false, depth + 1);
            out << '}';
        }
        out << ']';
    }
    out << newline << pad << '}';
}

} // namespace

namespace {

std::string pretty_print_json(std::string_view input) {
    std::string output;
    output.reserve(input.size() + input.size() / 4U);
    int indent = 0;
    bool in_string = false;
    bool escaped = false;

    for (char raw : input) {
        unsigned char c = static_cast<unsigned char>(raw);
        if (in_string) {
            output.push_back(raw);
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }

        if (c == '"') {
            in_string = true;
            output.push_back(raw);
        } else if (c == '{' || c == '[') {
            output.push_back(raw);
            ++indent;
            output.push_back('\n');
            output.append(static_cast<std::size_t>(indent) * 2U, ' ');
        } else if (c == '}' || c == ']') {
            --indent;
            output.push_back('\n');
            output.append(static_cast<std::size_t>(indent) * 2U, ' ');
            output.push_back(raw);
        } else if (c == ',') {
            output.push_back(',');
            output.push_back('\n');
            output.append(static_cast<std::size_t>(indent) * 2U, ' ');
        } else if (c == ':') {
            output.push_back(':');
            output.push_back(' ');
        } else if (std::isspace(c)) {
            continue;
        } else {
            output.push_back(raw);
        }
    }
    return output;
}

} // namespace

std::string to_json(const Value& value, bool pretty) {
    std::ostringstream out;
    write_value_json(out, value, pretty, 0);
    std::string rendered = out.str();
    return pretty ? pretty_print_json(rendered) : rendered;
}

std::string document_to_json(const Document& document, bool pretty) {
    std::ostringstream out;
    const std::string newline = pretty ? "\n" : "";
    const std::string colon = pretty ? ": " : ":";
    out << '{' << newline
        << (pretty ? "  " : "") << "\"ok\"" << colon << "true," << newline
        << (pretty ? "  " : "") << "\"bytes_consumed\"" << colon << document.bytes_consumed << ',' << newline
        << (pretty ? "  " : "") << "\"max_depth\"" << colon << document.max_depth << ',' << newline
        << (pretty ? "  " : "") << "\"values\"" << colon << document.values << ',' << newline
        << (pretty ? "  " : "") << "\"duplicate_keys\"" << colon << '[';

    for (std::size_t i = 0; i < document.duplicate_keys.size(); ++i) {
        const DuplicateKeyInfo& info = document.duplicate_keys[i];
        if (i != 0) {
            out << ',';
        }
        out << '{';
        out << "\"key_b64\"" << colon;
        append_json_escaped_string(out, base64_encode(info.key));
        out << ",\"key_hex\"" << colon;
        append_json_escaped_string(out, hex_encode(info.key));
        out << ",\"key_range\"" << colon;
        write_range_json(out, info.key_range, false, 1);
        out << ",\"first_key_range\"" << colon;
        write_range_json(out, info.first_key_range, false, 1);
        out << ",\"entry_index\"" << colon << info.entry_index << '}';
    }
    out << "]," << newline
        << (pretty ? "  " : "") << "\"root\"" << colon;
    write_value_json(out, document.root, pretty, 1);
    out << newline << '}';
    std::string rendered = out.str();
    return pretty ? pretty_print_json(rendered) : rendered;
}

std::string error_to_json(const Error& error, bool pretty) {
    std::ostringstream out;
    const std::string newline = pretty ? "\n" : "";
    const std::string colon = pretty ? ": " : ":";
    out << '{' << newline
        << (pretty ? "  " : "") << "\"ok\"" << colon << "false," << newline
        << (pretty ? "  " : "") << "\"error\"" << colon << '{' << newline
        << (pretty ? "    " : "") << "\"code\"" << colon << '"' << error.code_name() << "\"," << newline
        << (pretty ? "    " : "") << "\"offset\"" << colon << error.offset << ',' << newline
        << (pretty ? "    " : "") << "\"path\"" << colon;
    append_json_escaped_string(out, error.path);
    out << ',' << newline
        << (pretty ? "    " : "") << "\"message\"" << colon;
    append_json_escaped_string(out, error.message);
    out << newline
        << (pretty ? "  " : "") << '}' << newline << '}';
    std::string rendered = out.str();
    return pretty ? pretty_print_json(rendered) : rendered;
}

} // namespace bencode
