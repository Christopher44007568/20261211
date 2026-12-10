#include "plystream/plystream.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/stat.h>
#include <utility>

namespace plystream {

namespace {

constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kFingerprintSeed = 0x9e3779b97f4a7c15ULL;

uint64_t mix_fingerprint(uint64_t hash, uint64_t value) {
    uint64_t mixed = value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    return hash ^ (mixed ^ (mixed >> 31));
}

const std::array<TypeInfo, 10> kTypeInfos = {{
    {ScalarType::Int8, "int8", "char", 1, true, true},
    {ScalarType::UInt8, "uint8", "uchar", 1, true, false},
    {ScalarType::Int16, "int16", "short", 2, true, true},
    {ScalarType::UInt16, "uint16", "ushort", 2, true, false},
    {ScalarType::Int32, "int32", "int", 4, true, true},
    {ScalarType::UInt32, "uint32", "uint", 4, true, false},
    {ScalarType::Int64, "int64", "int64", 8, true, true},
    {ScalarType::UInt64, "uint64", "uint64", 8, true, false},
    {ScalarType::Float32, "float32", "float", 4, false, false},
    {ScalarType::Float64, "float64", "double", 8, false, false},
}};

void fail(const std::string& code, const std::string& message, uint64_t offset) {
    throw PlyException(ParseError{code, message, offset});
}

std::vector<std::string_view> tokenize(std::string_view line) {
    std::vector<std::string_view> tokens;
    size_t begin = 0;
    while (begin < line.size()) {
        while (begin < line.size() &&
               std::isspace(static_cast<unsigned char>(line[begin])) != 0) {
            ++begin;
        }
        if (begin == line.size()) {
            break;
        }
        size_t end = begin;
        while (end < line.size() &&
               std::isspace(static_cast<unsigned char>(line[end])) == 0) {
            ++end;
        }
        tokens.push_back(line.substr(begin, end - begin));
        begin = end;
    }
    return tokens;
}

bool parse_decimal_count(std::string_view text, uint64_t& value) {
    if (text.empty()) {
        return false;
    }
    uint64_t result = 0;
    for (char raw_char : text) {
        const unsigned char digit_char = static_cast<unsigned char>(raw_char);
        if (digit_char < '0' || digit_char > '9') {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(digit_char - '0');
        if (result > (UINT64_MAX - digit) / 10) {
            return false;
        }
        result = result * 10 + digit;
    }
    value = result;
    return true;
}

uint64_t decode_little_endian(const uint8_t* bytes, size_t width) {
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
    }
    return value;
}

uint64_t decode_big_endian(const uint8_t* bytes, size_t width) {
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value = (value << 8) | static_cast<uint64_t>(bytes[i]);
    }
    return value;
}

class BufferedReader {
public:
    explicit BufferedReader(size_t capacity) : buffer_(capacity) {}
    virtual ~BufferedReader() = default;
    BufferedReader(const BufferedReader&) = delete;
    BufferedReader& operator=(const BufferedReader&) = delete;

    uint64_t offset() const {
        return total_read_ - (buffer_length_ - buffer_position_);
    }

    size_t capacity() const {
        return buffer_.size();
    }

    virtual bool source_size(uint64_t& size) const {
        (void)size;
        return false;
    }

    const uint8_t* take(size_t count) {
        if (count > buffer_.size()) {
            return nullptr;
        }

        const size_t available = buffer_length_ - buffer_position_;
        if (available < count) {
            const size_t kept = available;
            if (buffer_position_ != 0 && kept != 0) {
                std::memmove(buffer_.data(), buffer_.data() + buffer_position_, kept);
            }
            buffer_length_ = kept;
            buffer_position_ = 0;

            while (buffer_length_ < count) {
                const size_t wanted = buffer_.size() - buffer_length_;
                const size_t read_count = read_more(buffer_.data() + buffer_length_, wanted);
                total_read_ += read_count;
                buffer_length_ += read_count;
                if (read_count == 0) {
                    break;
                }
            }
        }

        if (buffer_length_ - buffer_position_ < count) {
            return nullptr;
        }
        const uint8_t* result = buffer_.data() + buffer_position_;
        buffer_position_ += count;
        return result;
    }

    int peek_byte() {
        if (buffer_position_ == buffer_length_) {
            const size_t read_count = read_more(buffer_.data(), buffer_.size());
            total_read_ += read_count;
            buffer_length_ = read_count;
            buffer_position_ = 0;
            if (read_count == 0) {
                return EOF;
            }
        }
        return buffer_[buffer_position_];
    }

    int get_byte() {
        const int value = peek_byte();
        if (value != EOF) {
            ++buffer_position_;
        }
        return value;
    }

    bool read_line(std::string& line) {
        line.clear();
        while (true) {
            const int byte = get_byte();
            if (byte == EOF) {
                return false;
            }
            if (byte == '\n') {
                return true;
            }
            if (byte == '\r') {
                if (peek_byte() == '\n') {
                    get_byte();
                }
                return true;
            }
            line.push_back(static_cast<char>(byte));
        }
    }

    bool read_token(std::string& token) {
        token.clear();
        while (true) {
            const int byte = peek_byte();
            if (byte == EOF) {
                return false;
            }
            if (std::isspace(static_cast<unsigned char>(byte)) == 0) {
                break;
            }
            get_byte();
        }

        while (true) {
            const int byte = peek_byte();
            if (byte == EOF || std::isspace(static_cast<unsigned char>(byte)) != 0) {
                break;
            }
            token.push_back(static_cast<char>(get_byte()));
        }
        return !token.empty();
    }

    bool consume_ascii_whitespace_to_end() {
        while (true) {
            const int byte = peek_byte();
            if (byte == EOF) {
                return true;
            }
            if (std::isspace(static_cast<unsigned char>(byte)) == 0) {
                return false;
            }
            get_byte();
        }
    }

protected:
    virtual size_t read_more(uint8_t* destination, size_t length) = 0;

private:
    std::vector<uint8_t> buffer_;
    size_t buffer_position_ = 0;
    size_t buffer_length_ = 0;
    uint64_t total_read_ = 0;
};

class FileBufferedReader final : public BufferedReader {
public:
    FileBufferedReader(FILE* file, size_t capacity)
        : BufferedReader(capacity), file_(file) {}

    bool source_size(uint64_t& size) const override {
        struct stat status {};
        if (fstat(fileno(file_), &status) != 0) {
            return false;
        }
        size = static_cast<uint64_t>(status.st_size);
        return true;
    }

protected:
    size_t read_more(uint8_t* destination, size_t length) override {
        return std::fread(destination, 1, length, file_);
    }

private:
    FILE* file_;
};

class MemoryBufferedReader final : public BufferedReader {
public:
    MemoryBufferedReader(const uint8_t* data, size_t size, size_t capacity)
        : BufferedReader(capacity), data_(data), size_(size) {}

    bool source_size(uint64_t& size) const override {
        size = size_;
        return true;
    }

protected:
    size_t read_more(uint8_t* destination, size_t length) override {
        const size_t available = size_ - position_;
        const size_t count = std::min(length, available);
        if (count != 0) {
            std::memcpy(destination, data_ + position_, count);
            position_ += count;
        }
        return count;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t position_ = 0;
};

class PLYParser {
public:
    PLYParser(BufferedReader& reader, Options options, RecordSink* sink)
        : reader_(reader), options_(options), sink_(sink) {
        stats_.data_fingerprint = kFingerprintSeed;
        stats_.face_index_fingerprint = kFingerprintSeed;
    }

    ParseResult run() {
        parse_header();
        parse_data();

        const uint64_t header_memory = header_.memory_bytes();
        stats_.stream_state_bytes = reader_.capacity() + header_memory;

        ParseResult result;
        result.header = std::move(header_);
        result.stats = stats_;
        return result;
    }

private:
    void parse_header() {
        std::string line;
        bool format_seen = false;

        while (true) {
            const uint64_t line_start = reader_.offset();
            const bool terminated = reader_.read_line(line);
            if (!terminated) {
                fail("MissingEndHeader", "PLY header is truncated before end_header",
                     reader_.offset());
            }

            const std::vector<std::string_view> tokens = tokenize(line);
            if (tokens.empty()) {
                continue;
            }

            if (tokens[0] == "ply") {
                if (line_start != 0 || tokens.size() != 1) {
                    fail("InvalidMagic", "the first PLY header line must be exactly 'ply'",
                         line_start);
                }
                continue;
            }

            if (tokens[0] == "format") {
                if (format_seen) {
                    fail("DuplicateFormat", "the PLY header contains more than one format line",
                         line_start);
                }
                if (tokens.size() != 3) {
                    fail("HeaderSyntax", "format must be 'format <encoding> <version>'",
                         line_start);
                }
                if (tokens[2] != "1.0") {
                    fail("UnsupportedVersion", "only PLY format version 1.0 is supported",
                         line_start);
                }
                if (tokens[1] == "ascii") {
                    header_.encoding = Encoding::Ascii;
                } else if (tokens[1] == "binary_little_endian") {
                    header_.encoding = Encoding::BinaryLittleEndian;
                } else if (tokens[1] == "binary_big_endian") {
                    header_.encoding = Encoding::BinaryBigEndian;
                } else {
                    fail("UnknownEncoding", "unknown PLY encoding '" + std::string(tokens[1]) + "'",
                         line_start);
                }
                header_.version = "1.0";
                format_seen = true;
                continue;
            }

            if (tokens[0] == "comment") {
                header_.comments.push_back(rest_after_keyword(line, tokens[0].size()));
                continue;
            }

            if (tokens[0] == "obj_info") {
                header_.object_information.push_back(
                    rest_after_keyword(line, tokens[0].size()));
                continue;
            }

            if (tokens[0] == "element") {
                parse_element_declaration(tokens, line_start);
                continue;
            }

            if (tokens[0] == "property") {
                parse_property_declaration(tokens, line_start);
                continue;
            }

            if (tokens[0] == "end_header") {
                if (tokens.size() != 1) {
                    fail("HeaderSyntax", "end_header must be a standalone header line",
                         line_start);
                }
                if (!format_seen) {
                    fail("FormatMissing", "PLY header has no format declaration", line_start);
                }
                header_.header_end_offset = reader_.offset();
                stats_.header_bytes = header_.header_end_offset;
                return;
            }

            fail("UnknownHeaderDirective",
                 "unknown PLY header directive '" + std::string(tokens[0]) + "'", line_start);
        }
    }

    static std::string rest_after_keyword(const std::string& line, size_t keyword_length) {
        std::string rest = line.substr(std::min(keyword_length, line.size()));
        const size_t first = rest.find_first_not_of(" \t");
        if (first == std::string::npos) {
            return {};
        }
        return rest.substr(first);
    }

    void parse_element_declaration(const std::vector<std::string_view>& tokens, uint64_t offset) {
        if (tokens.size() != 3) {
            fail("HeaderSyntax", "element declaration must be 'element <name> <count>'", offset);
        }
        uint64_t count = 0;
        if (!parse_decimal_count(tokens[2], count)) {
            fail("InvalidElementCount", "element count must be a non-negative decimal integer",
                 offset);
        }
        const std::string name(tokens[1]);
        if (header_.find_element(name) != nullptr) {
            fail("DuplicateElement", "duplicate element name '" + name + "'", offset);
        }
        Element element;
        element.name = std::move(name);
        element.count = count;
        header_.elements.push_back(std::move(element));
    }

    void parse_property_declaration(const std::vector<std::string_view>& tokens, uint64_t offset) {
        if (header_.elements.empty()) {
            fail("PropertyWithoutElement", "property declaration appears before any element",
                 offset);
        }
        Element& element = header_.elements.back();

        Property property;
        if (tokens.size() == 5 && tokens[1] == "list") {
            ScalarType count_type{};
            ScalarType item_type{};
            if (!parse_type_name(tokens[2], count_type) || !type_info(count_type).is_integer) {
                fail("InvalidPropertyDeclaration",
                     "list count type must be an integer PLY type", offset);
            }
            if (!parse_type_name(tokens[3], item_type)) {
                fail("UnknownPropertyType",
                     "unknown list item type '" + std::string(tokens[3]) + "'", offset);
            }
            property.is_list = true;
            property.count_type = count_type;
            property.value_type = item_type;
            property.name = std::string(tokens[4]);
        } else if (tokens.size() == 3) {
            ScalarType value_type{};
            if (!parse_type_name(tokens[1], value_type)) {
                fail("UnknownPropertyType",
                     "unknown property type '" + std::string(tokens[1]) + "'", offset);
            }
            property.value_type = value_type;
            property.name = std::string(tokens[2]);
        } else {
            fail("InvalidPropertyDeclaration",
                 "property must be 'property <type> <name>' or "
                 "'property list <count-type> <item-type> <name>'",
                 offset);
        }

        if (property.name.empty()) {
            fail("InvalidPropertyDeclaration", "property name must not be empty", offset);
        }
        if (element.find_property(property.name) != nullptr) {
            fail("DuplicateProperty",
                 "duplicate property '" + property.name + "' in element '" + element.name + "'",
                 offset);
        }
        element.properties.push_back(std::move(property));
    }

    void parse_data() {
        const Element* vertex_element = header_.find_element("vertex");
        has_vertex_element_ = vertex_element != nullptr;
        vertex_count_ = has_vertex_element_ ? vertex_element->count : 0;

        for (Element& element : header_.elements) {
            for (Property& property : element.properties) {
                property.face_index_role = is_face_index_property(element, property);
            }
        }

        if (sink_ != nullptr) {
            sink_->on_header(header_);
        }

        for (size_t element_index = 0; element_index < header_.elements.size(); ++element_index) {
            const Element& element = header_.elements[element_index];
            if (sink_ != nullptr) {
                sink_->on_element_begin(element, static_cast<uint64_t>(element_index));
            }
            check_fixed_element_bounds(element);

            for (uint64_t record_index = 0; record_index < element.count; ++record_index) {
                parse_record(element, record_index);
            }

            if (sink_ != nullptr) {
                sink_->on_element_end(element);
            }
        }

        if (options_.reject_trailing_bytes) {
            check_no_trailing_bytes();
        }
    }

    void check_fixed_element_bounds(const Element& element) {
        if (header_.encoding == Encoding::Ascii || element.has_variable_width_records()) {
            return;
        }
        uint64_t record_width = 0;
        for (const Property& property : element.properties) {
            if (property.is_list) {
                return;
            }
            const uint64_t width = property.scalar_width();
            if (__builtin_add_overflow(record_width, width, &record_width)) {
                fail("CountOverflow", "fixed element record width overflows uint64",
                     reader_.offset());
            }
        }

        uint64_t block_bytes = 0;
        if (__builtin_mul_overflow(element.count, record_width, &block_bytes)) {
            fail("CountOverflow", "declared element byte count overflows uint64",
                 reader_.offset());
        }

        uint64_t source_size = 0;
        if (reader_.source_size(source_size)) {
            const uint64_t current = reader_.offset();
            if (current > source_size || block_bytes > source_size - current) {
                fail("ElementBlockExceedsFile",
                     "element '" + element.name + "' declares more bytes than remain in the file",
                     current);
            }
        }
    }

    void parse_record(const Element& element, uint64_t record_index) {
        if (sink_ != nullptr) {
            sink_->on_record_begin(element, record_index);
        }
        ++stats_.records;

        for (const Property& property : element.properties) {
            if (!property.is_list) {
                Value value = read_value(property.value_type);
                ++stats_.scalar_values;
                hash_value(value);
                if (sink_ != nullptr) {
                    sink_->on_scalar(element, property, record_index, value);
                }
                continue;
            }

            const Value count_value = read_value(property.count_type);
            const uint64_t list_length = list_count_from_value(count_value);
            ++stats_.lists;
            stats_.data_fingerprint =
                mix_fingerprint(stats_.data_fingerprint, list_length);

            if (sink_ != nullptr) {
                sink_->on_list_begin(element, property, record_index, list_length);
            }

            const bool check_face_bound =
                options_.validate_face_bounds && property.face_index_role;

            for (uint64_t item_index = 0; item_index < list_length; ++item_index) {
                Value item = read_value(property.value_type);
                ++stats_.list_items;
                hash_value(item);

                if (check_face_bound) {
                    check_face_index(property, item);
                }
                if (sink_ != nullptr) {
                    sink_->on_list_item(element, property, record_index, item_index, item);
                }
            }

            if (sink_ != nullptr) {
                sink_->on_list_end(element, property, record_index, list_length);
            }
        }

        if (sink_ != nullptr) {
            sink_->on_record_end(element, record_index);
        }
    }

    uint64_t list_count_from_value(const Value& value) const {
        if (!value.is_integer) {
            fail("ListCountTypeNotInteger", "list count is not an integer", reader_.offset());
        }
        const TypeInfo& info = type_info(value.type);
        if (info.is_signed) {
            const int64_t signed_count = value.signed_integer();
            if (signed_count < 0) {
                fail("NegativeListCount", "a PLY list length cannot be negative",
                     reader_.offset());
            }
            return static_cast<uint64_t>(signed_count);
        }
        return value.bits;
    }

    void check_face_index(const Property& property, const Value& value) {
        uint64_t index = 0;
        const TypeInfo& info = type_info(value.type);
        if (info.is_signed) {
            const int64_t signed_index = value.signed_integer();
            if (signed_index < 0) {
                fail("FaceIndexOutOfBounds",
                     "face index property '" + property.name + "' contains a negative index",
                     reader_.offset());
            }
            index = static_cast<uint64_t>(signed_index);
        } else {
            index = value.bits;
        }

        stats_.face_bounds_checked = true;
        ++stats_.face_index_count;
        stats_.face_index_min = std::min(stats_.face_index_min, index);
        stats_.face_index_max = std::max(stats_.face_index_max, index);
        stats_.face_index_fingerprint =
            mix_fingerprint(stats_.face_index_fingerprint, index);

        if (has_vertex_element_ && index >= vertex_count_) {
            fail("FaceIndexOutOfBounds",
                 "face index " + std::to_string(index) + " is outside vertex count " +
                     std::to_string(vertex_count_),
                 reader_.offset());
        }
    }

    Value read_value(ScalarType type) {
        if (header_.encoding == Encoding::Ascii) {
            return read_ascii_value(type);
        }
        return read_binary_value(type);
    }

    Value read_binary_value(ScalarType type) {
        const TypeInfo& info = type_info(type);
        const uint64_t at = reader_.offset();
        const uint8_t* bytes = reader_.take(info.width);
        if (bytes == nullptr) {
            fail("TruncatedData",
                 "file ends while reading a " + std::string(info.primary_name) + " value", at);
        }

        const uint64_t raw = header_.encoding == Encoding::BinaryBigEndian
                                 ? decode_big_endian(bytes, info.width)
                                 : decode_little_endian(bytes, info.width);

        Value value;
        value.type = type;
        value.is_integer = info.is_integer;
        value.bits = raw;
        if (!info.is_integer) {
            if (type == ScalarType::Float32) {
                const uint32_t bits = static_cast<uint32_t>(raw);
                float floating = 0.0F;
                std::memcpy(&floating, &bits, sizeof(floating));
                value.floating = static_cast<double>(floating);
            } else {
                double floating = 0.0;
                std::memcpy(&floating, &raw, sizeof(floating));
                value.floating = floating;
            }
        }
        return value;
    }

    Value read_ascii_value(ScalarType type) {
        const uint64_t before_token = reader_.offset();
        std::string token;
        if (!reader_.read_token(token)) {
            fail("TruncatedData", "file ends while reading an ASCII PLY value", before_token);
        }

        Value value;
        value.type = type;
        const TypeInfo& info = type_info(type);
        if (info.is_integer) {
            if (!parse_ascii_integer(token, type, value)) {
                fail("InvalidNumericValue",
                     "'" + token + "' is not a valid " + std::string(info.primary_name) +
                         " value",
                     before_token);
            }
            return value;
        }

        errno = 0;
        char* end = nullptr;
        if (type == ScalarType::Float32) {
            const float parsed = std::strtof(token.c_str(), &end);
            if (end != token.c_str() + token.size() || errno == ERANGE) {
                fail("InvalidNumericValue",
                     "'" + token + "' is not a valid float32 value", before_token);
            }
            uint32_t bits = 0;
            std::memcpy(&bits, &parsed, sizeof(bits));
            value.bits = bits;
            value.floating = static_cast<double>(parsed);
        } else {
            const double parsed = std::strtod(token.c_str(), &end);
            if (end != token.c_str() + token.size() || errno == ERANGE) {
                fail("InvalidNumericValue",
                     "'" + token + "' is not a valid float64 value", before_token);
            }
            uint64_t bits = 0;
            std::memcpy(&bits, &parsed, sizeof(bits));
            value.bits = bits;
            value.floating = parsed;
        }
        return value;
    }

    static bool parse_ascii_integer(const std::string& token, ScalarType type, Value& value) {
        if (token.empty()) {
            return false;
        }
        size_t digit_begin = 0;
        bool negative = false;
        if (token[0] == '+' || token[0] == '-') {
            negative = token[0] == '-';
            digit_begin = 1;
            if (token.size() == 1) {
                return false;
            }
        }
        for (size_t i = digit_begin; i < token.size(); ++i) {
            if (token[i] < '0' || token[i] > '9') {
                return false;
            }
        }

        value.is_integer = true;
        value.type = type;
        const uint64_t bit_width = static_cast<uint64_t>(type_info(type).width) * 8;
        const uint64_t mask = bit_width == 64 ? UINT64_MAX : ((1ULL << bit_width) - 1);

        if (type_info(type).is_signed) {
            errno = 0;
            char* end = nullptr;
            const long long parsed = std::strtoll(token.c_str(), &end, 10);
            if (end != token.c_str() + token.size() || errno == ERANGE) {
                return false;
            }
            switch (type) {
                case ScalarType::Int8:
                    if (parsed < -128 || parsed > 127) return false;
                    break;
                case ScalarType::Int16:
                    if (parsed < -32768 || parsed > 32767) return false;
                    break;
                case ScalarType::Int32:
                    if (parsed < -2147483647LL - 1 || parsed > 2147483647LL) return false;
                    break;
                case ScalarType::Int64:
                    break;
                default:
                    return false;
            }
            value.bits = static_cast<uint64_t>(parsed) & mask;
            return true;
        }

        if (negative) {
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(token.c_str(), &end, 10);
        if (end != token.c_str() + token.size() || errno == ERANGE) {
            return false;
        }
        switch (type) {
            case ScalarType::UInt8:
                if (parsed > 255ULL) return false;
                break;
            case ScalarType::UInt16:
                if (parsed > 65535ULL) return false;
                break;
            case ScalarType::UInt32:
                if (parsed > 4294967295ULL) return false;
                break;
            case ScalarType::UInt64:
                break;
            default:
                return false;
        }
        value.bits = static_cast<uint64_t>(parsed) & mask;
        return true;
    }

    void hash_value(const Value& value) {
        const uint64_t tagged_bits =
            value.bits ^ (value.is_integer ? 0x1000000000000000ULL
                                           : 0x2000000000000000ULL);
        stats_.data_fingerprint =
            mix_fingerprint(stats_.data_fingerprint, tagged_bits);
    }

    void check_no_trailing_bytes() {
        if (header_.encoding == Encoding::Ascii) {
            if (!reader_.consume_ascii_whitespace_to_end()) {
                fail("TrailingData", "unexpected non-whitespace bytes follow the declared PLY elements",
                     reader_.offset());
            }
            return;
        }
        if (reader_.peek_byte() != EOF) {
            fail("TrailingData", "unexpected bytes follow the declared binary PLY elements",
                 reader_.offset());
        }
    }

    BufferedReader& reader_;
    Options options_;
    RecordSink* sink_;
    Header header_;
    StreamStats stats_;
    bool has_vertex_element_ = false;
    uint64_t vertex_count_ = 0;
};

ParseResult parse_reader(BufferedReader& reader, const Options& options, RecordSink* sink) {
    Options effective = options;
    if (effective.buffer_size < 4096) {
        effective.buffer_size = 4096;
    }
    PLYParser parser(reader, effective, sink);
    return parser.run();
}

}  // namespace

const TypeInfo& type_info(ScalarType type) {
    for (const TypeInfo& info : kTypeInfos) {
        if (info.type == type) {
            return info;
        }
    }
    throw PlyException(ParseError{"UnknownPropertyType", "internal unknown scalar type", 0});
}

bool parse_type_name(std::string_view name, ScalarType& type) {
    for (const TypeInfo& info : kTypeInfos) {
        if (name == info.canonical_name || name == info.primary_name) {
            type = info.type;
            return true;
        }
    }
    return false;
}

std::string_view type_name(ScalarType type) {
    return type_info(type).primary_name;
}

uint64_t Property::scalar_width() const {
    return type_info(value_type).width;
}

const Property* Element::find_property(std::string_view name) const {
    for (const Property& property : properties) {
        if (property.name == name) {
            return &property;
        }
    }
    return nullptr;
}

bool Element::has_variable_width_records() const {
    for (const Property& property : properties) {
        if (property.is_list) {
            return true;
        }
    }
    return false;
}

uint64_t Element::fixed_record_width() const {
    uint64_t width = 0;
    for (const Property& property : properties) {
        if (!property.is_list) {
            width += property.scalar_width();
        }
    }
    return width;
}

uint64_t Property::memory_bytes() const {
    return sizeof(Property) + name.capacity();
}

uint64_t Element::memory_bytes() const {
    uint64_t total = sizeof(Element) + name.capacity() +
                     properties.capacity() * sizeof(Property);
    for (const Property& property : properties) {
        total += property.memory_bytes();
    }
    return total;
}

const Element* Header::find_element(std::string_view name) const {
    for (const Element& element : elements) {
        if (element.name == name) {
            return &element;
        }
    }
    return nullptr;
}

uint64_t Header::memory_bytes() const {
    uint64_t total = sizeof(Header);
    for (const std::string& comment : comments) {
        total += sizeof(std::string) + comment.capacity();
    }
    for (const std::string& info : object_information) {
        total += sizeof(std::string) + info.capacity();
    }
    total += elements.capacity() * sizeof(Element);
    for (const Element& element : elements) {
        total += element.memory_bytes();
    }
    return total;
}

PlyException::PlyException(ParseError error)
    : std::runtime_error(error.code + ": " + error.message), error_(std::move(error)) {}

const ParseError& PlyException::error() const noexcept {
    return error_;
}

int64_t Value::signed_integer() const {
    if (!is_integer) {
        return 0;
    }
    switch (type) {
        case ScalarType::Int8:
            return static_cast<int64_t>(static_cast<int8_t>(bits));
        case ScalarType::Int16:
            return static_cast<int64_t>(static_cast<int16_t>(bits));
        case ScalarType::Int32:
            return static_cast<int64_t>(static_cast<int32_t>(bits));
        case ScalarType::Int64:
            return static_cast<int64_t>(bits);
        default:
            return static_cast<int64_t>(bits);
    }
}

uint64_t Value::unsigned_integer() const {
    if (is_integer && type_info(type).is_signed) {
        return static_cast<uint64_t>(signed_integer());
    }
    return bits;
}

RecordSink::~RecordSink() = default;

bool is_face_index_property(const Element& element, const Property& property) {
    if (!property.is_list || !type_info(property.value_type).is_integer) {
        return false;
    }

    std::string name;
    name.reserve(property.name.size());
    for (char c : property.name) {
        name.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (name == "vertex_indices" || name == "vertex_index" || name == "vertex_ids" ||
        name == "vertex_id") {
        return true;
    }

    std::string element_name;
    element_name.reserve(element.name.size());
    for (char c : element.name) {
        element_name.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    const bool face_element = element_name == "face" || element_name == "faces" ||
                              element_name == "polygon" || element_name == "polygons";
    return face_element && (name == "indices" || name == "index");
}

uint64_t fnv1a64_update(uint64_t hash, const uint8_t* data, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= kFnvPrime;
    }
    return hash;
}

uint64_t fnv1a64_u64(uint64_t hash, uint64_t value) {
    uint8_t bytes[8];
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        bytes[i] = static_cast<uint8_t>((value >> (8 * i)) & 0xffU);
    }
    return fnv1a64_update(hash, bytes, sizeof(bytes));
}

ParseResult parse_file(const std::string& path, RecordSink* sink, Options options) {
    auto close_file = [](FILE* handle) {
        if (handle != nullptr) {
            std::fclose(handle);
        }
    };
    std::unique_ptr<FILE, decltype(close_file)> file(std::fopen(path.c_str(), "rb"),
                                                    close_file);
    if (file == nullptr) {
        throw PlyException(ParseError{
            "FileOpenFailed", "cannot open PLY file '" + path + "': " + std::strerror(errno), 0});
    }
    if (options.buffer_size < 4096) {
        options.buffer_size = 64 * 1024;
    }
    FileBufferedReader reader(file.get(), options.buffer_size);
    return parse_reader(reader, options, sink);
}

ParseResult parse_memory(const uint8_t* data, size_t size, RecordSink* sink, Options options) {
    if (options.buffer_size < 4096) {
        options.buffer_size = 64 * 1024;
    }
    MemoryBufferedReader reader(data, size, options.buffer_size);
    return parse_reader(reader, options, sink);
}

}  // namespace plystream
