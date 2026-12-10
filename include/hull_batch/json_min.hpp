#ifndef HULL_BATCH_JSON_MIN_HPP
#define HULL_BATCH_JSON_MIN_HPP

#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hullbatch::json_min {

class Value {
public:
    enum class Type { Null, Boolean, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    std::string number_text;
    std::string string_value;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;

    const Value* find(const std::string& key) const {
        if (type != Type::Object) {
            return nullptr;
        }
        for (const auto& [object_key, value] : object) {
            if (object_key == key) {
                return &value;
            }
        }
        return nullptr;
    }

    std::string as_string(const std::string& fallback = "") const {
        if (type == Type::String) {
            return string_value;
        }
        if (type == Type::Number) {
            return number_text;
        }
        if (type == Type::Boolean) {
            return boolean ? "true" : "false";
        }
        return fallback;
    }
};

class Parser {
public:
    explicit Parser(std::string text) : text_(std::move(text)) {}

    Value parse() {
        skip_whitespace();
        Value value = parse_value();
        skip_whitespace();
        if (position_ != text_.size()) {
            throw std::invalid_argument("JSON input has trailing characters");
        }
        return value;
    }

private:
    std::string text_;
    size_t position_ = 0;

    [[noreturn]] void fail(const std::string& message) const {
        throw std::invalid_argument("JSON parse error at byte " +
                                   std::to_string(position_) + ": " + message);
    }

    char peek() const {
        if (position_ >= text_.size()) {
            throw std::invalid_argument("JSON input ended unexpectedly");
        }
        return text_[position_];
    }

    void advance() { ++position_; }

    void skip_whitespace() {
        while (position_ < text_.size() &&
               std::isspace(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }

    void expect_char(char expected) {
        if (peek() != expected) {
            fail(std::string("expected '") + expected + "'");
        }
        advance();
    }

    Value parse_value() {
        skip_whitespace();
        const char current = peek();
        if (current == '{') {
            return parse_object();
        }
        if (current == '[') {
            return parse_array();
        }
        if (current == '"') {
            Value value;
            value.type = Value::Type::String;
            value.string_value = parse_string();
            return value;
        }
        if (current == 't' || current == 'f') {
            return parse_boolean();
        }
        if (current == 'n') {
            return parse_null();
        }
        if (current == '-' || (current >= '0' && current <= '9')) {
            return parse_number();
        }
        fail("unexpected token");
    }

    std::string parse_string() {
        expect_char('"');
        std::string result;
        while (true) {
            const char current = peek();
            if (current == '"') {
                advance();
                return result;
            }
            if (current == '\\') {
                advance();
                const char escaped = peek();
                advance();
                switch (escaped) {
                    case '"': result.push_back('"'); break;
                    case '\\': result.push_back('\\'); break;
                    case '/': result.push_back('/'); break;
                    case 'b': result.push_back('\b'); break;
                    case 'f': result.push_back('\f'); break;
                    case 'n': result.push_back('\n'); break;
                    case 'r': result.push_back('\r'); break;
                    case 't': result.push_back('\t'); break;
                    case 'u': {
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char hex = peek();
                            advance();
                            code <<= 4;
                            if (hex >= '0' && hex <= '9') {
                                code += static_cast<unsigned>(hex - '0');
                            } else if (hex >= 'a' && hex <= 'f') {
                                code += static_cast<unsigned>(hex - 'a' + 10);
                            } else if (hex >= 'A' && hex <= 'F') {
                                code += static_cast<unsigned>(hex - 'A' + 10);
                            } else {
                                fail("invalid Unicode escape");
                            }
                        }
                        if (code <= 0x7f) {
                            result.push_back(static_cast<char>(code));
                        } else if (code <= 0x7ff) {
                            result.push_back(static_cast<char>(0xc0 | (code >> 6)));
                            result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
                        } else {
                            result.push_back(static_cast<char>(0xe0 | (code >> 12)));
                            result.push_back(
                                static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
                            result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
                        }
                        break;
                    }
                    default: fail("invalid string escape");
                }
            } else {
                result.push_back(current);
                advance();
            }
        }
    }

    Value parse_boolean() {
        if (text_.compare(position_, 4, "true") == 0) {
            position_ += 4;
            Value value;
            value.type = Value::Type::Boolean;
            value.boolean = true;
            return value;
        }
        if (text_.compare(position_, 5, "false") == 0) {
            position_ += 5;
            Value value;
            value.type = Value::Type::Boolean;
            value.boolean = false;
            return value;
        }
        fail("invalid boolean");
    }

    Value parse_null() {
        if (text_.compare(position_, 4, "null") == 0) {
            position_ += 4;
            return Value{};
        }
        fail("invalid null");
    }

    Value parse_number() {
        const size_t start = position_;
        if (peek() == '-') {
            advance();
        }
        while (position_ < text_.size()) {
            const char current = text_[position_];
            if ((current >= '0' && current <= '9') || current == '.' ||
                current == 'e' || current == 'E' || current == '+' ||
                current == '-') {
                advance();
            } else {
                break;
            }
        }
        Value value;
        value.type = Value::Type::Number;
        value.number_text = text_.substr(start, position_ - start);
        return value;
    }

    Value parse_array() {
        expect_char('[');
        Value value;
        value.type = Value::Type::Array;
        skip_whitespace();
        if (peek() == ']') {
            advance();
            return value;
        }
        while (true) {
            value.array.push_back(parse_value());
            skip_whitespace();
            const char current = peek();
            if (current == ',') {
                advance();
                continue;
            }
            if (current == ']') {
                advance();
                return value;
            }
            fail("expected ',' or ']' in array");
        }
    }

    Value parse_object() {
        expect_char('{');
        Value value;
        value.type = Value::Type::Object;
        skip_whitespace();
        if (peek() == '}') {
            advance();
            return value;
        }
        while (true) {
            skip_whitespace();
            const std::string key = parse_string();
            skip_whitespace();
            expect_char(':');
            value.object.emplace_back(key, parse_value());
            skip_whitespace();
            const char current = peek();
            if (current == ',') {
                advance();
                continue;
            }
            if (current == '}') {
                advance();
                return value;
            }
            fail("expected ',' or '}' in object");
        }
    }
};

} // namespace hullbatch::json_min

#endif
