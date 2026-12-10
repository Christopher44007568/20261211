#include "smiles/smiles.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <sstream>
#include <utility>

namespace smiles {

namespace {

struct ElementInfo {
    const char* symbol;
    int atomic_number;
};

constexpr ElementInfo kElements[] = {
    {"H", 1},  {"He", 2},  {"Li", 3},  {"Be", 4},  {"B", 5},   {"C", 6},
    {"N", 7},  {"O", 8},   {"F", 9},   {"Ne", 10}, {"Na", 11}, {"Mg", 12},
    {"Al", 13}, {"Si", 14}, {"P", 15},  {"S", 16},  {"Cl", 17}, {"Ar", 18},
    {"K", 19}, {"Ca", 20}, {"Sc", 21}, {"Ti", 22}, {"V", 23},  {"Cr", 24},
    {"Mn", 25}, {"Fe", 26}, {"Co", 27}, {"Ni", 28}, {"Cu", 29}, {"Zn", 30},
    {"Ga", 31}, {"Ge", 32}, {"As", 33}, {"Se", 34}, {"Br", 35}, {"Kr", 36},
    {"Rb", 37}, {"Sr", 38}, {"Y", 39},  {"Zr", 40}, {"Nb", 41}, {"Mo", 42},
    {"Tc", 43}, {"Ru", 44}, {"Rh", 45}, {"Pd", 46}, {"Ag", 47}, {"Cd", 48},
    {"In", 49}, {"Sn", 50}, {"Sb", 51}, {"Te", 52}, {"I", 53},  {"Xe", 54},
    {"Cs", 55}, {"Ba", 56}, {"La", 57}, {"Ce", 58}, {"Pr", 59}, {"Nd", 60},
    {"Pm", 61}, {"Sm", 62}, {"Eu", 63}, {"Gd", 64}, {"Tb", 65}, {"Dy", 66},
    {"Ho", 67}, {"Er", 68}, {"Tm", 69}, {"Yb", 70}, {"Lu", 71}, {"Hf", 72},
    {"Ta", 73}, {"W", 74},  {"Re", 75}, {"Os", 76}, {"Ir", 77}, {"Pt", 78},
    {"Au", 79}, {"Hg", 80}, {"Tl", 81}, {"Pb", 82}, {"Bi", 83}, {"Po", 84},
    {"At", 85}, {"Rn", 86}, {"Fr", 87}, {"Ra", 88}, {"Ac", 89}, {"Th", 90},
    {"Pa", 91}, {"U", 92},  {"Np", 93}, {"Pu", 94}, {"Am", 95}, {"Cm", 96},
    {"Bk", 97}, {"Cf", 98}, {"Es", 99}, {"Fm", 100}, {"Md", 101}, {"No", 102},
    {"Lr", 103}, {"Rf", 104}, {"Db", 105}, {"Sg", 106}, {"Bh", 107}, {"Hs", 108},
    {"Mt", 109}, {"Ds", 110}, {"Rg", 111}, {"Cn", 112}, {"Nh", 113}, {"Fl", 114},
    {"Mc", 115}, {"Lv", 116}, {"Ts", 117}, {"Og", 118},
};

int element_atomic_number(std::string_view symbol) {
    for (const ElementInfo& element : kElements) {
        if (symbol == element.symbol) return element.atomic_number;
    }
    return 0;
}

bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
bool is_ascii_lower(char c) { return c >= 'a' && c <= 'z'; }
bool is_ascii_upper(char c) { return c >= 'A' && c <= 'Z'; }

void copy_symbol(AtomRecord& atom, std::string_view symbol) {
    std::memset(atom.symbol, 0, sizeof(atom.symbol));
    const std::size_t count = std::min(symbol.size(), sizeof(atom.symbol) - 1);
    std::memcpy(atom.symbol, symbol.data(), count);
}

bool parse_decimal_prefix(std::string_view text, std::size_t& index,
                          uint64_t& value, uint64_t maximum,
                          ErrorCode code, uint64_t error_offset,
                          ParseError& error) {
    if (index >= text.size() || !is_ascii_digit(text[index])) return false;
    const std::size_t start = index;
    value = 0;
    while (index < text.size() && is_ascii_digit(text[index])) {
        const uint64_t digit = static_cast<uint64_t>(text[index] - '0');
        if (value > (maximum - digit) / 10) {
            error = ParseError{code, error_offset + start, "numeric field exceeds supported range"};
            return false;
        }
        value = value * 10 + digit;
        ++index;
    }
    return true;
}

bool parse_bracket_atom(std::string_view content, uint64_t base_offset,
                        AtomRecord& atom, ParseError& error) {
    std::size_t i = 0;

    if (i < content.size() && is_ascii_digit(content[i])) {
        uint64_t isotope = 0;
        if (!parse_decimal_prefix(content, i, isotope, 100000,
                                  ErrorCode::InvalidIsotope, base_offset, error)) {
            return false;
        }
        atom.isotope = static_cast<int>(isotope);
    }

    if (i < content.size() && content[i] == '*') {
        copy_symbol(atom, "*");
        atom.atomic_number = 0;
        ++i;
    } else if (i >= content.size() || !(is_ascii_upper(content[i]) || is_ascii_lower(content[i]))) {
        error = ParseError{ErrorCode::InvalidBracketAtom, base_offset + i,
                           "bracket atom requires an element symbol"};
        return false;
    } else if (is_ascii_lower(content[i])) {
        const char first = content[i++];
        switch (first) {
            case 'b': copy_symbol(atom, "B"); atom.atomic_number = 5; atom.aromatic = true; break;
            case 'c': copy_symbol(atom, "C"); atom.atomic_number = 6; atom.aromatic = true; break;
            case 'n': copy_symbol(atom, "N"); atom.atomic_number = 7; atom.aromatic = true; break;
            case 'o': copy_symbol(atom, "O"); atom.atomic_number = 8; atom.aromatic = true; break;
            case 'p': copy_symbol(atom, "P"); atom.atomic_number = 15; atom.aromatic = true; break;
            case 's': copy_symbol(atom, "S"); atom.atomic_number = 16; atom.aromatic = true; break;
            default:
                error = ParseError{ErrorCode::UnknownElement, base_offset + i - 1,
                                   "unknown aromatic element symbol"};
                return false;
        }
    } else {
        std::size_t symbol_start = i;
        std::string symbol(1, content[i++]);
        if (i < content.size() && is_ascii_lower(content[i])) {
            symbol.push_back(content[i++]);
        }
        const int atomic_number = element_atomic_number(symbol);
        if (atomic_number == 0) {
            error = ParseError{ErrorCode::UnknownElement, base_offset + symbol_start,
                               "unknown element symbol in bracket atom"};
            return false;
        }
        copy_symbol(atom, symbol);
        atom.atomic_number = atomic_number;
    }

    if (i < content.size() && content[i] == '@') {
        atom.chirality = Chirality::At;
        ++i;
        if (i < content.size() && content[i] == '@') {
            atom.chirality = Chirality::AtAt;
            ++i;
        }
    }

    if (i < content.size() && content[i] == 'H') {
        ++i;
        atom.hydrogen_count = 1;
        if (i < content.size() && is_ascii_digit(content[i])) {
            uint64_t hydrogen_count = 0;
            if (!parse_decimal_prefix(content, i, hydrogen_count, 1000,
                                      ErrorCode::InvalidBracketAtom, base_offset, error)) {
                return false;
            }
            atom.hydrogen_count = static_cast<int>(hydrogen_count);
        }
    }

    if (i < content.size() && (content[i] == '+' || content[i] == '-')) {
        const char sign = content[i++];
        int magnitude = 1;
        if (i < content.size() && is_ascii_digit(content[i])) {
            uint64_t charge_value = 0;
            if (!parse_decimal_prefix(content, i, charge_value, 1000,
                                      ErrorCode::InvalidCharge, base_offset, error)) {
                return false;
            }
            magnitude = static_cast<int>(charge_value);
        } else {
            while (i < content.size() && content[i] == sign) {
                ++magnitude;
                ++i;
                if (magnitude > 1000) {
                    error = ParseError{ErrorCode::InvalidCharge, base_offset + i,
                                       "charge magnitude exceeds supported range"};
                    return false;
                }
            }
        }
        atom.charge = (sign == '-') ? -magnitude : magnitude;
    }

    if (i < content.size() && content[i] == ':') {
        const std::size_t class_offset = i;
        ++i;
        uint64_t atom_class = 0;
        if (!parse_decimal_prefix(content, i, atom_class,
                                  static_cast<uint64_t>(std::numeric_limits<int>::max()),
                                  ErrorCode::InvalidAtomClass, base_offset, error)) {
            if (error.code == ErrorCode::InvalidAtomClass) {
                error.offset = base_offset + class_offset + 1;
                error.message = "atom class requires decimal digits";
            }
            return false;
        }
        atom.atom_class = static_cast<int>(atom_class);
    }

    if (i != content.size()) {
        error = ParseError{ErrorCode::InvalidBracketAtom, base_offset + i,
                           "unexpected character in bracket atom"};
        return false;
    }
    return true;
}

enum class LexStatus { Token, NeedMore, End, Error };

struct LexToken {
    enum class Kind { Atom, Bond, Ring, LeftParen, RightParen, Dot };
    Kind kind = Kind::Atom;
    AtomRecord atom;
    BondType bond_type = BondType::Single;
    BondDirection bond_direction = BondDirection::None;
    int ring_label = 0;
    SourceRange range;
};

LexStatus lex_next_token(std::string_view buffer, std::size_t& pos, uint64_t base_offset,
                         bool eof, uint32_t max_bracket_bytes, LexToken& token,
                         ParseError& error) {
    while (pos < buffer.size() && std::isspace(static_cast<unsigned char>(buffer[pos]))) {
        ++pos;
    }
    if (pos >= buffer.size()) return LexStatus::End;

    const std::size_t start_pos = pos;
    const uint64_t start_offset = base_offset + start_pos;
    const char c = buffer[pos];

    auto set_error = [&](ErrorCode code, uint64_t offset, std::string message) {
        error = ParseError{code, offset, std::move(message)};
    };

    if (c == '[') {
        std::size_t close_pos = std::string_view::npos;
        for (std::size_t j = start_pos + 1; j < buffer.size(); ++j) {
            if (buffer[j] == ']') {
                close_pos = j;
                break;
            }
        }
        if (close_pos == std::string_view::npos) {
            if (buffer.size() - start_pos > max_bracket_bytes) {
                set_error(ErrorCode::TokenTooLong, start_offset,
                          "unclosed bracket atom exceeds state limit");
                return LexStatus::Error;
            }
            if (eof) {
                set_error(ErrorCode::UnclosedBracket, start_offset, "missing closing bracket");
                return LexStatus::Error;
            }
            return LexStatus::NeedMore;
        }
        if (close_pos - start_pos + 1 > max_bracket_bytes) {
            set_error(ErrorCode::TokenTooLong, start_offset, "bracket atom exceeds state limit");
            return LexStatus::Error;
        }

        const std::string_view content(buffer.data() + start_pos + 1,
                                      close_pos - start_pos - 1);
        AtomRecord atom;
        atom.range = SourceRange{start_offset, static_cast<uint32_t>(close_pos - start_pos + 1)};
        if (!parse_bracket_atom(content, start_offset + 1, atom, error)) {
            return LexStatus::Error;
        }
        token = LexToken{};
        token.kind = LexToken::Kind::Atom;
        token.atom = atom;
        token.range = atom.range;
        pos = close_pos + 1;
        return LexStatus::Token;
    }

    if (c == '(') {
        token = LexToken{};
        token.kind = LexToken::Kind::LeftParen;
        token.range = {start_offset, 1};
        ++pos;
        return LexStatus::Token;
    }
    if (c == ')') {
        token = LexToken{};
        token.kind = LexToken::Kind::RightParen;
        token.range = {start_offset, 1};
        ++pos;
        return LexStatus::Token;
    }
    if (c == '.') {
        token = LexToken{};
        token.kind = LexToken::Kind::Dot;
        token.range = {start_offset, 1};
        ++pos;
        return LexStatus::Token;
    }

    if (c == '-' || c == '=' || c == '#' || c == ':' || c == '/' || c == '\\' || c == '~') {
        token = LexToken{};
        token.kind = LexToken::Kind::Bond;
        token.range = {start_offset, 1};
        switch (c) {
            case '-': token.bond_type = BondType::Single; break;
            case '=': token.bond_type = BondType::Double; break;
            case '#': token.bond_type = BondType::Triple; break;
            case ':': token.bond_type = BondType::Aromatic; break;
            case '/':
                token.bond_type = BondType::Single;
                token.bond_direction = BondDirection::Up;
                break;
            case '\\':
                token.bond_type = BondType::Single;
                token.bond_direction = BondDirection::Down;
                break;
            case '~': token.bond_type = BondType::Unspecified; break;
        }
        ++pos;
        return LexStatus::Token;
    }

    if (is_ascii_digit(c) || c == '%') {
        int label = -1;
        std::uint32_t length = 1;
        if (c != '%') {
            label = c - '0';
        } else {
            if (start_pos + 1 >= buffer.size() ||
                !is_ascii_digit(buffer[start_pos + 1])) {
                if (!eof && start_pos + 1 >= buffer.size()) return LexStatus::NeedMore;
                set_error(ErrorCode::InvalidRingNumber, start_offset,
                          "percent ring closure requires two digits");
                return LexStatus::Error;
            }
            const int first = buffer[start_pos + 1] - '0';
            if (start_pos + 2 >= buffer.size() ||
                !is_ascii_digit(buffer[start_pos + 2])) {
                if (!eof && start_pos + 2 >= buffer.size()) return LexStatus::NeedMore;
                set_error(ErrorCode::InvalidRingNumber, start_offset,
                          "percent ring closure requires two digits");
                return LexStatus::Error;
            }
            const int second = buffer[start_pos + 2] - '0';
            label = first * 10 + second;
            length = 3;
        }
        token = LexToken{};
        token.kind = LexToken::Kind::Ring;
        token.ring_label = label;
        token.range = {start_offset, length};
        pos += length;
        return LexStatus::Token;
    }

    if (c == '*') {
        AtomRecord atom;
        atom.atomic_number = 0;
        copy_symbol(atom, "*");
        atom.range = {start_offset, 1};
        token = LexToken{};
        token.kind = LexToken::Kind::Atom;
        token.atom = atom;
        token.range = atom.range;
        ++pos;
        return LexStatus::Token;
    }

    if (is_ascii_upper(c)) {
        std::string symbol(1, c);
        bool aromatic = false;
        if ((c == 'C' || c == 'B') && pos + 1 < buffer.size() &&
            is_ascii_lower(buffer[pos + 1])) {
            if ((c == 'C' && buffer[pos + 1] == 'l') ||
                (c == 'B' && buffer[pos + 1] == 'r')) {
                symbol.push_back(buffer[pos + 1]);
            }
        } else if ((c == 'C' || c == 'B') && pos + 1 >= buffer.size() && !eof) {
            return LexStatus::NeedMore;
        }

        int atomic_number = 0;
        if (symbol == "B") atomic_number = 5;
        else if (symbol == "C") atomic_number = 6;
        else if (symbol == "N") atomic_number = 7;
        else if (symbol == "O") atomic_number = 8;
        else if (symbol == "P") atomic_number = 15;
        else if (symbol == "S") atomic_number = 16;
        else if (symbol == "F") atomic_number = 9;
        else if (symbol == "Cl") atomic_number = 17;
        else if (symbol == "Br") atomic_number = 35;
        else if (symbol == "I") atomic_number = 53;

        if (atomic_number == 0) {
            set_error(ErrorCode::UnknownElement, start_offset,
                      "unbracketed atom must be in the SMILES organic subset");
            return LexStatus::Error;
        }

        AtomRecord atom;
        atom.atomic_number = atomic_number;
        atom.aromatic = aromatic;
        copy_symbol(atom, symbol);
        atom.range = {start_offset, static_cast<uint32_t>(symbol.size())};
        token = LexToken{};
        token.kind = LexToken::Kind::Atom;
        token.atom = atom;
        token.range = atom.range;
        pos += symbol.size();
        return LexStatus::Token;
    }

    if (is_ascii_lower(c)) {
        int atomic_number = 0;
        switch (c) {
            case 'b': atomic_number = 5; break;
            case 'c': atomic_number = 6; break;
            case 'n': atomic_number = 7; break;
            case 'o': atomic_number = 8; break;
            case 'p': atomic_number = 15; break;
            case 's': atomic_number = 16; break;
            default: break;
        }
        if (atomic_number == 0) {
            set_error(ErrorCode::InvalidCharacter, start_offset, "invalid aromatic atom symbol");
            return LexStatus::Error;
        }
        AtomRecord atom;
        atom.atomic_number = atomic_number;
        atom.aromatic = true;
        copy_symbol(atom, std::string_view(&c, 1));
        atom.range = {start_offset, 1};
        token = LexToken{};
        token.kind = LexToken::Kind::Atom;
        token.atom = atom;
        token.range = atom.range;
        ++pos;
        return LexStatus::Token;
    }

    set_error(ErrorCode::InvalidCharacter, start_offset, "unexpected SMILES character");
    return LexStatus::Error;
}

std::string json_escape(std::string_view value) {
    std::string result;
    result.reserve(value.size() + 2);
    result.push_back('"');
    for (unsigned char c : value) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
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
                break;
        }
    }
    result.push_back('"');
    return result;
}

std::string pretty_json(std::string_view compact) {
    std::string result;
    result.reserve(compact.size() + compact.size() / 4 + 16);
    bool in_string = false;
    bool escaped = false;
    int depth = 0;
    for (char raw : compact) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if (in_string) {
            result.push_back(raw);
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') {
            in_string = true;
            result.push_back(raw);
        } else if (c == '{' || c == '[') {
            ++depth;
            result.push_back(raw);
            result.push_back('\n');
            result.append(static_cast<std::size_t>(depth) * 2, ' ');
        } else if (c == '}' || c == ']') {
            --depth;
            result.push_back('\n');
            result.append(static_cast<std::size_t>(std::max(depth, 0)) * 2, ' ');
            result.push_back(raw);
        } else if (c == ',') {
            result.push_back(raw);
            result.push_back('\n');
            result.append(static_cast<std::size_t>(depth) * 2, ' ');
        } else if (c == ':') {
            result.push_back(raw);
            result.push_back(' ');
        } else {
            result.push_back(raw);
        }
    }
    result.push_back('\n');
    return result;
}

}  // namespace

std::string error_code_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::Ok: return "ok";
        case ErrorCode::InvalidCharacter: return "invalid_character";
        case ErrorCode::UnknownElement: return "unknown_element";
        case ErrorCode::InvalidBracketAtom: return "invalid_bracket_atom";
        case ErrorCode::InvalidIsotope: return "invalid_isotope";
        case ErrorCode::InvalidCharge: return "invalid_charge";
        case ErrorCode::InvalidAtomClass: return "invalid_atom_class";
        case ErrorCode::UnclosedBracket: return "unclosed_bracket";
        case ErrorCode::InvalidRingNumber: return "invalid_ring_number";
        case ErrorCode::UnmatchedRingClosure: return "unmatched_ring_closure";
        case ErrorCode::DuplicateOpenRing: return "duplicate_open_ring";
        case ErrorCode::UnclosedRing: return "unclosed_ring";
        case ErrorCode::ConflictingRingBond: return "conflicting_ring_bond";
        case ErrorCode::EmptyBranch: return "empty_branch";
        case ErrorCode::UnclosedBranch: return "unclosed_branch";
        case ErrorCode::UnexpectedCloseParen: return "unexpected_close_paren";
        case ErrorCode::EmptyComponent: return "empty_component";
        case ErrorCode::TrailingSeparator: return "trailing_separator";
        case ErrorCode::OpenRingAcrossComponent: return "open_ring_across_component";
        case ErrorCode::MultipleBondSpecifiers: return "multiple_bond_specifiers";
        case ErrorCode::BondWithoutAtom: return "bond_without_atom";
        case ErrorCode::RingWithoutAtom: return "ring_without_atom";
        case ErrorCode::UnexpectedEof: return "unexpected_eof";
        case ErrorCode::InvalidValence: return "invalid_valence";
        case ErrorCode::TokenTooLong: return "token_too_long";
        case ErrorCode::InternalError: return "internal_error";
    }
    return "internal_error";
}

const char* bond_type_name(BondType type) {
    switch (type) {
        case BondType::Single: return "single";
        case BondType::Double: return "double";
        case BondType::Triple: return "triple";
        case BondType::Aromatic: return "aromatic";
        case BondType::Unspecified: return "unspecified";
    }
    return "unknown";
}

const char* bond_direction_name(BondDirection direction) {
    switch (direction) {
        case BondDirection::None: return "none";
        case BondDirection::Up: return "up";
        case BondDirection::Down: return "down";
    }
    return "none";
}

std::string ParseError::code_name() const { return smiles::error_code_name(code); }

std::string ParseError::to_json(bool pretty) const {
    std::string compact = "{\"code\":" + json_escape(code_name()) +
                          ",\"offset\":" + std::to_string(offset) +
                          ",\"message\":" + json_escape(message) + "}";
    return pretty ? pretty_json(compact) : compact;
}

StreamParser::StreamParser(EventSink& sink, Options options)
    : sink_(sink), options_(options) {}

bool StreamParser::feed(std::string_view chunk) {
    if (failed_ || finished_) return false;
    bytes_fed_ += chunk.size();

    if (carry_.empty()) {
        process_buffer(chunk, bytes_fed_ - chunk.size(), false);
    } else {
        std::string combined;
        combined.reserve(carry_.size() + chunk.size());
        combined.append(carry_);
        combined.append(chunk);
        const uint64_t base = carry_base_;
        carry_.clear();
        process_buffer(combined, base, false);
    }
    return !failed_;
}

bool StreamParser::finish() {
    if (failed_) return false;
    finished_ = true;

    if (!carry_.empty()) {
        process_buffer(carry_, carry_base_, true);
        if (failed_) return false;
    }

    if (has_pending_bond_) {
        fail(ErrorCode::BondWithoutAtom, pending_bond_.range.offset,
             "bond specifier is not followed by an atom or ring closure");
        return false;
    }
    if (!branches_.empty()) {
        const BranchFrame& frame = branches_.back();
        fail(ErrorCode::UnclosedBranch, frame.open_offset, "missing closing parenthesis");
        return false;
    }

    if (open_ring_count_ > 0) {
        uint64_t earliest_open_ring = std::numeric_limits<uint64_t>::max();
        int open_label = -1;
        for (const RingSlot& slot : rings_) {
            if (slot.open && slot.opening_range.offset < earliest_open_ring) {
                earliest_open_ring = slot.opening_range.offset;
                open_label = slot.label;
            }
        }
        fail(ErrorCode::UnclosedRing, earliest_open_ring,
             "ring closure number " + std::to_string(open_label) + " was never closed");
        return false;
    }
    if (expect_component_after_separator_) {
        fail(ErrorCode::TrailingSeparator, last_separator_offset_,
             "SMILES component separator is not followed by a molecule");
        return false;
    }

    if (current_atom_ >= 0) finalize_molecule(current_end_offset_);
    return true;
}

void StreamParser::process_buffer(std::string_view buffer, uint64_t base_offset, bool eof) {
    std::size_t pos = 0;
    while (true) {
        LexToken token;
        LexStatus status = lex_next_token(buffer, pos, base_offset, eof,
                                          options_.max_bracket_bytes, token, error_);
        if (status == LexStatus::End) return;
        if (status == LexStatus::NeedMore) {
            carry_.assign(buffer.data() + pos, buffer.size() - pos);
            carry_base_ = base_offset + pos;
            return;
        }
        if (status == LexStatus::Error) {
            failed_ = true;
            return;
        }

        switch (token.kind) {
            case LexToken::Kind::Atom:
                handle_atom(token.atom);
                break;
            case LexToken::Kind::Bond: {
                PendingBond pending;
                pending.type = token.bond_type;
                pending.direction = token.bond_direction;
                pending.range = token.range;
                pending.explicit_specified = true;
                handle_bond_token(pending);
                break;
            }
            case LexToken::Kind::Ring:
                handle_ring_token(token.ring_label, token.range);
                break;
            case LexToken::Kind::LeftParen:
                handle_open_paren(token.range.offset);
                break;
            case LexToken::Kind::RightParen:
                handle_close_paren(token.range.offset);
                break;
            case LexToken::Kind::Dot:
                handle_dot(token.range.offset);
                break;
        }
        if (failed_) return;
    }
}

void StreamParser::fail(ErrorCode code, uint64_t offset, std::string message) {
    if (failed_) return;
    failed_ = true;
    error_ = ParseError{code, offset, std::move(message)};
}

BondType StreamParser::infer_default_bond(uint32_t left_atom, uint32_t right_atom) const {
    (void)left_atom;
    (void)right_atom;
    return BondType::Single;
}

void StreamParser::handle_atom(const AtomRecord& incoming) {
    if (has_pending_bond_ && current_atom_ < 0) {
        fail(ErrorCode::BondWithoutAtom, pending_bond_.range.offset,
             "bond specifier has no preceding atom in this component");
        return;
    }

    AtomRecord atom = incoming;
    atom.id = next_atom_id_++;
    current_end_offset_ = atom.range.offset + atom.range.length;
    const bool previous_aromatic = current_aromatic_;
    current_aromatic_ = atom.aromatic;
    expect_component_after_separator_ = false;

    if (molecule_atom_count_ == 0) molecule_start_offset_ = atom.range.offset;
    ++molecule_atom_count_;
    sink_.on_atom(atom);

    if (current_atom_ >= 0) {
        BondRecord bond;
        bond.id = next_bond_id_++;
        bond.begin = static_cast<uint32_t>(current_atom_);
        bond.end = atom.id;
        if (has_pending_bond_) {
            bond.type = pending_bond_.type;
            bond.direction = pending_bond_.direction;
            bond.range = pending_bond_.range;
        } else {
            bond.type = (previous_aromatic && atom.aromatic) ? BondType::Aromatic
                                                             : BondType::Single;
            bond.range = SourceRange{atom.range.offset, 0};
        }
        sink_.on_bond(bond);
        ++molecule_bond_count_;
    }

    current_atom_ = static_cast<int>(atom.id);
    has_pending_bond_ = false;
    if (!branches_.empty()) branches_.back().has_atom = true;
}

void StreamParser::handle_bond_token(const PendingBond& bond) {
    if (has_pending_bond_) {
        fail(ErrorCode::MultipleBondSpecifiers, bond.range.offset,
             "two bond specifiers occur before one atom or ring closure");
        return;
    }
    pending_bond_ = bond;
    has_pending_bond_ = true;
}

void StreamParser::handle_ring_token(int label, SourceRange range) {
    if (current_atom_ < 0) {
        fail(ErrorCode::RingWithoutAtom, range.offset,
             "ring closure number must follow an atom");
        return;
    }

    PendingBond closing_bond;
    if (has_pending_bond_) {
        closing_bond = pending_bond_;
        has_pending_bond_ = false;
    }

    RingSlot& slot = rings_[static_cast<std::size_t>(label)];
    if (!slot.open) {
        slot.open = true;
        slot.label = label;
        slot.first_atom = static_cast<uint32_t>(current_atom_);
        slot.opening_aromatic = current_aromatic_;
        slot.opening_range = range;
        if (closing_bond.explicit_specified) {
            slot.opening_bond = closing_bond.type;
            slot.opening_direction = closing_bond.direction;
            slot.opening_explicit = true;
        } else {
            slot.opening_bond = BondType::Single;
            slot.opening_direction = BondDirection::None;
            slot.opening_explicit = false;
        }
        ++open_ring_count_;
        return;
    }

    BondType bond_type;
    BondDirection direction = BondDirection::None;
    const bool closing_explicit = closing_bond.explicit_specified;

    if (closing_explicit && slot.opening_explicit &&
        closing_bond.type != slot.opening_bond &&
        closing_bond.type != BondType::Unspecified &&
        slot.opening_bond != BondType::Unspecified) {
        fail(ErrorCode::ConflictingRingBond, range.offset,
             "ring closure bond types disagree at its two endpoints");
        return;
    }

    if (closing_explicit) {
        bond_type = closing_bond.type;
        direction = closing_bond.direction;
    } else if (slot.opening_explicit) {
        bond_type = slot.opening_bond;
        direction = slot.opening_direction;
    } else {
        bond_type = (slot.opening_aromatic && current_aromatic_)
                        ? BondType::Aromatic
                        : BondType::Single;
    }
    if (direction == BondDirection::None) direction = slot.opening_direction;

    BondRecord bond;
    bond.id = next_bond_id_++;
    bond.begin = static_cast<uint32_t>(current_atom_);
    bond.end = slot.first_atom;
    bond.type = bond_type;
    bond.direction = direction;
    bond.range = range;
    sink_.on_bond(bond);
    ++molecule_bond_count_;

    RingRecord ring;
    ring.label = label;
    ring.opening_atom = slot.first_atom;
    ring.closing_atom = static_cast<uint32_t>(current_atom_);
    ring.bond_type = bond_type;
    ring.opening_range = slot.opening_range;
    ring.closing_range = range;
    sink_.on_ring(ring);

    slot = RingSlot{};
    --open_ring_count_;
}

void StreamParser::handle_open_paren(uint64_t offset) {
    branches_.push_back(BranchFrame{static_cast<uint32_t>(current_atom_ < 0 ? 0 : current_atom_),
                                     offset, false, current_aromatic_});
}

void StreamParser::handle_close_paren(uint64_t offset) {
    if (branches_.empty()) {
        fail(ErrorCode::UnexpectedCloseParen, offset, "unexpected closing parenthesis");
        return;
    }
    BranchFrame frame = branches_.back();
    branches_.pop_back();
    if (!frame.has_atom) {
        fail(ErrorCode::EmptyBranch, offset, "SMILES branch must contain at least one atom");
        return;
    }
    current_atom_ = static_cast<int>(frame.return_atom);
    current_aromatic_ = frame.return_aromatic;
}

void StreamParser::handle_dot(uint64_t offset) {
    if (has_pending_bond_) {
        fail(ErrorCode::BondWithoutAtom, pending_bond_.range.offset,
             "bond specifier cannot cross a molecule separator");
        return;
    }
    if (!branches_.empty()) {
        fail(ErrorCode::UnclosedBranch, branches_.back().open_offset,
             "branch is not closed before molecule separator");
        return;
    }
    if (open_ring_count_ > 0) {
        int open_label = -1;
        for (const RingSlot& slot : rings_) {
            if (slot.open) {
                open_label = slot.label;
                break;
            }
        }
        fail(ErrorCode::OpenRingAcrossComponent, offset,
             "ring closure " + std::to_string(open_label) +
                 " remains open across a molecule separator");
        return;
    }
    if (current_atom_ < 0) {
        fail(ErrorCode::EmptyComponent, offset, "molecule separator requires a molecule on both sides");
        return;
    }

    finalize_molecule(current_end_offset_);
    ++molecule_index_;
    molecule_atom_begin_ = next_atom_id_;
    molecule_bond_begin_ = next_bond_id_;
    molecule_atom_count_ = 0;
    molecule_bond_count_ = 0;
    molecule_start_offset_ = 0;
    current_end_offset_ = 0;
    current_atom_ = -1;
    current_aromatic_ = false;
    expect_component_after_separator_ = true;
    last_separator_offset_ = offset;
}

void StreamParser::finalize_molecule(uint64_t end_offset) {
    MoleculeRecord molecule;
    molecule.index = molecule_index_;
    molecule.atom_begin = molecule_atom_begin_;
    molecule.atom_count = molecule_atom_count_;
    molecule.bond_begin = molecule_bond_begin_;
    molecule.bond_count = molecule_bond_count_;
    molecule.start_offset = molecule_start_offset_;
    molecule.end_offset = end_offset;
    sink_.on_molecule(molecule);
}

size_t StreamParser::syntax_state_bytes() const {
    size_t total = sizeof(*this);
    total += carry_.capacity();
    total += branches_.capacity() * sizeof(BranchFrame);
    total += rings_.size() * sizeof(RingSlot);
    return total;
}

ParseError validate_valence(const Graph& graph, const Options& options) {
    (void)options;
    std::vector<int> used_scaled(graph.atoms.size(), 0);

    auto add_weight = [&](uint32_t atom_id, int weight_scaled) {
        if (atom_id < used_scaled.size()) used_scaled[atom_id] += weight_scaled;
    };

    for (const BondRecord& bond : graph.bonds) {
        int weight = 2;
        switch (bond.type) {
            case BondType::Single: weight = 2; break;
            case BondType::Double: weight = 4; break;
            case BondType::Triple: weight = 6; break;
            case BondType::Aromatic: weight = 2; break;
            case BondType::Unspecified: weight = 2; break;
        }
        add_weight(bond.begin, weight);
        add_weight(bond.end, weight);
    }

    for (const AtomRecord& atom : graph.atoms) {
        used_scaled[atom.id] += atom.hydrogen_count * 2;

        int maximum_order = 8;
        switch (atom.atomic_number) {
            case 1: maximum_order = 1; break;
            case 5: maximum_order = (atom.charge < 0) ? 4 : 3; break;
            case 6: maximum_order = 4; break;
            case 7: maximum_order = (atom.charge >= 1) ? 4 : 3; break;
            case 8: maximum_order = (atom.charge > 0) ? 3 : 2; break;
            case 9: maximum_order = 1; break;
            case 15: maximum_order = 5; break;
            case 16: maximum_order = 6; break;
            case 17:
            case 35:
            case 53: maximum_order = 7; break;
            default: maximum_order = 8; break;
        }

        const int maximum_scaled = maximum_order * 2;
        if (used_scaled[atom.id] > maximum_scaled) {
            return ParseError{ErrorCode::InvalidValence, atom.range.offset,
                              "atom " + std::to_string(atom.id) + " (" +
                                  std::string(atom.symbol) + ") has bond valence " +
                                  std::to_string(used_scaled[atom.id] / 2) +
                                  " greater than permitted maximum " +
                                  std::to_string(maximum_order)};
        }
    }
    return ParseError{ErrorCode::Ok, 0, ""};
}

std::string graph_to_json(const Graph& graph, bool pretty) {
    std::ostringstream out;
    const std::string nl = pretty ? "\n" : "";
    const std::string indent1 = pretty ? "  " : "";
    const std::string indent2 = pretty ? "    " : "";

    out << '{' << nl << indent1 << "\"atoms\":[";
    for (std::size_t i = 0; i < graph.atoms.size(); ++i) {
        const AtomRecord& a = graph.atoms[i];
        if (i) out << ',';
        out << nl << indent2 << '{';
        out << '"' << "id" << "\":" << a.id << ',';
        out << "\"atomic_number\":" << a.atomic_number << ',';
        out << "\"symbol\":" << json_escape(std::string_view(a.symbol)) << ',';
        out << "\"aromatic\":" << (a.aromatic ? "true" : "false") << ',';
        out << "\"isotope\":" << a.isotope << ',';
        out << "\"charge\":" << a.charge << ',';
        out << "\"hydrogen_count\":" << a.hydrogen_count << ',';
        out << "\"atom_class\":" << a.atom_class << ',';
        out << "\"chirality\":\"" << (a.chirality == Chirality::At ? "at"
                                      : a.chirality == Chirality::AtAt ? "atat" : "none")
            << "\",";
        out << "\"range\":{\"offset\":" << a.range.offset
            << ",\"length\":" << a.range.length << '}';
        out << '}';
    }
    if (!graph.atoms.empty()) out << nl << indent1;
    out << ']' << ',' << nl << indent1 << "\"bonds\":[";
    for (std::size_t i = 0; i < graph.bonds.size(); ++i) {
        const BondRecord& b = graph.bonds[i];
        if (i) out << ',';
        out << nl << indent2 << '{';
        out << "\"id\":" << b.id << ',';
        out << "\"begin\":" << b.begin << ',';
        out << "\"end\":" << b.end << ',';
        out << "\"type\":\"" << bond_type_name(b.type) << "\",";
        out << "\"direction\":\"" << bond_direction_name(b.direction) << "\",";
        out << "\"range\":{\"offset\":" << b.range.offset
            << ",\"length\":" << b.range.length << '}';
        out << '}';
    }
    if (!graph.bonds.empty()) out << nl << indent1;
    out << ']' << ',' << nl << indent1 << "\"rings\":[";
    for (std::size_t i = 0; i < graph.rings.size(); ++i) {
        const RingRecord& r = graph.rings[i];
        if (i) out << ',';
        out << nl << indent2 << '{';
        out << "\"label\":" << r.label << ',';
        out << "\"opening_atom\":" << r.opening_atom << ',';
        out << "\"closing_atom\":" << r.closing_atom << ',';
        out << "\"bond_type\":\"" << bond_type_name(r.bond_type) << "\",";
        out << "\"opening_range\":{\"offset\":" << r.opening_range.offset
            << ",\"length\":" << r.opening_range.length << "},";
        out << "\"closing_range\":{\"offset\":" << r.closing_range.offset
            << ",\"length\":" << r.closing_range.length << '}';
        out << '}';
    }
    if (!graph.rings.empty()) out << nl << indent1;
    out << ']' << ',' << nl << indent1 << "\"molecules\":[";
    for (std::size_t i = 0; i < graph.molecules.size(); ++i) {
        const MoleculeRecord& m = graph.molecules[i];
        if (i) out << ',';
        out << nl << indent2 << '{';
        out << "\"index\":" << m.index << ',';
        out << "\"atom_begin\":" << m.atom_begin << ',';
        out << "\"atom_count\":" << m.atom_count << ',';
        out << "\"bond_begin\":" << m.bond_begin << ',';
        out << "\"bond_count\":" << m.bond_count << ',';
        out << "\"start_offset\":" << m.start_offset << ',';
        out << "\"end_offset\":" << m.end_offset;
        out << '}';
    }
    if (!graph.molecules.empty()) out << nl << indent1;
    out << ']' << nl << '}';
    const std::string compact = out.str();
    return pretty ? pretty_json(compact) : compact;
}

uint64_t graph_fingerprint(const Graph& graph) {
    uint64_t hash = 1469598103934665603ULL;
    const uint64_t prime = 1099511628211ULL;
    auto mix_byte = [&](uint8_t value) {
        hash ^= static_cast<uint64_t>(value);
        hash *= prime;
    };
    auto mix_u32 = [&](uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8)
            mix_byte(static_cast<uint8_t>((value >> shift) & 0xffu));
    };
    auto mix_i32 = [&](int value) { mix_u32(static_cast<uint32_t>(value)); };

    mix_u32(static_cast<uint32_t>(graph.atoms.size()));
    for (const AtomRecord& a : graph.atoms) {
        mix_u32(a.id);
        mix_u32(static_cast<uint32_t>(a.atomic_number));
        for (char symbol_char : a.symbol) mix_byte(static_cast<uint8_t>(symbol_char));
        mix_byte(a.aromatic ? 1 : 0);
        mix_i32(a.isotope);
        mix_i32(a.charge);
        mix_i32(a.hydrogen_count);
        mix_i32(a.atom_class);
        mix_byte(static_cast<uint8_t>(a.chirality));
        mix_u32(static_cast<uint32_t>(a.range.offset));
        mix_u32(a.range.length);
    }
    mix_u32(static_cast<uint32_t>(graph.bonds.size()));
    for (const BondRecord& b : graph.bonds) {
        mix_u32(b.id);
        mix_u32(b.begin);
        mix_u32(b.end);
        mix_byte(static_cast<uint8_t>(b.type));
        mix_byte(static_cast<uint8_t>(b.direction));
        mix_u32(static_cast<uint32_t>(b.range.offset));
        mix_u32(b.range.length);
    }
    mix_u32(static_cast<uint32_t>(graph.rings.size()));
    for (const RingRecord& r : graph.rings) {
        mix_i32(r.label);
        mix_u32(r.opening_atom);
        mix_u32(r.closing_atom);
        mix_byte(static_cast<uint8_t>(r.bond_type));
        mix_u32(static_cast<uint32_t>(r.opening_range.offset));
        mix_u32(static_cast<uint32_t>(r.closing_range.offset));
    }
    mix_u32(static_cast<uint32_t>(graph.molecules.size()));
    for (const MoleculeRecord& m : graph.molecules) {
        mix_u32(m.index);
        mix_u32(m.atom_begin);
        mix_u32(m.atom_count);
        mix_u32(m.bond_begin);
        mix_u32(m.bond_count);
        mix_u32(static_cast<uint32_t>(m.start_offset));
        mix_u32(static_cast<uint32_t>(m.end_offset));
    }
    return hash;
}

std::string parse_result_to_json(const ParseResult& result, bool pretty) {
    std::string compact = "{\"ok\":";
    compact += result.ok ? "true" : "false";
    if (!result.ok) {
        compact += ",\"error\":" + result.error.to_json(false);
    } else {
        const uint64_t fingerprint = graph_fingerprint(result.graph);
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fingerprint));
        compact += ",\"counts\":{\"atoms\":" + std::to_string(result.graph.atoms.size());
        compact += ",\"bonds\":" + std::to_string(result.graph.bonds.size());
        compact += ",\"rings\":" + std::to_string(result.graph.rings.size());
        compact += ",\"molecules\":" + std::to_string(result.graph.molecules.size()) + "}";
        compact += ",\"fingerprint\":\"";
        compact += hex;
        compact += "\",\"graph\":" + graph_to_json(result.graph, false);
    }
    compact += '}';
    return pretty ? pretty_json(compact) : compact;
}

ParseResult parse_smiles(std::string_view input, Options options) {
    GraphCollector collector;
    StreamParser parser(collector, options);
    parser.feed(input);
    const bool finished = parser.finish();

    ParseResult result;
    result.graph = std::move(collector.graph);
    if (!finished) {
        result.ok = false;
        result.error = parser.error();
        return result;
    }

    result.error = validate_valence(result.graph, options);
    if (result.error.code != ErrorCode::Ok) {
        result.ok = false;
        return result;
    }
    result.ok = true;
    return result;
}

ParseResult parse_smiles_chunks(std::string_view input, std::size_t chunk_size,
                                Options options) {
    if (chunk_size == 0) chunk_size = 1;
    GraphCollector collector;
    StreamParser parser(collector, options);
    for (std::size_t offset = 0; offset < input.size(); offset += chunk_size) {
        parser.feed(input.substr(offset, std::min(chunk_size, input.size() - offset)));
        if (parser.error().code != ErrorCode::Ok) break;
    }
    const bool finished = parser.finish();

    ParseResult result;
    result.graph = std::move(collector.graph);
    if (!finished) {
        result.ok = false;
        result.error = parser.error();
        return result;
    }
    result.error = validate_valence(result.graph, options);
    result.ok = result.error.code == ErrorCode::Ok;
    return result;
}

ParseResult parse_smiles_cuts(std::string_view input,
                              const std::vector<std::size_t>& cuts, Options options) {
    std::vector<std::size_t> points;
    points.reserve(cuts.size() + 1);
    for (std::size_t cut : cuts) {
        if (cut > 0 && cut < input.size()) points.push_back(cut);
    }
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    points.push_back(input.size());

    GraphCollector collector;
    StreamParser parser(collector, options);
    std::size_t previous = 0;
    for (std::size_t cut : points) {
        parser.feed(input.substr(previous, cut - previous));
        if (parser.error().code != ErrorCode::Ok) break;
        previous = cut;
    }
    if (previous < input.size() && parser.error().code == ErrorCode::Ok) {
        parser.feed(input.substr(previous));
    }
    const bool finished = parser.finish();

    ParseResult result;
    result.graph = std::move(collector.graph);
    if (!finished) {
        result.ok = false;
        result.error = parser.error();
        return result;
    }
    result.error = validate_valence(result.graph, options);
    result.ok = result.error.code == ErrorCode::Ok;
    return result;
}

}  // namespace smiles
