#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace smiles {

enum class BondType : uint8_t {
    Single = 0,
    Double = 1,
    Triple = 2,
    Aromatic = 3,
    Unspecified = 4,
};

enum class BondDirection : uint8_t {
    None = 0,
    Up = 1,
    Down = 2,
};

enum class Chirality : uint8_t {
    Unspecified = 0,
    At = 1,
    AtAt = 2,
};

enum class ErrorCode : uint16_t {
    Ok = 0,
    InvalidCharacter,
    UnknownElement,
    InvalidBracketAtom,
    InvalidIsotope,
    InvalidCharge,
    InvalidAtomClass,
    UnclosedBracket,
    InvalidRingNumber,
    UnmatchedRingClosure,
    DuplicateOpenRing,
    UnclosedRing,
    ConflictingRingBond,
    EmptyBranch,
    UnclosedBranch,
    UnexpectedCloseParen,
    EmptyComponent,
    TrailingSeparator,
    OpenRingAcrossComponent,
    MultipleBondSpecifiers,
    BondWithoutAtom,
    RingWithoutAtom,
    UnexpectedEof,
    InvalidValence,
    TokenTooLong,
    InternalError,
};

struct SourceRange {
    uint64_t offset = 0;
    uint32_t length = 0;
};

struct AtomRecord {
    uint32_t id = 0;
    int atomic_number = 0;
    char symbol[4] = {'\0', '\0', '\0', '\0'};
    bool aromatic = false;
    int isotope = 0;
    int charge = 0;
    int hydrogen_count = 0;
    int atom_class = 0;
    Chirality chirality = Chirality::Unspecified;
    SourceRange range;
};

struct BondRecord {
    uint32_t id = 0;
    uint32_t begin = 0;
    uint32_t end = 0;
    BondType type = BondType::Single;
    BondDirection direction = BondDirection::None;
    SourceRange range;
};

struct RingRecord {
    int label = 0;
    uint32_t opening_atom = 0;
    uint32_t closing_atom = 0;
    BondType bond_type = BondType::Single;
    SourceRange opening_range;
    SourceRange closing_range;
};

struct MoleculeRecord {
    uint32_t index = 0;
    uint32_t atom_begin = 0;
    uint32_t atom_count = 0;
    uint32_t bond_begin = 0;
    uint32_t bond_count = 0;
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
};

struct Graph {
    std::vector<AtomRecord> atoms;
    std::vector<BondRecord> bonds;
    std::vector<RingRecord> rings;
    std::vector<MoleculeRecord> molecules;
};

struct ParseError {
    ErrorCode code = ErrorCode::Ok;
    uint64_t offset = 0;
    std::string message;

    std::string code_name() const;
    std::string to_json(bool pretty = false) const;
};

struct Options {
    bool validate_valence = true;
    uint32_t max_bracket_bytes = 4096;
};

class EventSink {
public:
    virtual ~EventSink() = default;
    virtual void on_atom(const AtomRecord&) {}
    virtual void on_bond(const BondRecord&) {}
    virtual void on_ring(const RingRecord&) {}
    virtual void on_molecule(const MoleculeRecord&) {}
};

class GraphCollector final : public EventSink {
public:
    Graph graph;

    void on_atom(const AtomRecord& atom) override { graph.atoms.push_back(atom); }
    void on_bond(const BondRecord& bond) override { graph.bonds.push_back(bond); }
    void on_ring(const RingRecord& ring) override { graph.rings.push_back(ring); }
    void on_molecule(const MoleculeRecord& molecule) override {
        graph.molecules.push_back(molecule);
    }
};

class StreamParser {
public:
    StreamParser(EventSink& sink, Options options = {});

    bool feed(std::string_view chunk);
    bool finish();

    const ParseError& error() const { return error_; }
    uint64_t bytes_fed() const { return bytes_fed_; }
    size_t syntax_state_bytes() const;

private:
    struct PendingBond {
        BondType type = BondType::Single;
        BondDirection direction = BondDirection::None;
        SourceRange range;
        bool explicit_specified = false;
    };

    struct RingSlot {
        bool open = false;
        int label = -1;
        uint32_t first_atom = 0;
        bool opening_aromatic = false;
        BondType opening_bond = BondType::Single;
        BondDirection opening_direction = BondDirection::None;
        bool opening_explicit = false;
        SourceRange opening_range;
    };

    struct BranchFrame {
        uint32_t return_atom = 0;
        uint64_t open_offset = 0;
        bool has_atom = false;
        bool return_aromatic = false;
    };

    void process_buffer(std::string_view buffer, uint64_t base_offset, bool eof);
    void handle_atom(const AtomRecord& atom);
    void handle_bond_token(const PendingBond& bond);
    void handle_ring_token(int label, SourceRange range);
    void handle_open_paren(uint64_t offset);
    void handle_close_paren(uint64_t offset);
    void handle_dot(uint64_t offset);
    void fail(ErrorCode code, uint64_t offset, std::string message);
    void finalize_molecule(uint64_t end_offset);
    BondType infer_default_bond(uint32_t left_atom, uint32_t right_atom) const;

    EventSink& sink_;
    Options options_;
    ParseError error_;
    bool failed_ = false;
    bool finished_ = false;
    uint64_t bytes_fed_ = 0;

    std::string carry_;
    uint64_t carry_base_ = 0;

    int current_atom_ = -1;
    bool has_pending_bond_ = false;
    PendingBond pending_bond_;
    std::vector<BranchFrame> branches_;
    std::array<RingSlot, 100> rings_{};
    int open_ring_count_ = 0;

    uint32_t next_atom_id_ = 0;
    uint32_t next_bond_id_ = 0;
    uint32_t molecule_index_ = 0;
    uint32_t molecule_atom_begin_ = 0;
    uint32_t molecule_bond_begin_ = 0;
    uint32_t molecule_atom_count_ = 0;
    uint32_t molecule_bond_count_ = 0;
    uint64_t molecule_start_offset_ = 0;
    uint64_t current_end_offset_ = 0;
    bool current_aromatic_ = false;
    uint64_t last_separator_offset_ = 0;
    bool expect_component_after_separator_ = false;
};

struct ParseResult {
    bool ok = false;
    Graph graph;
    ParseError error;
};

ParseResult parse_smiles(std::string_view input, Options options = {});
ParseResult parse_smiles_chunks(std::string_view input, std::size_t chunk_size,
                                Options options = {});
ParseResult parse_smiles_cuts(std::string_view input,
                              const std::vector<std::size_t>& cuts,
                              Options options = {});

ParseError validate_valence(const Graph& graph, const Options& options = {});

std::string error_code_name(ErrorCode code);
const char* bond_type_name(BondType type);
const char* bond_direction_name(BondDirection direction);
std::string graph_to_json(const Graph& graph, bool pretty = false);
std::string parse_result_to_json(const ParseResult& result, bool pretty = false);
uint64_t graph_fingerprint(const Graph& graph);

}  // namespace smiles
