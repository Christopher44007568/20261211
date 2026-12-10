#include "smiles/smiles.hpp"

#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace smiles;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(condition)                                                                         \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(condition)) {                                                                    \
            ++g_failures;                                                                      \
            std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ << ": " #condition \
                      << '\n';                                                                 \
        }                                                                                      \
    } while (false)

#define CHECK_EQ(actual, expected)                                                              \
    do {                                                                                       \
        const auto actual_value = (actual);                                                    \
        const auto expected_value = (expected);                                                \
        ++g_checks;                                                                            \
        if (!(actual_value == expected_value)) {                                               \
            ++g_failures;                                                                      \
            std::cerr << "CHECK_EQ failed at " << __FILE__ << ':' << __LINE__                  \
                      << ": " #actual "=" << actual_value << ", " #expected "="                 \
                      << expected_value << '\n';                                                \
        }                                                                                      \
    } while (false)

ParseResult parse_two_chunks(const std::string& input, std::size_t cut) {
    GraphCollector collector;
    StreamParser parser(collector);
    parser.feed(std::string_view(input.data(), cut));
    parser.feed(std::string_view(input.data() + cut, input.size() - cut));
    const bool finished = parser.finish();

    ParseResult result;
    result.graph = std::move(collector.graph);
    if (!finished) {
        result.ok = false;
        result.error = parser.error();
        return result;
    }
    result.error = validate_valence(result.graph);
    result.ok = result.error.code == ErrorCode::Ok;
    return result;
}

bool has_edge(const Graph& graph, uint32_t left, uint32_t right,
              BondType type = BondType::Single) {
    for (const BondRecord& bond : graph.bonds) {
        const bool matches_order = bond.begin == left && bond.end == right;
        const bool matches_reverse = bond.begin == right && bond.end == left;
        if ((matches_order || matches_reverse) && bond.type == type) return true;
    }
    return false;
}

void expect_parse_ok(const std::string& input) {
    ParseResult result = parse_smiles(input);
    CHECK(result.ok);
    if (!result.ok) {
        std::cerr << "expected valid SMILES " << input << " but got "
                  << result.error.to_json(true) << '\n';
    }
}

void expect_error(const std::string& input, ErrorCode code, int offset = -1) {
    ParseResult result = parse_smiles(input);
    CHECK(!result.ok);
    CHECK_EQ(static_cast<int>(result.error.code), static_cast<int>(code));
    if (offset >= 0) CHECK_EQ(static_cast<long long>(result.error.offset),
                              static_cast<long long>(offset));
    if (result.ok || result.error.code != code) {
        std::cerr << "case " << input << " produced "
                  << parse_result_to_json(result) << '\n';
    }
}

void test_empty_and_single_distinct() {
    ParseResult empty = parse_smiles("");
    ParseResult whitespace = parse_smiles(" \t\r\n");
    ParseResult single = parse_smiles("C");

    CHECK(empty.ok);
    CHECK(whitespace.ok);
    CHECK(single.ok);
    CHECK_EQ(empty.graph.atoms.size(), 0U);
    CHECK_EQ(empty.graph.bonds.size(), 0U);
    CHECK_EQ(empty.graph.rings.size(), 0U);
    CHECK_EQ(empty.graph.molecules.size(), 0U);
    CHECK_EQ(whitespace.graph.atoms.size(), 0U);
    CHECK_EQ(single.graph.atoms.size(), 1U);
    CHECK_EQ(single.graph.molecules.size(), 1U);
    CHECK(single.graph.molecules[0].atom_count == 1);
    CHECK(graph_fingerprint(empty.graph) != graph_fingerprint(single.graph));
    CHECK(parse_result_to_json(empty) != parse_result_to_json(single));
}

void test_atom_metadata() {
    ParseResult isotope_charge = parse_smiles("[13C+2]");
    CHECK(isotope_charge.ok);
    CHECK_EQ(isotope_charge.graph.atoms.size(), 1U);
    const AtomRecord& carbon = isotope_charge.graph.atoms[0];
    CHECK_EQ(carbon.atomic_number, 6);
    CHECK(std::string(carbon.symbol) == "C");
    CHECK_EQ(carbon.isotope, 13);
    CHECK_EQ(carbon.charge, 2);
    CHECK_EQ(carbon.range.offset, 0ULL);
    CHECK_EQ(carbon.range.length, 7U);

    ParseResult hydrogen = parse_smiles("[2H]O[2H]");
    CHECK(hydrogen.ok);
    CHECK_EQ(hydrogen.graph.atoms.size(), 3U);
    CHECK_EQ(hydrogen.graph.atoms[0].atomic_number, 1);
    CHECK_EQ(hydrogen.graph.atoms[0].isotope, 2);
    CHECK_EQ(hydrogen.graph.atoms[1].atomic_number, 8);
    CHECK_EQ(hydrogen.graph.atoms[2].isotope, 2);
    CHECK_EQ(hydrogen.graph.bonds.size(), 2U);
    CHECK(has_edge(hydrogen.graph, 0, 1));
    CHECK(has_edge(hydrogen.graph, 1, 2));

    ParseResult chiral = parse_smiles("[C@@H]");
    CHECK(chiral.ok);
    CHECK_EQ(static_cast<int>(chiral.graph.atoms[0].chirality),
             static_cast<int>(Chirality::AtAt));
    CHECK_EQ(chiral.graph.atoms[0].hydrogen_count, 1);

    ParseResult atom_class = parse_smiles("[C:12]");
    CHECK(atom_class.ok);
    CHECK_EQ(atom_class.graph.atoms[0].atom_class, 12);

    ParseResult two_letter = parse_smiles("ClBr");
    CHECK(two_letter.ok);
    CHECK_EQ(two_letter.graph.atoms.size(), 2U);
    CHECK_EQ(two_letter.graph.atoms[0].atomic_number, 17);
    CHECK(std::string(two_letter.graph.atoms[0].symbol) == "Cl");
    CHECK_EQ(two_letter.graph.atoms[0].range.length, 2U);
    CHECK_EQ(two_letter.graph.atoms[1].atomic_number, 35);
    CHECK(std::string(two_letter.graph.atoms[1].symbol) == "Br");
    CHECK(has_edge(two_letter.graph, 0, 1));
}

void test_aromatic_and_branches() {
    ParseResult benzene = parse_smiles("c1ccccc1");
    CHECK(benzene.ok);
    CHECK_EQ(benzene.graph.atoms.size(), 6U);
    CHECK_EQ(benzene.graph.bonds.size(), 6U);
    CHECK_EQ(benzene.graph.rings.size(), 1U);
    for (const AtomRecord& atom : benzene.graph.atoms) CHECK(atom.aromatic);
    for (const BondRecord& bond : benzene.graph.bonds) {
        CHECK(bond.type == BondType::Aromatic);
    }
    const RingRecord& ring = benzene.graph.rings[0];
    CHECK_EQ(ring.label, 1);
    CHECK_EQ(ring.opening_atom, 0U);
    CHECK_EQ(ring.closing_atom, 5U);
    CHECK(ring.bond_type == BondType::Aromatic);
    CHECK_EQ(ring.opening_range.offset, 1ULL);
    CHECK_EQ(ring.closing_range.offset, 7ULL);

    ParseResult fused = parse_smiles("c1ccc2ccccc2c1");
    CHECK(fused.ok);
    CHECK_EQ(fused.graph.atoms.size(), 10U);
    CHECK_EQ(fused.graph.bonds.size(), 11U);
    CHECK_EQ(fused.graph.rings.size(), 2U);

    ParseResult branch = parse_smiles("CC(C)O");
    CHECK(branch.ok);
    CHECK_EQ(branch.graph.atoms.size(), 4U);
    CHECK_EQ(branch.graph.bonds.size(), 3U);
    CHECK(has_edge(branch.graph, 0, 1));
    CHECK(has_edge(branch.graph, 1, 2));
    CHECK(has_edge(branch.graph, 1, 3));

    ParseResult nested = parse_smiles("CC(C(=O)O)N");
    CHECK(nested.ok);
    CHECK_EQ(nested.graph.atoms.size(), 6U);
    CHECK_EQ(nested.graph.bonds.size(), 5U);
    CHECK(has_edge(nested.graph, 2, 3, BondType::Double));
    CHECK(has_edge(nested.graph, 2, 4));
    CHECK(has_edge(nested.graph, 1, 5));
}

void test_ring_number_reuse_and_percent() {
    ParseResult percent = parse_smiles("C%10CC%10");
    CHECK(percent.ok);
    CHECK_EQ(percent.graph.atoms.size(), 3U);
    CHECK_EQ(percent.graph.bonds.size(), 3U);
    CHECK_EQ(percent.graph.rings.size(), 1U);
    CHECK_EQ(percent.graph.rings[0].label, 10);
    CHECK_EQ(percent.graph.rings[0].opening_range.offset, 1ULL);
    CHECK_EQ(percent.graph.rings[0].opening_range.length, 3U);
    CHECK_EQ(percent.graph.rings[0].closing_range.offset, 6ULL);
    CHECK(has_edge(percent.graph, 2, 0));

    ParseResult reuse = parse_smiles("C1CC1C1CC1");
    CHECK(reuse.ok);
    CHECK_EQ(reuse.graph.atoms.size(), 6U);
    CHECK_EQ(reuse.graph.bonds.size(), 7U);
    CHECK_EQ(reuse.graph.rings.size(), 2U);
    CHECK_EQ(reuse.graph.rings[0].label, 1);
    CHECK_EQ(reuse.graph.rings[0].opening_atom, 0U);
    CHECK_EQ(reuse.graph.rings[0].closing_atom, 2U);
    CHECK_EQ(reuse.graph.rings[1].label, 1);
    CHECK_EQ(reuse.graph.rings[1].opening_atom, 3U);
    CHECK_EQ(reuse.graph.rings[1].closing_atom, 5U);
    for (uint32_t a = 0; a < 6; ++a) {
        for (uint32_t b = a + 1; b < 6; ++b) {
            const bool expected =
                (a == 0 && b == 1) || (a == 1 && b == 2) || (a == 0 && b == 2) ||
                (a == 2 && b == 3) || (a == 3 && b == 4) || (a == 4 && b == 5) ||
                (a == 3 && b == 5);
            CHECK(has_edge(reuse.graph, a, b) == expected);
        }
    }

    ParseResult separate = parse_smiles("C1CC1.C1CC1");
    CHECK(separate.ok);
    CHECK_EQ(separate.graph.molecules.size(), 2U);
    CHECK_EQ(separate.graph.rings.size(), 2U);
    CHECK_EQ(separate.graph.molecules[0].atom_count, 3);
    CHECK_EQ(separate.graph.molecules[1].atom_count, 3);
    CHECK(has_edge(separate.graph, 2, 0));
    CHECK(has_edge(separate.graph, 5, 3));
}

void test_ring_bond_types_and_directions() {
    ParseResult opening_double = parse_smiles("C=1CCCCC1");
    CHECK(opening_double.ok);
    CHECK_EQ(static_cast<int>(opening_double.graph.rings[0].bond_type),
             static_cast<int>(BondType::Double));
    CHECK(has_edge(opening_double.graph, 5, 0, BondType::Double));

    ParseResult closing_double = parse_smiles("C1CCCCC=1");
    CHECK(closing_double.ok);
    CHECK_EQ(static_cast<int>(closing_double.graph.rings[0].bond_type),
             static_cast<int>(BondType::Double));
    CHECK(has_edge(closing_double.graph, 5, 0, BondType::Double));

    ParseResult directional = parse_smiles("C/C=C\\C");
    CHECK(directional.ok);
    CHECK_EQ(directional.graph.bonds.size(), 3U);
    CHECK(directional.graph.bonds[0].type == BondType::Single);
    CHECK(directional.graph.bonds[0].direction == BondDirection::Up);
    CHECK(directional.graph.bonds[1].type == BondType::Double);
    CHECK(directional.graph.bonds[2].direction == BondDirection::Down);
}

void test_multicomponent_and_valence() {
    ParseResult salts = parse_smiles("[O-].[Na+]");
    CHECK(salts.ok);
    CHECK_EQ(salts.graph.atoms.size(), 2U);
    CHECK_EQ(salts.graph.bonds.size(), 0U);
    CHECK_EQ(salts.graph.molecules.size(), 2U);
    CHECK_EQ(salts.graph.atoms[0].charge, -1);
    CHECK_EQ(salts.graph.atoms[1].charge, 1);

    expect_parse_ok("C(C)(C)C");
    expect_parse_ok("CS(=O)(=O)C");
    expect_parse_ok("P(=O)(O)(O)O");
    expect_parse_ok("[N+](=O)([O-])C");
    expect_parse_ok("C[NH3+]");

    expect_error("C(C)(C)(C)(C)C", ErrorCode::InvalidValence, 0);
    expect_error("C#C#C", ErrorCode::InvalidValence, 2);
}

void test_error_positions() {
    expect_error("C(", ErrorCode::UnclosedBranch, 1);
    expect_error("C)", ErrorCode::UnexpectedCloseParen, 1);
    expect_error("C()", ErrorCode::EmptyBranch, 2);
    expect_error("[", ErrorCode::UnclosedBracket, 0);
    expect_error("[C", ErrorCode::UnclosedBracket, 0);
    expect_error("[13X]", ErrorCode::UnknownElement, 3);
    expect_error("C1", ErrorCode::UnclosedRing, 1);
    expect_error("C1C", ErrorCode::UnclosedRing, 1);
    expect_error("C1CCCCC2", ErrorCode::UnclosedRing, 1);
    expect_error("C1.C1", ErrorCode::OpenRingAcrossComponent, 2);
    expect_error(".C", ErrorCode::EmptyComponent, 0);
    expect_error("C.", ErrorCode::TrailingSeparator, 1);
    expect_error("C..C", ErrorCode::EmptyComponent, 2);
    expect_error("C?", ErrorCode::InvalidCharacter, 1);
    expect_error("C%", ErrorCode::InvalidRingNumber, 1);
    expect_error("C%1", ErrorCode::InvalidRingNumber, 1);
    expect_error("C%1x", ErrorCode::InvalidRingNumber, 1);
    expect_error("C-", ErrorCode::BondWithoutAtom, 1);
    expect_error("-C", ErrorCode::BondWithoutAtom, 0);
}

void test_arbitrary_cut_equivalence() {
    const std::vector<std::string> corpus = {
        "",
        "C",
        "O",
        "[13C]",
        "[2H]O[2H]",
        "[C+2]",
        "[C@@H]",
        "[C:12]",
        "[*]",
        "[*:7]",
        "ClBr",
        "[O-].[Na+]",
        "[Cl-].[NH4+]",
        "c1ccccc1",
        "c1ccc2ccccc2c1",
        "C1CCCCC1",
        "C=1CCCCC1",
        "C1CCCCC=1",
        "C%10CC%10",
        "C1CC1C1CC1",
        "C1CC1.C1CC1",
        "C1CC2CCC1C2",
        "C1C2CC3CC1CC(C2)C3",
        "C12C3C4C1C5C4C3C25",
        "c1ccc2[nH]ccc2c1",
        "c1ccc2c(c1)[nH]c1ccccc12",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "C[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
        "CC(C)O",
        "CC(C(=O)O)N",
        "C/C=C\\C",
        "C[C@H](O)N",
        "[C@@H](O)(N)S",
        "[13CH3][N+](C)(C)C",
        "CS(=O)(=O)C",
        "P(=O)(O)(O)O",
        "C(C)(C)C",
        "C(C)(C)(C)C",
        "C#C#C",
        "C(",
        "C)",
        "C()",
        "[",
        "[C",
        "[13X]",
        "C1",
        "C1C",
        "C1CCCCC2",
        "C1.C1",
        ".C",
        "C.",
        "C..C",
        "C?",
        "C%",
        "C%1",
        "C%1x",
        "C-",
        "-C",
    };

    for (const std::string& input : corpus) {
        const ParseResult whole = parse_smiles(input);
        const std::string whole_json = parse_result_to_json(whole);

        for (std::size_t cut = 1; cut < input.size(); ++cut) {
            const ParseResult chunked = parse_two_chunks(input, cut);
            const std::string chunked_json = parse_result_to_json(chunked);
            if (chunked_json != whole_json) {
                ++g_failures;
                std::cerr << "cut mismatch for " << input << " at " << cut << '\n';
                std::cerr << "whole:   " << whole_json << '\n';
                std::cerr << "chunked: " << chunked_json << '\n';
            }
            ++g_checks;
        }

        for (std::size_t chunk_size : {1U, 2U, 3U, 7U, 16U, 64U}) {
            const ParseResult chunked = parse_smiles_chunks(input, chunk_size);
            const std::string chunked_json = parse_result_to_json(chunked);
            if (chunked_json != whole_json) {
                ++g_failures;
                std::cerr << "fixed-chunk mismatch for " << input << " size " << chunk_size
                          << '\n';
                std::cerr << "whole:   " << whole_json << '\n';
                std::cerr << "chunked: " << chunked_json << '\n';
            }
            ++g_checks;
        }

        std::mt19937 rng(50034u);
        if (input.size() > 8) {
            for (int iteration = 0; iteration < 24; ++iteration) {
                std::vector<std::size_t> cuts;
                const int cut_count = 1 + rng() % 4;
                for (int i = 0; i < cut_count; ++i) {
                    cuts.push_back(1 + rng() % (input.size() - 1));
                }
                const ParseResult cut_result = parse_smiles_cuts(input, cuts);
                if (parse_result_to_json(cut_result) != whole_json) {
                    ++g_failures;
                    std::cerr << "random-cut mismatch for " << input << '\n';
                    return;
                }
                ++g_checks;
            }
        }
    }
}

}  // namespace

int main() {
    test_empty_and_single_distinct();
    test_atom_metadata();
    test_aromatic_and_branches();
    test_ring_number_reuse_and_percent();
    test_ring_bond_types_and_directions();
    test_multicomponent_and_valence();
    test_error_positions();
    test_arbitrary_cut_equivalence();

    std::cout << "smiles tests: " << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
