#include "hull_batch/hull_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

std::string ids_to_string(const std::vector<uint32_t>& ids) {
    std::ostringstream output;
    output << '[';
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) output << ',';
        output << ids[i];
    }
    output << ']';
    return output.str();
}

template <class T>
int orientation(const hullbatch::Point<T>& a,
                 const hullbatch::Point<T>& b,
                 const hullbatch::Point<T>& c) {
    return hullbatch::detail::orientation_sign(a, b, c);
}

template <class T>
void verify_ccw_boundary(const std::vector<hullbatch::Point<T>>& points,
                         const std::vector<uint32_t>& hull,
                         const std::string& label) {
    check(hull.size() >= 2 || points.size() <= 1,
          label + ": hull has a valid degenerate size");
    if (hull.size() < 3) {
        return;
    }
    for (size_t i = 0; i < hull.size(); ++i) {
        const uint32_t a = hull[i];
        const uint32_t b = hull[(i + 1) % hull.size()];
        const uint32_t c = hull[(i + 2) % hull.size()];
        check(orientation(points[a], points[b], points[c]) > 0,
              label + ": strict CCW turn at ID " + std::to_string(b) +
                  " got " + ids_to_string(hull));
        for (uint32_t p = 0; p < points.size(); ++p) {
            check(orientation(points[a], points[b], points[p]) >= 0,
                  label + ": all points are left of edge " +
                      std::to_string(a) + "->" + std::to_string(b));
        }
    }
}

void test_empty_and_small() {
    {
        std::vector<hullbatch::Point<long long>> points;
        auto result = hullbatch::compute_hull(points);
        check(result.empty && result.ids.empty() && result.input_count == 0,
              "empty batch returns empty result");
    }
    {
        std::vector<hullbatch::Point<long long>> points{{7, -3}};
        auto result = hullbatch::compute_hull(points);
        check(result.ids == std::vector<uint32_t>{0},
              "single point returns its ID, got " + ids_to_string(result.ids));
    }
    {
        std::vector<hullbatch::Point<long long>> points{{2, 2}, {-1, -1}};
        auto result = hullbatch::compute_hull(points);
        check(result.ids == std::vector<uint32_t>{1, 0},
              "two points use lexicographic order, got " +
                  ids_to_string(result.ids));
    }
}

void test_square_and_collinear() {
    std::vector<hullbatch::Point<long long>> points = {
        {0, 0}, {1, 0}, {2, 0}, {2, 1}, {1, 1}, {0, 1}};

    auto strict = hullbatch::compute_hull(points);
    check(strict.ids == std::vector<uint32_t>{0, 2, 3, 5},
          "strict square excludes collinear interior IDs, got " +
              ids_to_string(strict.ids));
    verify_ccw_boundary(points, strict.ids, "strict square");

    hullbatch::Options boundary_options;
    boundary_options.collinear = hullbatch::CollinearMode::AllBoundary;
    auto boundary = hullbatch::compute_hull(points, boundary_options);
    check(boundary.ids == std::vector<uint32_t>{0, 1, 2, 3, 4, 5},
          "boundary mode keeps every collinear point in canonical cycle, got " +
              ids_to_string(boundary.ids));

    // Reverse the input while carrying each coordinate with its original ID.
    std::vector<hullbatch::Point<long long>> reversed(points.rbegin(),
                                                     points.rend());
    auto reversed_boundary =
        hullbatch::compute_hull(reversed, boundary_options);
    const std::vector<uint32_t> expected_original_ids = {0, 1, 2, 3, 4, 5};
    std::vector<uint32_t> mapped;
    for (uint32_t new_id : reversed_boundary.ids) {
        // New ID i corresponds to old ID n-1-i because the vector was reversed.
        mapped.push_back(static_cast<uint32_t>(points.size() - 1 - new_id));
    }
    check(mapped == expected_original_ids,
          "boundary policy is invariant under input reversal after ID mapping, got " +
              ids_to_string(mapped));
}

void test_duplicates() {
    std::vector<hullbatch::Point<long long>> points = {
        {0, 0}, {0, 0}, {1, 0}, {0, 1}, {1, 0}};

    auto lowest = hullbatch::compute_hull(points);
    check(lowest.ids == std::vector<uint32_t>{0, 2, 3},
          "duplicate coordinates use lowest ID, got " +
              ids_to_string(lowest.ids));

    hullbatch::Options all_options;
    all_options.duplicates = hullbatch::DuplicateMode::AllIds;
    auto all = hullbatch::compute_hull(points, all_options);
    check(all.ids == std::vector<uint32_t>{0, 1, 2, 4, 3},
          "all duplicate IDs are expanded in ID order, got " +
              ids_to_string(all.ids));

    hullbatch::Options boundary_all_duplicates;
    boundary_all_duplicates.collinear = hullbatch::CollinearMode::AllBoundary;
    boundary_all_duplicates.duplicates = hullbatch::DuplicateMode::AllIds;
    std::vector<hullbatch::Point<long long>> collinear_duplicates = {
        {0, 0}, {0, 0}, {1, 0}, {2, 0}, {2, 0}, {2, 1}, {0, 1}};
    auto result = hullbatch::compute_hull(collinear_duplicates,
                                          boundary_all_duplicates);
    check(result.ids ==
              std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6},
          "boundary and duplicate expansion preserve canonical order, got " +
              ids_to_string(result.ids));
}

void test_exact_and_near_collinear() {
    // Mathematically collinear across the full signed 64-bit range.
    std::vector<hullbatch::Point<int64_t>> exact_line = {
        {std::numeric_limits<int64_t>::min(),
         std::numeric_limits<int64_t>::min()},
        {0, 0},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::max()}};
    auto strict_line = hullbatch::compute_hull(exact_line);
    check(strict_line.ids == std::vector<uint32_t>{0, 2},
          "exact extreme collinearity uses exact zero cross, got " +
              ids_to_string(strict_line.ids));

    hullbatch::Options boundary;
    boundary.collinear = hullbatch::CollinearMode::AllBoundary;
    auto all_line = hullbatch::compute_hull(exact_line, boundary);
    check(all_line.ids == std::vector<uint32_t>{0, 1, 2},
          "all collinear IDs are retained in lex order, got " +
              ids_to_string(all_line.ids));

    // A deviation of one unit at a huge span is not strict collinear. An
    // epsilon-style test could discard the top point; exact arithmetic keeps it.
    const int64_t span = 1'000'000'000'000'000'000LL;
    std::vector<hullbatch::Point<int64_t>> near_line = {
        {-span, 0}, {0, 1}, {span, 0}};
    auto near = hullbatch::compute_hull(near_line);
    check(near.ids == std::vector<uint32_t>{0, 2, 1},
          "tiny relative deviation remains a strict hull vertex, got " +
              ids_to_string(near.ids));
    verify_ccw_boundary(near_line, near.ids, "near-collinear");

    // Coordinate differences whose products approach 2^128 must not overflow.
    std::vector<hullbatch::Point<int64_t>> extreme_triangle = {
        {std::numeric_limits<int64_t>::min(),
         std::numeric_limits<int64_t>::min()},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::max()},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::min()}};
    auto extreme = hullbatch::compute_hull(extreme_triangle);
    check(extreme.ids == std::vector<uint32_t>{0, 2, 1},
          "full-range triangle uses overflow-safe orientation, got " +
              ids_to_string(extreme.ids));
    verify_ccw_boundary(extreme_triangle, extreme.ids, "extreme triangle");
}

void test_batch_isolation() {
    std::vector<hullbatch::Point<long long>> shared = {
        {0, 0}, {1, 0}, {2, 0}, {2, 1}, {1, 1}, {0, 1}};

    hullbatch::Options boundary;
    boundary.collinear = hullbatch::CollinearMode::AllBoundary;
    hullbatch::Options strict;

    std::vector<hullbatch::Batch<long long>> batches;
    batches.push_back({shared, boundary});
    batches.push_back({shared, strict});
    batches.push_back({shared, boundary});

    auto results = hullbatch::process_batches(batches);
    check(results.size() == 3, "three independent batches return three results");
    check(results[0].ids == std::vector<uint32_t>{0, 1, 2, 3, 4, 5},
          "first boundary batch keeps collinear points");
    check(results[1].ids == std::vector<uint32_t>{0, 2, 3, 5},
          "second strict batch does not inherit boundary policy");
    check(results[2].ids == results[0].ids,
          "third boundary batch is reproducible after a strict batch");

    auto strict_again = hullbatch::compute_hull(shared, strict);
    check(strict_again.ids == results[1].ids,
          "later standalone strict call remains isolated");
}

void test_indexed_in_place() {
    std::vector<hullbatch::IndexedPoint<long long>> records = {
        {0, 0, 0}, {1, 0, 1}, {2, 0, 2},
        {2, 1, 3}, {1, 1, 4}, {0, 1, 5}};
    size_t unique_count = 0;
    auto ids = hullbatch::compute_strict_hull_ids_in_place(records,
                                                            &unique_count);
    check(unique_count == 6, "indexed path counts six unique coordinates");
    check(ids == std::vector<uint32_t>{0, 2, 3, 5},
          "indexed in-place strict hull matches canonical IDs, got " +
              ids_to_string(ids));
    check(records.size() == 4, "indexed record vector is compacted to hull");
    check(records[0].id == 0 && records[1].id == 2 &&
              records[2].id == 3 && records[3].id == 5,
          "compacted indexed records retain rotated canonical order");

    std::vector<hullbatch::IndexedPoint<int64_t>> extreme = {
        {std::numeric_limits<int64_t>::min(),
         std::numeric_limits<int64_t>::min(), 0},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::max(), 1},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::min(), 2}};
    auto extreme_ids =
        hullbatch::compute_strict_hull_ids_in_place(extreme);
    check(extreme_ids == std::vector<uint32_t>{0, 2, 1},
          "indexed in-place path handles full int64 range, got " +
              ids_to_string(extreme_ids));
}

void test_random_permutations_and_invariants() {
    std::mt19937_64 rng(0x5eed1234ULL);
    std::uniform_int_distribution<long long> coordinate(-1000, 1000);

    for (int trial = 0; trial < 300; ++trial) {
        const size_t n = static_cast<size_t>(2 + rng() % 80);
        std::vector<hullbatch::Point<long long>> points;
        points.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            points.push_back({coordinate(rng), coordinate(rng)});
        }

        auto canonical = hullbatch::compute_hull(points);
        verify_ccw_boundary(points, canonical.ids,
                            "random trial " + std::to_string(trial));

        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), size_t{0});
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<hullbatch::Point<long long>> permuted;
        permuted.reserve(n);
        for (size_t old_index : order) {
            permuted.push_back(points[old_index]);
        }
        auto permuted_result = hullbatch::compute_hull(permuted);

        std::vector<hullbatch::Point<long long>> canonical_coordinates;
        for (uint32_t id : canonical.ids) {
            canonical_coordinates.push_back(points[id]);
        }
        std::vector<hullbatch::Point<long long>> permuted_coordinates;
        for (uint32_t id : permuted_result.ids) {
            permuted_coordinates.push_back(permuted[id]);
        }
        check(canonical_coordinates == permuted_coordinates,
              "random permutation preserves canonical hull coordinate cycle in trial " +
                  std::to_string(trial));

        hullbatch::Options boundary_options;
        boundary_options.collinear = hullbatch::CollinearMode::AllBoundary;
        auto boundary = hullbatch::compute_hull(points, boundary_options);
        verify_ccw_boundary(points, boundary.ids,
                            "random boundary trial " + std::to_string(trial));
        for (uint32_t corner : canonical.ids) {
            check(std::find(boundary.ids.begin(), boundary.ids.end(), corner) !=
                      boundary.ids.end(),
                  "boundary output contains every strict corner in trial " +
                      std::to_string(trial));
        }
    }
}

} // namespace

int main() {
    test_empty_and_small();
    test_square_and_collinear();
    test_duplicates();
    test_exact_and_near_collinear();
    test_batch_isolation();
    test_indexed_in_place();
    test_random_permutations_and_invariants();

    std::cout << "hull_tests: " << checks << " checks, " << failures
              << " failures\n";
    return failures == 0 ? 0 : 1;
}
