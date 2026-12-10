#ifndef HULL_BATCH_HULL_BATCH_HPP
#define HULL_BATCH_HULL_BATCH_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hullbatch {

// StrictVertices returns only extreme corners. Points lying on a hull edge,
// including strictly collinear input points, are not part of the result.
//
// AllBoundary returns every distinct coordinate on the cyclic boundary in
// canonical CCW order. Degenerate sets return points in lexicographic order.
enum class CollinearMode {
    StrictVertices,
    AllBoundary,
};

// LowestId keeps one deterministic representative for each exact coordinate:
// the smallest original zero-based ID. AllIds expands selected coordinates to
// every input ID sharing that coordinate, sorted by ID.
enum class DuplicateMode {
    LowestId,
    AllIds,
};

struct Options {
    CollinearMode collinear = CollinearMode::StrictVertices;
    DuplicateMode duplicates = DuplicateMode::LowestId;
};

template <class T>
struct Point {
    T x{};
    T y{};

    bool operator==(const Point& other) const {
        return x == other.x && y == other.y;
    }
};

struct HullResult {
    std::vector<uint32_t> ids;
    bool empty = false;
    bool degenerate = false;
    uint32_t input_count = 0;
    uint32_t unique_count = 0;
    long double twice_area = 0.0L;
};

template <class T>
struct Batch {
    std::vector<Point<T>> points;
    Options options{};
};

// Explicit vertex IDs are part of the input record. This layout is used by the
// memory-conscious in-place entry point. For 64-bit coordinates it is 24 bytes
// per record because of alignment; for 32-bit coordinates it is 12 bytes.
template <class T>
struct IndexedPoint {
    T x{};
    T y{};
    uint32_t id = 0;
};

namespace detail {

inline int compare_u128(uint64_t left_lo, uint64_t left_hi,
                      uint64_t right_lo, uint64_t right_hi) {
    if (left_hi != right_hi) {
        return left_hi < right_hi ? -1 : 1;
    }
    if (left_lo != right_lo) {
        return left_lo < right_lo ? -1 : 1;
    }
    return 0;
}

// Exact sign of (b-a) x (c-a) for signed 64-bit coordinates. Coordinate
// differences are formed modulo 2^64 and their magnitudes are multiplied as
// unsigned 128-bit values, so LLONG_MIN/LLONG_MAX do not overflow.
inline int cross_sign_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by,
                          int64_t cx, int64_t cy) {
    const uint64_t axb = static_cast<uint64_t>(ax);
    const uint64_t ayb = static_cast<uint64_t>(ay);
    const uint64_t bxb = static_cast<uint64_t>(bx);
    const uint64_t byb = static_cast<uint64_t>(by);
    const uint64_t cxb = static_cast<uint64_t>(cx);
    const uint64_t cyb = static_cast<uint64_t>(cy);

    auto delta = [](uint64_t from_bits, uint64_t to_bits) {
        const bool negative =
            static_cast<int64_t>(to_bits) < static_cast<int64_t>(from_bits);
        const uint64_t magnitude =
            negative ? (from_bits - to_bits) : (to_bits - from_bits);
        return std::make_pair(negative, magnitude);
    };

    const auto dx1 = delta(axb, bxb);
    const auto dy1 = delta(ayb, byb);
    const auto dx2 = delta(axb, cxb);
    const auto dy2 = delta(ayb, cyb);

    auto product = [](bool negative_x, uint64_t magnitude_x,
                      bool negative_y, uint64_t magnitude_y) {
        const __uint128_t value =
            static_cast<__uint128_t>(magnitude_x) * magnitude_y;
        const bool negative =
            (negative_x != negative_y) && value != 0;
        return std::make_tuple(negative, static_cast<uint64_t>(value),
                               static_cast<uint64_t>(value >> 64));
    };

    // cross = dx1*dy2 - dy1*dx2
    const auto first = product(dx1.first, dx1.second, dy2.first, dy2.second);
    const auto second = product(dy1.first, dy1.second, dx2.first, dx2.second);

    const bool first_negative = std::get<0>(first);
    const bool second_negative = std::get<0>(second);
    const int magnitude_cmp = compare_u128(
        std::get<1>(first), std::get<2>(first),
        std::get<1>(second), std::get<2>(second));

    if (first_negative == second_negative) {
        return first_negative ? -magnitude_cmp : magnitude_cmp;
    }
    return first_negative ? -1 : 1;
}

template <class T>
int orientation_sign(const Point<T>& a, const Point<T>& b,
                     const Point<T>& c) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T> &&
                  sizeof(T) <= sizeof(int64_t)) {
        return cross_sign_i64(static_cast<int64_t>(a.x),
                              static_cast<int64_t>(a.y),
                              static_cast<int64_t>(b.x),
                              static_cast<int64_t>(b.y),
                              static_cast<int64_t>(c.x),
                              static_cast<int64_t>(c.y));
    } else if constexpr (std::is_integral_v<T>) {
        const __int128_t ax = static_cast<__int128_t>(a.x);
        const __int128_t ay = static_cast<__int128_t>(a.y);
        const __int128_t bx = static_cast<__int128_t>(b.x);
        const __int128_t by = static_cast<__int128_t>(b.y);
        const __int128_t cx = static_cast<__int128_t>(c.x);
        const __int128_t cy = static_cast<__int128_t>(c.y);
        const __int128_t cross =
            (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        return (cross > 0) - (cross < 0);
    } else {
        const long double ax = static_cast<long double>(a.x);
        const long double ay = static_cast<long double>(a.y);
        const long double bx = static_cast<long double>(b.x);
        const long double by = static_cast<long double>(b.y);
        const long double cx = static_cast<long double>(c.x);
        const long double cy = static_cast<long double>(c.y);
        const long double cross = (bx - ax) * (cy - ay) -
                                  (by - ay) * (cx - ax);
        return (cross > 0) - (cross < 0);
    }
}

template <class T>
int coordinate_sign(T value) {
    if constexpr (std::is_integral_v<T>) {
        return (value > 0) - (value < 0);
    } else {
        const long double converted = static_cast<long double>(value);
        return (converted > 0) - (converted < 0);
    }
}

template <class T>
int coordinate_delta_sign(T from, T to) {
    if constexpr (std::is_integral_v<T>) {
        return (to > from) - (to < from);
    } else {
        return coordinate_sign(static_cast<long double>(to) -
                               static_cast<long double>(from));
    }
}

template <class T>
uint64_t coordinate_delta_magnitude(T from, T to) {
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T> &&
                  sizeof(T) <= sizeof(int64_t)) {
        const uint64_t from_bits = static_cast<uint64_t>(from);
        const uint64_t to_bits = static_cast<uint64_t>(to);
        return (to < from) ? (from_bits - to_bits) : (to_bits - from_bits);
    } else {
        const long double delta =
            static_cast<long double>(to) - static_cast<long double>(from);
        return static_cast<uint64_t>(delta < 0 ? -delta : delta);
    }
}

template <class T>
bool coordinate_less(const Point<T>& left, const Point<T>& right) {
    if (left.x != right.x) {
        return left.x < right.x;
    }
    return left.y < right.y;
}

template <class T>
bool coordinate_equal(const Point<T>& left, const Point<T>& right) {
    return left.x == right.x && left.y == right.y;
}

inline uint32_t checked_count(size_t count) {
    if (count > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("hull_batch supports at most 2^32-1 points");
    }
    return static_cast<uint32_t>(count);
}

template <class T>
void validate_points(const std::vector<Point<T>>& points) {
    if constexpr (std::is_floating_point_v<T>) {
        for (const Point<T>& point : points) {
            if (!std::isfinite(static_cast<long double>(point.x)) ||
                !std::isfinite(static_cast<long double>(point.y))) {
                throw std::invalid_argument("hull_batch requires finite coordinates");
            }
        }
    }
}

template <class T>
std::vector<uint32_t> sorted_ids(const std::vector<Point<T>>& points) {
    const uint32_t count = checked_count(points.size());
    std::vector<uint32_t> ids(count);
    std::iota(ids.begin(), ids.end(), uint32_t{0});
    std::sort(ids.begin(), ids.end(), [&](uint32_t left, uint32_t right) {
        if (coordinate_less(points[left], points[right])) {
            return true;
        }
        if (coordinate_less(points[right], points[left])) {
            return false;
        }
        return left < right;
    });
    return ids;
}

// The input is sorted by (x, y, id). Keeping the first ID per coordinate
// gives the smallest original ID for every exact duplicate group.
template <class T>
void compact_to_unique_coordinates(std::vector<uint32_t>& ids,
                                   const std::vector<Point<T>>& points) {
    size_t write = 0;
    for (size_t read = 0; read < ids.size(); ++read) {
        const uint32_t id = ids[read];
        if (write == 0 ||
            !coordinate_equal(points[ids[write - 1]], points[id])) {
            ids[write++] = id;
        }
    }
    ids.resize(write);
}

template <class T>
std::vector<uint32_t> andrew_boundary(
    const std::vector<Point<T>>& points,
    const std::vector<uint32_t>& ordered_ids) {
    if (ordered_ids.empty()) {
        return {};
    }
    if (ordered_ids.size() == 1) {
        return ordered_ids;
    }

    bool all_collinear = true;
    for (size_t i = 2; i < ordered_ids.size(); ++i) {
        if (orientation_sign(points[ordered_ids[0]],
                             points[ordered_ids[1]],
                             points[ordered_ids[i]]) != 0) {
            all_collinear = false;
            break;
        }
    }
    if (all_collinear) {
        // Lexicographic order is monotone along a line: x is monotone for a
        // non-vertical line, and y is monotone for a vertical line.
        return ordered_ids;
    }

    std::vector<uint32_t> lower;
    std::vector<uint32_t> upper;
    lower.reserve(ordered_ids.size());
    upper.reserve(ordered_ids.size());

    for (uint32_t id : ordered_ids) {
        while (lower.size() >= 2 &&
               orientation_sign(points[lower[lower.size() - 2]],
                                points[lower.back()], points[id]) < 0) {
            lower.pop_back();
        }
        lower.push_back(id);
    }
    for (size_t index = ordered_ids.size(); index-- > 0;) {
        const uint32_t id = ordered_ids[index];
        while (upper.size() >= 2 &&
               orientation_sign(points[upper[upper.size() - 2]],
                                points[upper.back()], points[id]) < 0) {
            upper.pop_back();
        }
        upper.push_back(id);
    }

    std::vector<uint32_t> result;
    result.reserve(lower.size() + upper.size() - 2);
    for (size_t i = 0; i + 1 < lower.size(); ++i) {
        result.push_back(lower[i]);
    }
    for (size_t i = 0; i + 1 < upper.size(); ++i) {
        result.push_back(upper[i]);
    }
    return result;
}

// Memory-efficient strict Graham scan. The vector is reordered in place and
// finally resized to the hull IDs, so the only large auxiliary allocation is
// the ID array itself.
template <class T>
std::vector<uint32_t> graham_strict(std::vector<uint32_t> ids,
                                    const std::vector<Point<T>>& points) {
    if (ids.size() <= 1) {
        return ids;
    }

    const uint32_t lex_min_id = ids[0];
    size_t pivot_position = 0;
    for (size_t i = 1; i < ids.size(); ++i) {
        const Point<T>& candidate = points[ids[i]];
        const Point<T>& pivot = points[ids[pivot_position]];
        if (candidate.y < pivot.y ||
            (candidate.y == pivot.y && candidate.x < pivot.x) ||
            (candidate.y == pivot.y && candidate.x == pivot.x &&
             ids[i] < ids[pivot_position])) {
            pivot_position = i;
        }
    }

    std::iter_swap(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(pivot_position));
    const uint32_t pivot_id = ids[0];
    const Point<T>& pivot = points[pivot_id];

    std::sort(ids.begin() + 1, ids.end(), [&](uint32_t left, uint32_t right) {
        const Point<T>& left_point = points[left];
        const Point<T>& right_point = points[right];

        const int left_dx_sign = coordinate_delta_sign(pivot.x, left_point.x);
        const int left_dy_sign = coordinate_delta_sign(pivot.y, left_point.y);
        const int right_dx_sign = coordinate_delta_sign(pivot.x, right_point.x);
        const int right_dy_sign = coordinate_delta_sign(pivot.y, right_point.y);

        const int left_half =
            (left_dy_sign > 0 || (left_dy_sign == 0 && left_dx_sign > 0)) ? 0 : 1;
        const int right_half =
            (right_dy_sign > 0 || (right_dy_sign == 0 && right_dx_sign > 0)) ? 0 : 1;
        if (left_half != right_half) {
            return left_half < right_half;
        }

        const int turn = orientation_sign(pivot, left_point, right_point);
        if (turn != 0) {
            return turn > 0;
        }

        // On the same ray, increasing absolute x delta is increasing distance.
        // If x is unchanged, use the y delta. This is exact for integer data.
        uint64_t left_distance =
            coordinate_delta_magnitude(pivot.x, left_point.x);
        uint64_t right_distance =
            coordinate_delta_magnitude(pivot.x, right_point.x);
        if (left_distance != right_distance) {
            return left_distance < right_distance;
        }
        left_distance = coordinate_delta_magnitude(pivot.y, left_point.y);
        right_distance = coordinate_delta_magnitude(pivot.y, right_point.y);
        if (left_distance != right_distance) {
            return left_distance < right_distance;
        }
        return left < right;
    });

    size_t hull_size = 1;
    for (size_t i = 1; i < ids.size(); ++i) {
        const uint32_t current = ids[i];
        while (hull_size >= 2) {
            const uint32_t previous = ids[hull_size - 1];
            const uint32_t before_previous = ids[hull_size - 2];
            if (orientation_sign(points[before_previous], points[previous],
                                points[current]) <= 0) {
                --hull_size;
            } else {
                break;
            }
        }
        ids[hull_size++] = current;
    }
    ids.resize(hull_size);

    // Graham starts at the lowest y then x. Rotate the same CCW cycle to the
    // lexicographically smallest (x, y, id) start used by the canonical
    // monotone-chain convention.
    const auto lex_min_position =
        std::find(ids.begin(), ids.end(), lex_min_id);
    if (lex_min_position != ids.end()) {
        std::rotate(ids.begin(), lex_min_position, ids.end());
    }
    return ids;
}

template <class T>
long double polygon_twice_area(const std::vector<Point<T>>& points,
                               const std::vector<uint32_t>& hull) {
    if (hull.size() < 3) {
        return 0.0L;
    }
    long double area2 = 0.0L;
    for (size_t i = 0; i < hull.size(); ++i) {
        const uint32_t current = hull[i];
        const uint32_t next = hull[(i + 1) % hull.size()];
        area2 += static_cast<long double>(points[current].x) *
                     static_cast<long double>(points[next].y) -
                 static_cast<long double>(points[current].y) *
                     static_cast<long double>(points[next].x);
    }
    return area2 < 0 ? -area2 : area2;
}

template <class T>
void expand_duplicate_groups(const std::vector<Point<T>>& points,
                             const std::vector<uint32_t>& sorted_all_ids,
                             const std::vector<uint32_t>& unique_hull,
                             std::vector<uint32_t>& output) {
    output.reserve(unique_hull.size() + sorted_all_ids.size());
    for (uint32_t representative : unique_hull) {
        const Point<T>& coordinate = points[representative];
        auto first = std::lower_bound(
            sorted_all_ids.begin(), sorted_all_ids.end(), representative,
            [&](uint32_t id, uint32_t value) {
                return coordinate_less(points[id], points[value]);
            });
        auto last = first;
        while (last != sorted_all_ids.end() &&
               coordinate_equal(points[*last], coordinate)) {
            ++last;
        }
        for (auto it = first; it != last; ++it) {
            output.push_back(*it);
        }
    }
}

} // namespace detail

template <class T>
HullResult compute_hull(const std::vector<Point<T>>& points,
                        Options options = {}) {
    detail::validate_points(points);
    HullResult result;
    result.input_count = detail::checked_count(points.size());
    if (points.empty()) {
        result.empty = true;
        return result;
    }

    std::vector<uint32_t> sorted_all = detail::sorted_ids(points);
    std::vector<uint32_t> unique_sequence;
    const std::vector<uint32_t>* canonical_sequence = nullptr;

    if (options.duplicates == DuplicateMode::LowestId) {
        detail::compact_to_unique_coordinates(sorted_all, points);
        result.unique_count = static_cast<uint32_t>(sorted_all.size());
        canonical_sequence = &sorted_all;
    } else {
        unique_sequence.reserve(sorted_all.size());
        for (uint32_t id : sorted_all) {
            if (unique_sequence.empty() ||
                !detail::coordinate_equal(points[unique_sequence.back()],
                                          points[id])) {
                unique_sequence.push_back(id);
            }
        }
        result.unique_count = static_cast<uint32_t>(unique_sequence.size());
        canonical_sequence = &unique_sequence;
    }

    std::vector<uint32_t> unique_hull;
    if (options.duplicates == DuplicateMode::LowestId &&
        options.collinear == CollinearMode::StrictVertices) {
        unique_hull = detail::graham_strict(std::move(sorted_all), points);
    } else if (options.collinear == CollinearMode::StrictVertices) {
        unique_hull = detail::graham_strict(std::move(unique_sequence), points);
    } else {
        unique_hull = detail::andrew_boundary(points, *canonical_sequence);
    }

    result.degenerate = unique_hull.size() <= 2 ||
                        detail::polygon_twice_area(points, unique_hull) == 0.0L;
    result.twice_area = detail::polygon_twice_area(points, unique_hull);

    if (options.duplicates == DuplicateMode::LowestId) {
        result.ids = std::move(unique_hull);
    } else {
        detail::expand_duplicate_groups(points, sorted_all, unique_hull,
                                        result.ids);
    }
    return result;
}

template <class T>
std::vector<HullResult> process_batches(const std::vector<Batch<T>>& batches) {
    std::vector<HullResult> results;
    results.reserve(batches.size());
    for (const Batch<T>& batch : batches) {
        results.push_back(compute_hull(batch.points, batch.options));
    }
    return results;
}

template <class T>
std::vector<uint32_t> compute_strict_hull_ids_in_place(
    std::vector<IndexedPoint<T>>& points,
    size_t* unique_count_out = nullptr) {
    if (points.empty()) {
        return {};
    }
    detail::checked_count(points.size());

    std::sort(points.begin(), points.end(),
              [](const IndexedPoint<T>& left, const IndexedPoint<T>& right) {
                  if (left.x != right.x) return left.x < right.x;
                  if (left.y != right.y) return left.y < right.y;
                  return left.id < right.id;
              });

    size_t unique_count = 0;
    for (size_t read = 0; read < points.size(); ++read) {
        const IndexedPoint<T> current = points[read];
        if (unique_count == 0 ||
            points[unique_count - 1].x != current.x ||
            points[unique_count - 1].y != current.y) {
            points[unique_count++] = current;
        }
    }
    points.resize(unique_count);
    if (unique_count_out != nullptr) {
        *unique_count_out = unique_count;
    }

    const uint32_t lex_min_id = points.front().id;
    size_t pivot_position = 0;
    for (size_t i = 1; i < points.size(); ++i) {
        const IndexedPoint<T>& candidate = points[i];
        const IndexedPoint<T>& pivot = points[pivot_position];
        if (candidate.y < pivot.y ||
            (candidate.y == pivot.y && candidate.x < pivot.x) ||
            (candidate.y == pivot.y && candidate.x == pivot.x &&
             candidate.id < pivot.id)) {
            pivot_position = i;
        }
    }

    std::iter_swap(points.begin(),
                   points.begin() + static_cast<std::ptrdiff_t>(pivot_position));
    const IndexedPoint<T> pivot = points.front();

    std::sort(points.begin() + 1, points.end(),
              [&](const IndexedPoint<T>& left, const IndexedPoint<T>& right) {
                  const Point<T> pivot_point{pivot.x, pivot.y};
                  const Point<T> left_point{left.x, left.y};
                  const Point<T> right_point{right.x, right.y};
                  const int left_half =
                      (detail::coordinate_delta_sign(pivot.y, left.y) > 0 ||
                       (detail::coordinate_delta_sign(pivot.y, left.y) == 0 &&
                        detail::coordinate_delta_sign(pivot.x, left.x) > 0))
                          ? 0 : 1;
                  const int right_half =
                      (detail::coordinate_delta_sign(pivot.y, right.y) > 0 ||
                       (detail::coordinate_delta_sign(pivot.y, right.y) == 0 &&
                        detail::coordinate_delta_sign(pivot.x, right.x) > 0))
                          ? 0 : 1;
                  if (left_half != right_half) return left_half < right_half;

                  const int turn = detail::orientation_sign(
                      pivot_point, left_point, right_point);
                  if (turn != 0) return turn > 0;

                  uint64_t left_distance =
                      detail::coordinate_delta_magnitude(pivot.x, left.x);
                  uint64_t right_distance =
                      detail::coordinate_delta_magnitude(pivot.x, right.x);
                  if (left_distance != right_distance) {
                      return left_distance < right_distance;
                  }
                  left_distance =
                      detail::coordinate_delta_magnitude(pivot.y, left.y);
                  right_distance =
                      detail::coordinate_delta_magnitude(pivot.y, right.y);
                  if (left_distance != right_distance) {
                      return left_distance < right_distance;
                  }
                  return left.id < right.id;
              });

    size_t hull_size = 1;
    for (size_t i = 1; i < points.size(); ++i) {
        const IndexedPoint<T> current = points[i];
        while (hull_size >= 2) {
            const IndexedPoint<T>& previous = points[hull_size - 1];
            const IndexedPoint<T>& before_previous = points[hull_size - 2];
            const int turn = detail::orientation_sign(
                Point<T>{before_previous.x, before_previous.y},
                Point<T>{previous.x, previous.y},
                Point<T>{current.x, current.y});
            if (turn <= 0) {
                --hull_size;
            } else {
                break;
            }
        }
        points[hull_size++] = current;
    }
    points.resize(hull_size);

    const auto lex_min_position =
        std::find_if(points.begin(), points.end(),
                     [lex_min_id](const IndexedPoint<T>& point) {
                         return point.id == lex_min_id;
                     });
    if (lex_min_position != points.end()) {
        std::rotate(points.begin(), lex_min_position, points.end());
    }

    std::vector<uint32_t> ids;
    ids.reserve(points.size());
    for (const IndexedPoint<T>& point : points) {
        ids.push_back(point.id);
    }
    return ids;
}

} // namespace hullbatch

#endif
