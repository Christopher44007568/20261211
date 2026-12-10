#include "sliding_median/sliding_median.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace sliding_median;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& description) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << description << '\n';
    }
}

bool almost_equal(double actual, double expected) {
    if (std::isnan(expected)) {
        return std::isnan(actual);
    }
    if (std::isinf(expected)) {
        return std::isinf(actual) && std::signbit(actual) == std::signbit(expected);
    }
    return actual == expected;
}

void check_optional(const std::optional<double>& actual, double expected,
                    const std::string& description) {
    check(actual.has_value(), description + " (result is empty)");
    if (actual.has_value()) {
        check(almost_equal(*actual, expected),
              description + " (expected " + std::to_string(expected) +
                  ", got " + std::to_string(*actual) + ")");
    }
}

void check_empty(const std::optional<double>& actual, const std::string& description) {
    check(!actual.has_value(), description + " (expected empty)");
}

std::vector<double> deterministic_sequence(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> real(-100.0, 100.0);
    std::uniform_int_distribution<int> small(-5, 5);

    std::vector<double> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned kind = static_cast<unsigned>(rng() % 6);
        if (kind == 0) {
            values[i] = static_cast<double>(small(rng));
        } else if (kind == 1) {
            values[i] = real(rng);
        } else if (kind == 2) {
            values[i] = static_cast<double>(rng() % 3);
        } else if (kind == 3) {
            values[i] = -static_cast<double>(rng() % 3);
        } else if (kind == 4) {
            values[i] = rng() % 2 ? std::numeric_limits<double>::infinity()
                                  : -std::numeric_limits<double>::infinity();
        } else {
            values[i] = std::numeric_limits<double>::quiet_NaN();
        }
    }
    return values;
}

void test_basic_medians_and_zero_vs_empty() {
    check_optional(median_of_range(std::vector<double>{3.0, 1.0, 2.0}), 2.0, "odd median");
    check_optional(median_of_range(std::vector<double>{4.0, 1.0, 3.0, 2.0}), 2.5, "even median");
    check_optional(median_of_range(std::vector<double>{2.0, 2.0, 1.0, 2.0}), 2.0, "duplicate even median");
    check_optional(median_of_range(std::vector<double>{7.0, 7.0, 7.0}), 7.0, "constant odd median");
    check_optional(median_of_range(std::vector<double>{1.0, 1.0, 2.0, 2.0}), 1.5, "constant-pair even median");

    const std::vector<double> zero{0.0};
    check_optional(median_of_range(zero), 0.0, "true zero is a value");
    check_empty(median_of_range(nullptr, 0), "empty range is not zero");

    RollingMedian zero_window(0);
    check_empty(zero_window.median(), "zero-length stream starts empty");
    zero_window.push(0.0);
    check_empty(zero_window.median(), "zero-length stream remains empty after push");

    RollingMedian one_window(1);
    one_window.push(0.0);
    check_optional(one_window.median(), 0.0, "single zero value is present");

    RollingMedian negative_zero(1);
    negative_zero.push(-0.0);
    check(negative_zero.median().has_value() &&
          std::signbit(*negative_zero.median()), "negative zero bit is preserved for odd middle");
}

void test_fixed_windows_and_last_range() {
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0, 5.0};

    const auto w3 = fixed_window_medians(values, 3);
    check(w3.size() == 3, "W=3 result count");
    check_optional(w3[0], 2.0, "W=3 first range");
    check_optional(w3[1], 3.0, "W=3 middle slide");
    check_optional(w3[2], 4.0, "W=3 last range");

    const auto w2 = fixed_window_medians(values, 2);
    check(w2.size() == 4, "W=2 result count");
    check_optional(w2[0], 1.5, "W=2 first");
    check_optional(w2[1], 2.5, "W=2 second");
    check_optional(w2[2], 3.5, "W=2 third");
    check_optional(w2[3], 4.5, "W=2 last");

    const auto w1 = fixed_window_medians(values, 1);
    check(w1.size() == values.size(), "W=1 result count");
    for (std::size_t i = 0; i < values.size(); ++i) {
        check_optional(w1[i], values[i], "W=1 exact value");
    }

    const auto w5 = fixed_window_medians(values, 5);
    check(w5.size() == 1, "W=N result count");
    check_optional(w5[0], 3.0, "W=N median");

    check(fixed_window_medians(values, 6).empty(), "window larger than input has no complete range");

    bool thrown = false;
    try {
        fixed_window_medians(values, 0);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    check(thrown, "complete W=0 has an explicit contract error");
}

void test_old_values_leave_and_chunked_batches() {
    const std::vector<double> values{
        1000.0, -1000.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0
    };
    const std::size_t window = 4;
    const auto complete = fixed_window_medians(values, window);

    for (std::size_t start = 0; start + window <= values.size(); ++start) {
        std::vector<double> range(values.begin() + static_cast<std::ptrdiff_t>(start),
                                  values.begin() + static_cast<std::ptrdiff_t>(start + window));
        const auto expected = median_of_range(range);
        check(complete[start].has_value() == expected.has_value(),
              "slide parity for old-value case");
        if (expected.has_value()) {
            check_optional(complete[start], *expected, "old-value removal exact window");
        }
    }

    RollingMedian one_by_one(window);
    for (double value : values) {
        one_by_one.push(value);
    }

    RollingMedian chunked(window);
    const std::size_t chunk_sizes[] = {1, 3, 2, 5, 1};
    std::size_t cursor = 0;
    std::size_t chunk_index = 0;
    while (cursor < values.size()) {
        std::size_t chunk = chunk_sizes[chunk_index++ % 5];
        chunk = std::min(chunk, values.size() - cursor);
        for (std::size_t i = 0; i < chunk; ++i) {
            chunked.push(values[cursor + i]);
        }
        cursor += chunk;
        if (cursor >= window) {
            const std::size_t output_index = cursor - window;
            check_optional(chunked.median(), *complete[output_index],
                           "continuous chunk boundary matches complete window");
        }
    }

    check(chunked.size() == window, "chunked tracker retains exactly W active values");
    chunked.reset();
    check(chunked.size() == 0 && !chunked.median().has_value(), "reset clears stream state");
}

void test_non_finite_determinism() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double neg_inf = -inf;

    check_optional(median_of_range(std::vector<double>{1.0, 2.0, 3.0, nan}),
                   2.5, "canonical NaN after finite values, even median");
    check_optional(median_of_range(std::vector<double>{nan, 1.0, 2.0}),
                   2.0, "canonical NaN moves to high order, odd median");
    check_optional(median_of_range(std::vector<double>{neg_inf, 0.0, inf}),
                   0.0, "signed infinities bracket zero");
    check(std::isnan(*median_of_range(std::vector<double>{neg_inf, inf})),
          "opposite infinities have IEEE mean NaN");

    const auto propagated = median_of_range(
        std::vector<double>{1.0, nan, 2.0}, NaNPolicy::PropagateNaN);
    check(propagated.has_value() && std::isnan(*propagated),
          "propagate policy returns deterministic NaN");

    const std::vector<double> sequence{nan, 1.0, 2.0, 3.0, 4.0};
    const auto canonical = fixed_window_medians(sequence, 3, NaNPolicy::CanonicalOrder);
    check(canonical.size() == 3, "non-finite sliding count");
    check_optional(canonical[0], 2.0, "NaN present in first canonical window");
    check_optional(canonical[1], 2.0, "NaN removed from second window");
    check_optional(canonical[2], 3.0, "NaN does not remain in last window");

    const auto propagate = fixed_window_medians(sequence, 3, NaNPolicy::PropagateNaN);
    check(propagate[0].has_value() && std::isnan(*propagate[0]), "propagate first NaN window");
    check_optional(propagate[1], 2.0, "propagate recovers after NaN leaves");
    check_optional(propagate[2], 3.0, "propagate last window clean");
}

void test_random_windows_match_independent_sort() {
    const std::vector<double> values = deterministic_sequence(5000, 0x51D1A7E);

    for (std::size_t window : {1U, 2U, 3U, 4U, 5U, 16U, 17U, 64U, 65U, 256U}) {
        for (NaNPolicy policy : {NaNPolicy::CanonicalOrder, NaNPolicy::PropagateNaN}) {
            const auto optimized = fixed_window_medians(values, window, policy);
            check(optimized.size() == values.size() - window + 1,
                  "random result count for W=" + std::to_string(window));

            for (std::size_t start = 0; start + window <= values.size(); ++start) {
                std::vector<double> range(values.begin() + static_cast<std::ptrdiff_t>(start),
                                          values.begin() + static_cast<std::ptrdiff_t>(start + window));
                const auto expected = median_of_range(range, policy);
                const auto actual = optimized[start];
                check(actual.has_value() == expected.has_value(), "random emptiness");
                if (expected.has_value()) {
                    check(almost_equal(*actual, *expected),
                          "random exact parity W=" + std::to_string(window) +
                              " start=" + std::to_string(start));
                }
            }

            RollingMedian tracker(window, policy);
            for (std::size_t i = 0; i < values.size(); ++i) {
                tracker.push(values[i]);
                const auto rolling = tracker.median();
                if (i + 1 >= window) {
                    const std::size_t complete_index = i - window + 1;
                    const auto expected = optimized[complete_index];
                    check(rolling.has_value() == expected.has_value(), "rolling/complete parity");
                    if (expected.has_value()) {
                        check(almost_equal(*rolling, *expected), "stream matches batch at position");
                    }
                } else {
                    const std::size_t prefix_start = 0;
                    const std::vector<double> prefix(
                        values.begin() + static_cast<std::ptrdiff_t>(prefix_start),
                        values.begin() + static_cast<std::ptrdiff_t>(i + 1));
                    const auto expected = median_of_range(prefix, policy);
                    check(rolling.has_value() && almost_equal(*rolling, *expected),
                          "warm-up prefix median");
                }
            }
        }
    }
}

void test_deterministic_repeat_and_memory_contract() {
    const std::vector<double> values = deterministic_sequence(3000, 987654321ULL);
    const auto first = fixed_window_medians(values, 129);
    const auto second = fixed_window_medians(values, 129);
    check(first.size() == second.size(), "repeat output length");

    for (std::size_t i = 0; i < first.size(); ++i) {
        check(first[i].has_value() == second[i].has_value(), "repeat presence");
        if (first[i].has_value()) {
            check(almost_equal(*first[i], *second[i]), "repeat deterministic value");
        }
    }

    FixedWindowScanner scanner(1024);
    const std::vector<double> window(values.begin(), values.begin() + 1024);
    scanner.initialize(window.data());
    check(scanner.ordered_buffer_bytes() == 1024 * sizeof(double),
          "scanner uses one contiguous W-double ordered buffer");
    check(scanner.memory_ratio() <= 1.2, "ordered buffer is within 1.2x window payload");
}

}  // namespace

int main() {
    test_basic_medians_and_zero_vs_empty();
    test_fixed_windows_and_last_range();
    test_old_values_leave_and_chunked_batches();
    test_non_finite_determinism();
    test_random_windows_match_independent_sort();
    test_deterministic_repeat_and_memory_contract();

    std::cout << "sliding median tests: " << checks << " checks, " << failures
              << " failures\n";
    return failures == 0 ? 0 : 1;
}
