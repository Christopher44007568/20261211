#include "scalar_batch.h"
#include "scalar_batch_c.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void report_failure(const char* file, int line, const std::string& expression) {
    ++g_failures;
    std::cerr << "CHECK FAILED " << file << ':' << line << " " << expression
              << '\n';
}

#define CHECK(condition)                                                      \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(condition)) {                                                   \
            report_failure(__FILE__, __LINE__, #condition);                   \
        }                                                                     \
    } while (0)

#define CHECK_CLOSE(actual, expected, tolerance)                              \
    do {                                                                      \
        ++g_checks;                                                           \
        const double actual_value_ = static_cast<double>(actual);             \
        const double expected_value_ = static_cast<double>(expected);         \
        if (!std::isfinite(actual_value_) ||                                  \
            std::fabs(actual_value_ - expected_value_) > (tolerance)) {       \
            report_failure(__FILE__, __LINE__,                                \
                           std::string(#actual " == ") + #expected +          \
                               " (difference=" +                               \
                               std::to_string(                                 \
                                   std::fabs(actual_value_ - expected_value_)) +\
                               ")");                                          \
        }                                                                     \
    } while (0)

bool bit_identical(double left, double right) {
    return std::memcmp(&left, &right, sizeof(double)) == 0;
}

double direct_ascending(const std::vector<double>& coefficients, double x) {
    double sum = 0.0;
    double power = 1.0;
    for (double coefficient : coefficients) {
        sum += coefficient * power;
        power *= x;
    }
    return sum;
}

double horner_ascending(const std::vector<double>& coefficients, double x) {
    double value = coefficients.back();
    for (std::size_t k = coefficients.size() - 1; k > 0; --k) {
        value = std::fma(value, x, coefficients[k - 1]);
    }
    return value;
}

std::vector<double> deterministic_points(std::size_t count, std::size_t seed) {
    std::vector<double> points(count);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ (seed * 0xbf58476d1ce4e5b9ULL);
    for (std::size_t i = 0; i < count; ++i) {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        const double unit = static_cast<double>(z >> 11) /
                            static_cast<double>(std::numeric_limits<std::uint64_t>::max() / 2048);
        points[i] = -1.0 + 2.0 * unit;
    }
    if (count >= 4) {
        points[0] = -1.0;
        points[1] = 0.0;
        points[2] = 1.0;
        points[3] = 0.5;
    }
    return points;
}

std::vector<double> deterministic_coefficients(std::size_t count, std::size_t seed) {
    std::vector<double> coefficients(count);
    for (std::size_t i = 0; i < count; ++i) {
        coefficients[i] =
            0.35 * std::sin(static_cast<double>(i + 1) * 1.731 +
                            static_cast<double>(seed) * 0.37);
    }
    return coefficients;
}

void test_known_values() {
    const std::vector<double> coefficients{1.0, -2.0, 3.0};
    const std::vector<double> points{-2.0, -1.0, 0.0, 0.5, 1.0, 2.0};
    const std::vector<double> expected{17.0, 6.0, 1.0, 0.75, 2.0, 9.0};
    std::vector<double> outputs(points.size(), 0.0);

    const auto result = scalar_batch::evaluate_polynomial_f64(
        coefficients.data(), coefficients.size(),
        scalar_batch::CoefficientOrder::AscendingPower, points.data(),
        points.size(), outputs.data());

    CHECK(result == scalar_batch::Result::Ok);
    for (std::size_t i = 0; i < points.size(); ++i) {
        CHECK_CLOSE(outputs[i], expected[i], 1e-12);
    }
}

void test_order_and_highest_degree() {
    const std::vector<double> ascending{0.0, 0.0, 0.0, 0.0, 0.0, 3.0};
    const std::vector<double> descending{3.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> points{0.0, 1.0, -1.0, 2.0, -2.0, 0.5};
    std::vector<double> ascending_outputs(points.size());
    std::vector<double> descending_outputs(points.size());

    CHECK(scalar_batch::evaluate_polynomial_f64(
              ascending.data(), ascending.size(),
              scalar_batch::CoefficientOrder::AscendingPower, points.data(),
              points.size(), ascending_outputs.data()) ==
          scalar_batch::Result::Ok);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              descending.data(), descending.size(),
              scalar_batch::CoefficientOrder::DescendingPower, points.data(),
              points.size(), descending_outputs.data()) ==
          scalar_batch::Result::Ok);

    const std::vector<double> expected{
        0.0, 3.0, -3.0, 96.0, -96.0, 3.0 / 32.0};
    for (std::size_t i = 0; i < points.size(); ++i) {
        CHECK_CLOSE(ascending_outputs[i], expected[i], 1e-12);
        CHECK_CLOSE(descending_outputs[i], expected[i], 1e-12);
        CHECK(bit_identical(ascending_outputs[i], descending_outputs[i]));
    }

    const auto coefficients = deterministic_coefficients(18, 59);
    std::vector<double> reversed(coefficients.rbegin(), coefficients.rend());
    const auto mixed_points = deterministic_points(37, 59);
    std::vector<double> left(mixed_points.size());
    std::vector<double> right(mixed_points.size());

    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              mixed_points.data(), mixed_points.size(), left.data()) ==
          scalar_batch::Result::Ok);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              reversed.data(), reversed.size(),
              scalar_batch::CoefficientOrder::DescendingPower,
              mixed_points.data(), mixed_points.size(), right.data()) ==
          scalar_batch::Result::Ok);

    for (std::size_t i = 0; i < mixed_points.size(); ++i) {
        CHECK(bit_identical(left[i], right[i]));
        CHECK_CLOSE(left[i], horner_ascending(coefficients, mixed_points[i]),
                    1e-12);
    }
}

void test_even_odd_identity() {
    const std::vector<double> even{2.0, 3.0};
    const std::vector<double> odd{4.0, 5.0};
    const std::vector<double> points{0.0, 1.0, 2.0, -2.0};
    const std::vector<double> expected{2.0, 14.0, 62.0, -34.0};
    std::vector<double> outputs(points.size());

    CHECK(scalar_batch::evaluate_even_odd_f64(
              even.data(), even.size(), odd.data(), odd.size(), points.data(),
              points.size(), outputs.data()) == scalar_batch::Result::Ok);
    for (std::size_t i = 0; i < points.size(); ++i) {
        CHECK_CLOSE(outputs[i], expected[i], 1e-12);
    }

    std::vector<double> swapped(points.size());
    CHECK(scalar_batch::evaluate_even_odd_f64(
              odd.data(), odd.size(), even.data(), even.size(), points.data(),
              points.size(), swapped.data()) == scalar_batch::Result::Ok);
    CHECK_CLOSE(swapped[2], 52.0, 1e-12);
    CHECK(swapped[2] != outputs[2]);

    for (std::size_t degree = 0; degree <= 18; ++degree) {
        const std::size_t even_count = degree / 2 + 1;
        const std::size_t odd_count = (degree + 1) / 2;
        std::vector<double> even_segments(even_count);
        std::vector<double> odd_segments(odd_count);
        for (std::size_t j = 0; j < even_count; ++j) {
            even_segments[j] = 0.2 * std::sin(
                1.7 + 2.3 * static_cast<double>(j) +
                static_cast<double>(degree));
        }
        for (std::size_t j = 0; j < odd_count; ++j) {
            odd_segments[j] = 0.2 * std::cos(
                1.3 + 1.9 * static_cast<double>(j) +
                static_cast<double>(degree));
        }

        std::vector<double> interleaved(degree + 1, 0.0);
        for (std::size_t j = 0; j < even_count; ++j) {
            interleaved[2 * j] = even_segments[j];
        }
        for (std::size_t j = 0; j < odd_count; ++j) {
            interleaved[2 * j + 1] = odd_segments[j];
        }

        const auto tail_points = deterministic_points(
            (degree % 7) + 1, degree + 100);
        std::vector<double> segmented(tail_points.size());
        std::vector<double> ordered(tail_points.size());

        CHECK(scalar_batch::evaluate_even_odd_f64(
                  even_segments.data(), even_segments.size(),
                  odd_segments.data(), odd_segments.size(),
                  tail_points.data(), tail_points.size(), segmented.data()) ==
              scalar_batch::Result::Ok);
        CHECK(scalar_batch::evaluate_polynomial_f64(
                  interleaved.data(), interleaved.size(),
                  scalar_batch::CoefficientOrder::AscendingPower,
                  tail_points.data(), tail_points.size(), ordered.data()) ==
              scalar_batch::Result::Ok);

        for (std::size_t i = 0; i < tail_points.size(); ++i) {
            CHECK(bit_identical(segmented[i], ordered[i]));
            CHECK_CLOSE(segmented[i], direct_ascending(interleaved, tail_points[i]),
                        1e-10);
        }
    }
}

void test_empty_degrees_and_tail_lengths() {
    const std::vector<std::size_t> tail_lengths{
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17,
        31, 32, 33, 63, 64, 65, 127, 128, 129};

    for (std::size_t degree = 0; degree <= 24; ++degree) {
        const auto coefficients = deterministic_coefficients(degree + 1, degree);
        const std::vector<double> reversed(coefficients.rbegin(),
                                            coefficients.rend());

        for (std::size_t count : tail_lengths) {
            const auto points = deterministic_points(count, degree * 1000 + count);
            std::vector<double> outputs(count, -12345.0);
            std::vector<double> reverse_outputs(count, -12345.0);

            CHECK(scalar_batch::evaluate_polynomial_f64(
                      coefficients.data(), coefficients.size(),
                      scalar_batch::CoefficientOrder::AscendingPower,
                      points.data(), count, outputs.data()) ==
                  scalar_batch::Result::Ok);
            CHECK(scalar_batch::evaluate_polynomial_f64(
                      reversed.data(), reversed.size(),
                      scalar_batch::CoefficientOrder::DescendingPower,
                      points.data(), count, reverse_outputs.data()) ==
                  scalar_batch::Result::Ok);

            for (std::size_t i = 0; i < count; ++i) {
                const double expected =
                    direct_ascending(coefficients, points[i]);
                CHECK_CLOSE(outputs[i], expected, 1e-10);
                CHECK_CLOSE(reverse_outputs[i], expected, 1e-10);
                CHECK(bit_identical(outputs[i], reverse_outputs[i]));
            }
        }
    }

    const std::vector<double> points{1.0, 2.0, 3.0};
    std::vector<double> zero_outputs(points.size(), -1.0);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              nullptr, 0, scalar_batch::CoefficientOrder::AscendingPower,
              points.data(), points.size(), zero_outputs.data()) ==
          scalar_batch::Result::Ok);
    for (double value : zero_outputs) {
        CHECK(value == 0.0);
    }

    CHECK(scalar_batch::evaluate_polynomial_f64(
              nullptr, 0,
              scalar_batch::CoefficientOrder::AscendingPower, nullptr, 0,
              nullptr) == scalar_batch::Result::Ok);
}

void test_repeated_calls_and_read_only_buffer() {
    const auto coefficients = deterministic_coefficients(13, 777);
    const auto points = deterministic_points(137, 777);
    std::vector<double> first(points.size());
    std::vector<double> repeated(points.size());
    std::vector<double> coefficient_before = coefficients;

    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower, points.data(),
              points.size(), first.data()) == scalar_batch::Result::Ok);

    for (int call = 0; call < 100; ++call) {
        CHECK(scalar_batch::evaluate_polynomial_f64(
                  coefficients.data(), coefficients.size(),
                  scalar_batch::CoefficientOrder::AscendingPower, points.data(),
                  points.size(), repeated.data()) == scalar_batch::Result::Ok);
        CHECK(std::memcmp(first.data(), repeated.data(),
                          first.size() * sizeof(double)) == 0);
    }
    CHECK(std::memcmp(coefficients.data(), coefficient_before.data(),
                       coefficients.size() * sizeof(double)) == 0);

    const std::vector<double> different{2.5, -1.25, 0.75};
    const std::vector<double> different_points{0.25, -0.5, 1.5};
    std::vector<double> overwritten(points.size(), 999.0);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              different.data(), different.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              different_points.data(), different_points.size(),
              overwritten.data()) == scalar_batch::Result::Ok);
    for (std::size_t i = 0; i < different_points.size(); ++i) {
        CHECK_CLOSE(overwritten[i],
                    direct_ascending(different, different_points[i]), 1e-12);
    }
    CHECK(std::memcmp(coefficients.data(), coefficient_before.data(),
                       coefficients.size() * sizeof(double)) == 0);
}

void test_non_finite_values() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> coefficients{1.0, 2.0, 3.0};
    const std::vector<double> points{nan, inf, -inf, 0.0, 1.0, -1.0};
    std::vector<double> outputs(points.size());
    std::vector<unsigned char> status(points.size(), 0xff);

    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower, points.data(),
              points.size(), outputs.data(), status.data()) ==
          scalar_batch::Result::Ok);

    CHECK(std::isnan(outputs[0]));
    CHECK((status[0] & scalar_batch::NonFinitePoint) != 0);
    CHECK(std::isinf(outputs[1]) && outputs[1] > 0.0);
    CHECK((status[1] & scalar_batch::NonFinitePoint) != 0);
    CHECK((status[1] & scalar_batch::NonFiniteResult) != 0);
    CHECK(std::isinf(outputs[2]) && outputs[2] > 0.0);
    CHECK(outputs[3] == 1.0);
    CHECK(outputs[4] == 6.0);
    CHECK(outputs[5] == 2.0);

    const std::vector<double> trailing_zero_ascending{1.0, 2.0, 3.0, 0.0};
    const std::vector<double> trailing_zero_descending{0.0, 3.0, 2.0, 1.0};
    const std::vector<double> infinite_points{inf, -inf};
    std::vector<double> asc_outputs(2);
    std::vector<double> desc_outputs(2);

    CHECK(scalar_batch::evaluate_polynomial_f64(
              trailing_zero_ascending.data(),
              trailing_zero_ascending.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              infinite_points.data(), infinite_points.size(),
              asc_outputs.data()) == scalar_batch::Result::Ok);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              trailing_zero_descending.data(),
              trailing_zero_descending.size(),
              scalar_batch::CoefficientOrder::DescendingPower,
              infinite_points.data(), infinite_points.size(),
              desc_outputs.data()) == scalar_batch::Result::Ok);
    for (double value : asc_outputs) {
        CHECK(std::isinf(value) && value > 0.0);
    }
    for (double value : desc_outputs) {
        CHECK(std::isinf(value) && value > 0.0);
    }

    const std::vector<double> nan_coefficients{1.0, nan, 3.0};
    const std::vector<double> finite_points{0.0, 1.0};
    std::vector<double> nan_outputs(2);
    std::vector<unsigned char> nan_status(2);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              nan_coefficients.data(), nan_coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              finite_points.data(), finite_points.size(), nan_outputs.data(),
              nan_status.data()) == scalar_batch::Result::Ok);
    CHECK(std::isnan(nan_outputs[0]));
    CHECK(std::isnan(nan_outputs[1]));
    for (unsigned char flag : nan_status) {
        CHECK((flag & scalar_batch::NonFiniteCoefficient) != 0);
    }

    const std::vector<double> infinite_coefficients{1.0, inf, 3.0};
    std::vector<double> first(2);
    std::vector<double> second(2);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              infinite_coefficients.data(), infinite_coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              finite_points.data(), finite_points.size(), first.data()) ==
          scalar_batch::Result::Ok);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              infinite_coefficients.data(), infinite_coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower,
              finite_points.data(), finite_points.size(), second.data()) ==
          scalar_batch::Result::Ok);
    CHECK(std::memcmp(first.data(), second.data(),
                      2 * sizeof(double)) == 0);
}

void test_invalid_arguments_and_c_abi() {
    const std::vector<double> coefficients{1.0, 2.0};
    const std::vector<double> points{1.0};
    double output = 0.0;

    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower, points.data(),
              points.size(), nullptr) == scalar_batch::Result::InvalidArgument);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              nullptr, coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower, points.data(),
              points.size(), &output) == scalar_batch::Result::InvalidArgument);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              scalar_batch::CoefficientOrder::AscendingPower, nullptr,
              points.size(), &output) == scalar_batch::Result::InvalidArgument);
    CHECK(scalar_batch::evaluate_polynomial_f64(
              coefficients.data(), coefficients.size(),
              static_cast<scalar_batch::CoefficientOrder>(99), points.data(),
              points.size(), &output) == scalar_batch::Result::InvalidArgument);
    CHECK(scalar_batch::evaluate_even_odd_f64(
              nullptr, 1, coefficients.data(), 1, points.data(), points.size(),
              &output) == scalar_batch::Result::InvalidArgument);
    CHECK(scalar_batch::evaluate_even_odd_f64(
              coefficients.data(), 1, coefficients.data(), 1, nullptr,
              points.size(), &output) == scalar_batch::Result::InvalidArgument);

    unsigned char status = 0;
    const int rc = scalar_batch_evaluate_f64(
        coefficients.data(), coefficients.size(),
        SCALAR_BATCH_ORDER_DESCENDING_POWER, points.data(), points.size(),
        &output, &status);
    CHECK(rc == SCALAR_BATCH_OK);
    // Descending [2, 1] is 2*x + 1 at x=1.
    CHECK_CLOSE(output, 3.0, 1e-12);
    CHECK(status == SCALAR_BATCH_POINT_OK);
    CHECK(std::string(scalar_batch_status_name(status)) == "ok");

    const std::vector<double> even{2.0};
    const std::vector<double> odd{4.0, 5.0};
    const std::vector<double> even_odd_points{2.0};
    double even_odd_output = 0.0;
    CHECK(scalar_batch_evaluate_even_odd_f64(
              even.data(), even.size(), odd.data(), odd.size(),
              even_odd_points.data(), even_odd_points.size(),
              &even_odd_output, nullptr) == SCALAR_BATCH_OK);
    // P(x) = 2 + 4x + 5x^3 at x=2 = 2 + 8 + 40 = 50.
    CHECK_CLOSE(even_odd_output, 50.0, 1e-12);

    CHECK(scalar_batch_evaluate_f64(coefficients.data(), coefficients.size(),
                                    99, points.data(), points.size(), &output,
                                    nullptr) == SCALAR_BATCH_INVALID_ARGUMENT);
}

}  // namespace

int main() {
    test_known_values();
    test_order_and_highest_degree();
    test_even_odd_identity();
    test_empty_degrees_and_tail_lengths();
    test_repeated_calls_and_read_only_buffer();
    test_non_finite_values();
    test_invalid_arguments_and_c_abi();

    std::cout << "scalar_batch tests: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
