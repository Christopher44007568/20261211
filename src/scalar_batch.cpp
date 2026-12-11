#include "scalar_batch.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace scalar_batch {
namespace {

constexpr unsigned char kNonFinitePoint =
    static_cast<unsigned char>(NonFinitePoint);
constexpr unsigned char kNonFiniteCoefficient =
    static_cast<unsigned char>(NonFiniteCoefficient);
constexpr unsigned char kNonFiniteResult =
    static_cast<unsigned char>(NonFiniteResult);

bool values_are_finite(const double* values, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

void classify_coefficients(const double* coefficients,
                           std::size_t count,
                           bool& contains_nan,
                           bool& contains_infinite) noexcept {
    contains_nan = false;
    contains_infinite = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(coefficients[i])) {
            contains_nan = true;
        } else if (std::isinf(coefficients[i])) {
            contains_infinite = true;
        }
    }
}

/*
 * One coefficient stage of Horner's method.  The outer coefficient order is
 * handled by the caller; this loop is over independent evaluation points and
 * is the vectorization-friendly part of the batch kernel.
 */
void horner_stage(double* __restrict outputs,
                  const double* __restrict points,
                  std::size_t point_count,
                  double coefficient) noexcept {
#if defined(__GNUC__)
#pragma GCC ivdep
#endif
    for (std::size_t i = 0; i < point_count; ++i) {
        outputs[i] = std::fma(outputs[i], points[i], coefficient);
    }
}

void evaluate_ascending_finite(const double* coefficients,
                               std::size_t coefficient_count,
                               const double* points,
                               std::size_t point_count,
                               double* outputs) noexcept {
    // Ascending storage is c0, c1, ..., c_d.  Horner starts at c_d and walks
    // down to c0, so the highest-degree term is always included.
    const double highest = coefficients[coefficient_count - 1];
    for (std::size_t i = 0; i < point_count; ++i) {
        outputs[i] = highest;
    }

    for (std::size_t k = coefficient_count - 1; k > 0; --k) {
        horner_stage(outputs, points, point_count, coefficients[k - 1]);
    }
}

void evaluate_descending_finite(const double* coefficients,
                                std::size_t coefficient_count,
                                const double* points,
                                std::size_t point_count,
                                double* outputs) noexcept {
    // Descending storage is c_d, c_{d-1}, ..., c0.  The first buffer element
    // is therefore the highest-degree coefficient.
    const double highest = coefficients[0];
    for (std::size_t i = 0; i < point_count; ++i) {
        outputs[i] = highest;
    }

    for (std::size_t k = 1; k < coefficient_count; ++k) {
        horner_stage(outputs, points, point_count, coefficients[k]);
    }
}

template <typename CoefficientAt>
void evaluate_logical_finite(double* outputs,
                             const double* points,
                             std::size_t point_count,
                             std::size_t degree,
                             CoefficientAt coefficient_at) noexcept {
    for (std::size_t i = 0; i < point_count; ++i) {
        outputs[i] = coefficient_at(degree);
    }

    for (std::size_t exponent = degree; exponent > 0; --exponent) {
        horner_stage(outputs, points, point_count,
                     coefficient_at(exponent - 1));
    }
}

struct OrderedCoefficientsView {
    const double* data;
    std::size_t count;
    CoefficientOrder order;

    double at_exponent(std::size_t exponent) const noexcept {
        if (order == CoefficientOrder::AscendingPower) {
            return data[exponent];
        }
        return data[count - 1 - exponent];
    }
};

template <typename CoefficientAt>
unsigned char evaluate_non_finite_point(
    double point,
    std::size_t degree,
    CoefficientAt coefficient_at,
    bool coefficient_contains_nan,
    bool coefficient_contains_infinite,
    double& result) noexcept {
    unsigned char flags = PointOk;
    if (!std::isfinite(point)) {
        flags = static_cast<unsigned char>(flags | kNonFinitePoint);
    }
    if (coefficient_contains_nan || coefficient_contains_infinite) {
        flags = static_cast<unsigned char>(flags | kNonFiniteCoefficient);
    }

    if (std::isnan(point)) {
        result = std::numeric_limits<double>::quiet_NaN();
        return flags;
    }

    // Avoid the spurious 0 * infinity NaN that a naive Horner recurrence can
    // produce when a trailing stored coefficient is zero and x is infinite.
    // The limit is determined by the highest nonzero coefficient in exponent
    // order, including its sign and the parity of its power.
    if (std::isinf(point) && !coefficient_contains_nan &&
        !coefficient_contains_infinite) {
        std::size_t leading_exponent = 0;
        double leading_coefficient = 0.0;
        bool found = false;

        for (std::size_t exponent = 0; exponent <= degree; ++exponent) {
            const double coefficient = coefficient_at(exponent);
            if (coefficient != 0.0) {
                leading_exponent = exponent;
                leading_coefficient = coefficient;
                found = true;
            }
        }

        if (!found) {
            result = 0.0;
        } else {
            bool negative = std::signbit(leading_coefficient);
            if (point < 0.0 && (leading_exponent & 1U) != 0) {
                negative = !negative;
            }
            result = negative
                         ? -std::numeric_limits<double>::infinity()
                         : std::numeric_limits<double>::infinity();
            flags = static_cast<unsigned char>(flags | kNonFiniteResult);
        }
        return flags;
    }

    double value = coefficient_at(degree);
    for (std::size_t exponent = degree; exponent > 0; --exponent) {
        value = std::fma(value, point, coefficient_at(exponent - 1));
    }
    result = value;

    if (!std::isfinite(result)) {
        flags = static_cast<unsigned char>(flags | kNonFiniteResult);
    }
    return flags;
}

void mark_non_finite_results(const double* outputs,
                             std::size_t point_count,
                             unsigned char* point_status) noexcept {
    if (point_status == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < point_count; ++i) {
        if (!std::isfinite(outputs[i])) {
            point_status[i] =
                static_cast<unsigned char>(point_status[i] | kNonFiniteResult);
        }
    }
}

}  // namespace

const char* result_name(Result result) noexcept {
    switch (result) {
        case Result::Ok:
            return "ok";
        case Result::InvalidArgument:
            return "invalid_argument";
    }
    return "unknown";
}

Result evaluate_polynomial_f64(const double* coefficients,
                               std::size_t coefficient_count,
                               CoefficientOrder order,
                               const double* points,
                               std::size_t point_count,
                               double* outputs,
                               unsigned char* point_status) noexcept {
    if (point_count == 0) {
        return Result::Ok;
    }
    if (outputs == nullptr || points == nullptr) {
        return Result::InvalidArgument;
    }
    if (point_status != nullptr) {
        std::memset(point_status, 0, point_count);
    }

    if (coefficient_count == 0) {
        for (std::size_t i = 0; i < point_count; ++i) {
            outputs[i] = 0.0;
        }
        return Result::Ok;
    }
    if (coefficients == nullptr) {
        return Result::InvalidArgument;
    }
    if (order != CoefficientOrder::AscendingPower &&
        order != CoefficientOrder::DescendingPower) {
        return Result::InvalidArgument;
    }

    const bool coefficients_finite =
        values_are_finite(coefficients, coefficient_count);
    const bool points_finite = values_are_finite(points, point_count);

    if (coefficients_finite && points_finite) {
        if (order == CoefficientOrder::AscendingPower) {
            evaluate_ascending_finite(coefficients, coefficient_count, points,
                                      point_count, outputs);
        } else {
            evaluate_descending_finite(coefficients, coefficient_count, points,
                                       point_count, outputs);
        }
        mark_non_finite_results(outputs, point_count, point_status);
        return Result::Ok;
    }

    bool coefficient_contains_nan = false;
    bool coefficient_contains_infinite = false;
    classify_coefficients(coefficients, coefficient_count,
                         coefficient_contains_nan,
                         coefficient_contains_infinite);

    const OrderedCoefficientsView view{coefficients, coefficient_count, order};
    const std::size_t degree = coefficient_count - 1;

    for (std::size_t i = 0; i < point_count; ++i) {
        double value = 0.0;
        const unsigned char flags = evaluate_non_finite_point(
            points[i], degree,
            [&view](std::size_t exponent) {
                return view.at_exponent(exponent);
            },
            coefficient_contains_nan, coefficient_contains_infinite, value);
        outputs[i] = value;
        if (point_status != nullptr) {
            point_status[i] = flags;
        }
    }

    return Result::Ok;
}

Result evaluate_even_odd_f64(const double* even_coefficients,
                              std::size_t even_count,
                              const double* odd_coefficients,
                              std::size_t odd_count,
                              const double* points,
                              std::size_t point_count,
                              double* outputs,
                              unsigned char* point_status) noexcept {
    if (point_count == 0) {
        return Result::Ok;
    }
    if (outputs == nullptr || points == nullptr) {
        return Result::InvalidArgument;
    }
    if (point_status != nullptr) {
        std::memset(point_status, 0, point_count);
    }

    if (even_count == 0 && odd_count == 0) {
        for (std::size_t i = 0; i < point_count; ++i) {
            outputs[i] = 0.0;
        }
        return Result::Ok;
    }
    if ((even_count > 0 && even_coefficients == nullptr) ||
        (odd_count > 0 && odd_coefficients == nullptr)) {
        return Result::InvalidArgument;
    }

    std::size_t even_degree = 0;
    std::size_t odd_degree = 0;
    bool count_overflow = false;
    if (even_count > 0) {
        const std::size_t even_exponent_count = even_count - 1;
        count_overflow |= __builtin_mul_overflow(
            std::size_t{2}, even_exponent_count, &even_degree);
    }
    if (odd_count > 0) {
        std::size_t twice_odd_count = 0;
        count_overflow |= __builtin_mul_overflow(
            std::size_t{2}, odd_count, &twice_odd_count);
        count_overflow |= __builtin_sub_overflow(
            twice_odd_count, std::size_t{1}, &odd_degree);
    }
    if (count_overflow) {
        return Result::InvalidArgument;
    }

    std::size_t degree = 0;
    if (even_count > 0) {
        degree = even_degree;
    }
    if (odd_count > 0) {
        if (odd_count == 0 || odd_degree > degree) {
            degree = odd_degree;
        }
    }

    auto coefficient_at_exponent = [&](std::size_t exponent) -> double {
        if ((exponent & 1U) == 0) {
            const std::size_t index = exponent / 2;
            return index < even_count ? even_coefficients[index] : 0.0;
        }
        const std::size_t index = exponent / 2;
        return index < odd_count ? odd_coefficients[index] : 0.0;
    };

    const bool even_finite =
        even_count == 0 || values_are_finite(even_coefficients, even_count);
    const bool odd_finite =
        odd_count == 0 || values_are_finite(odd_coefficients, odd_count);
    const bool points_finite = values_are_finite(points, point_count);

    if (even_finite && odd_finite && points_finite) {
        evaluate_logical_finite(outputs, points, point_count, degree,
                                coefficient_at_exponent);
        mark_non_finite_results(outputs, point_count, point_status);
        return Result::Ok;
    }

    bool even_nan = false;
    bool even_infinite = false;
    bool odd_nan = false;
    bool odd_infinite = false;
    if (even_count > 0) {
        classify_coefficients(even_coefficients, even_count, even_nan,
                              even_infinite);
    }
    if (odd_count > 0) {
        classify_coefficients(odd_coefficients, odd_count, odd_nan,
                              odd_infinite);
    }
    const bool coefficient_contains_nan = even_nan || odd_nan;
    const bool coefficient_contains_infinite =
        even_infinite || odd_infinite;

    for (std::size_t i = 0; i < point_count; ++i) {
        double value = 0.0;
        const unsigned char flags = evaluate_non_finite_point(
            points[i], degree, coefficient_at_exponent,
            coefficient_contains_nan, coefficient_contains_infinite, value);
        outputs[i] = value;
        if (point_status != nullptr) {
            point_status[i] = flags;
        }
    }

    return Result::Ok;
}

}  // namespace scalar_batch
