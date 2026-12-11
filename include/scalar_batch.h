#ifndef SCALAR_BATCH_HPP
#define SCALAR_BATCH_HPP

#include <cstddef>
#include <cstdint>

namespace scalar_batch {

enum class CoefficientOrder : int {
    AscendingPower = 0,
    DescendingPower = 1
};

enum class Result : int {
    Ok = 0,
    InvalidArgument = 1
};

/* Status bits are the same values as scalar_batch_point_status in the C ABI. */
enum PointStatusBit : unsigned char {
    PointOk = 0,
    NonFinitePoint = 1u,
    NonFiniteCoefficient = 2u,
    NonFiniteResult = 4u
};

/*
 * Batch polynomial evaluation.  The function is stateless, allocates no
 * working memory, and only reads the coefficient and point buffers.
 */
Result evaluate_polynomial_f64(
    const double* coefficients,
    std::size_t coefficient_count,
    CoefficientOrder order,
    const double* points,
    std::size_t point_count,
    double* outputs,
    unsigned char* point_status = nullptr) noexcept;

/* Explicit even/odd coefficient segments for P(x) = E(x^2) + x O(x^2). */
Result evaluate_even_odd_f64(
    const double* even_coefficients,
    std::size_t even_count,
    const double* odd_coefficients,
    std::size_t odd_count,
    const double* points,
    std::size_t point_count,
    double* outputs,
    unsigned char* point_status = nullptr) noexcept;

const char* result_name(Result result) noexcept;

}  // namespace scalar_batch

#endif
