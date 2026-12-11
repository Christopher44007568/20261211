#ifndef SCALAR_BATCH_C_H
#define SCALAR_BATCH_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SCALAR_BATCH_API __declspec(dllexport)
#else
#define SCALAR_BATCH_API __attribute__((visibility("default")))
#endif

enum scalar_batch_coefficient_order {
    SCALAR_BATCH_ORDER_ASCENDING_POWER = 0,
    SCALAR_BATCH_ORDER_DESCENDING_POWER = 1
};

enum scalar_batch_result_code {
    SCALAR_BATCH_OK = 0,
    SCALAR_BATCH_INVALID_ARGUMENT = 1
};

/*
 * Per-point status bits.  A batch call still returns SCALAR_BATCH_OK when
 * non-finite values are present because each point is isolated.
 */
enum scalar_batch_point_status {
    SCALAR_BATCH_POINT_OK = 0,
    SCALAR_BATCH_POINT_NON_FINITE_POINT = 1u,
    SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT = 2u,
    SCALAR_BATCH_POINT_NON_FINITE_RESULT = 4u
};

/*
 * Evaluate one polynomial at many points.
 *
 * AscendingPower means coefficients[k] is the coefficient of x^k.
 * DescendingPower means coefficients[k] is the coefficient of x^(count-1-k).
 *
 * All input pointers are read-only.  outputs must be distinct from the input
 * arrays.  point_status may be NULL.  point_count == 0 is valid and writes
 * nothing.
 */
SCALAR_BATCH_API int scalar_batch_evaluate_f64(
    const double* coefficients,
    size_t coefficient_count,
    int coefficient_order,
    const double* points,
    size_t point_count,
    double* outputs,
    unsigned char* point_status);

/*
 * Evaluate P(x) = E(x^2) + x * O(x^2).
 *
 * even_coefficients[j] is the coefficient of x^(2j).
 * odd_coefficients[j] is the coefficient of x^(2j+1).
 * The two arrays retain separate identities and are never swapped.
 */
SCALAR_BATCH_API int scalar_batch_evaluate_even_odd_f64(
    const double* even_coefficients,
    size_t even_count,
    const double* odd_coefficients,
    size_t odd_count,
    const double* points,
    size_t point_count,
    double* outputs,
    unsigned char* point_status);

SCALAR_BATCH_API const char* scalar_batch_status_name(
    unsigned char point_status);

#ifdef __cplusplus
}
#endif

#endif
