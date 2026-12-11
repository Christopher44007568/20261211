#include "scalar_batch_c.h"

#include "scalar_batch.h"

extern "C" int scalar_batch_evaluate_f64(
    const double* coefficients,
    size_t coefficient_count,
    int coefficient_order,
    const double* points,
    size_t point_count,
    double* outputs,
    unsigned char* point_status) {
    if (coefficient_order != SCALAR_BATCH_ORDER_ASCENDING_POWER &&
        coefficient_order != SCALAR_BATCH_ORDER_DESCENDING_POWER) {
        return SCALAR_BATCH_INVALID_ARGUMENT;
    }

    const scalar_batch::CoefficientOrder order =
        coefficient_order == SCALAR_BATCH_ORDER_ASCENDING_POWER
            ? scalar_batch::CoefficientOrder::AscendingPower
            : scalar_batch::CoefficientOrder::DescendingPower;

    const scalar_batch::Result result = scalar_batch::evaluate_polynomial_f64(
        coefficients, coefficient_count, order, points, point_count, outputs,
        point_status);
    return result == scalar_batch::Result::Ok ? SCALAR_BATCH_OK
                                               : SCALAR_BATCH_INVALID_ARGUMENT;
}

extern "C" int scalar_batch_evaluate_even_odd_f64(
    const double* even_coefficients,
    size_t even_count,
    const double* odd_coefficients,
    size_t odd_count,
    const double* points,
    size_t point_count,
    double* outputs,
    unsigned char* point_status) {
    const scalar_batch::Result result =
        scalar_batch::evaluate_even_odd_f64(
            even_coefficients, even_count, odd_coefficients, odd_count, points,
            point_count, outputs, point_status);
    return result == scalar_batch::Result::Ok ? SCALAR_BATCH_OK
                                               : SCALAR_BATCH_INVALID_ARGUMENT;
}

extern "C" const char* scalar_batch_status_name(
    unsigned char point_status) {
    if (point_status == SCALAR_BATCH_POINT_OK) {
        return "ok";
    }
    if (point_status ==
        static_cast<unsigned char>(SCALAR_BATCH_POINT_NON_FINITE_POINT |
                                   SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT |
                                   SCALAR_BATCH_POINT_NON_FINITE_RESULT)) {
        return "non_finite_input_and_result";
    }
    if (point_status == SCALAR_BATCH_POINT_NON_FINITE_POINT) {
        return "non_finite_point";
    }
    if (point_status == SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT) {
        return "non_finite_coefficient";
    }
    if (point_status == SCALAR_BATCH_POINT_NON_FINITE_RESULT) {
        return "non_finite_result";
    }
    if ((point_status & SCALAR_BATCH_POINT_NON_FINITE_POINT) != 0 &&
        (point_status & SCALAR_BATCH_POINT_NON_FINITE_RESULT) != 0) {
        return "non_finite_point_result";
    }
    if ((point_status & SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT) != 0 &&
        (point_status & SCALAR_BATCH_POINT_NON_FINITE_RESULT) != 0) {
        return "non_finite_coefficient_result";
    }
    if ((point_status & SCALAR_BATCH_POINT_NON_FINITE_POINT) != 0 &&
        (point_status & SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT) != 0) {
        return "non_finite_input";
    }
    return "non_finite";
}
