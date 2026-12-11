#ifndef EL_C_API_H
#define EL_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EL_MESSAGE_SIZE 256

typedef struct ElOptionsC {
    double confidence;
    int32_t max_lambda_iterations;
    int32_t max_endpoint_iterations;
    double lambda_residual_tolerance;
    double endpoint_tolerance;
    int32_t flags;
    int32_t reserved;
} ElOptionsC;

typedef struct ElResultC {
    int32_t status;
    int32_t converged;
    int32_t degenerate;
    int32_t reserved;

    double confidence;
    double critical_value;
    double center;
    double lower;
    double upper;

    double lambda_lower;
    double lambda_upper;
    double statistic_lower;
    double statistic_upper;
    double residual_lower;
    double residual_upper;

    uint64_t input_count;
    uint64_t valid_count;
    uint64_t missing_count;
    uint64_t zero_weight_count;

    int32_t lambda_iterations_lower;
    int32_t lambda_iterations_upper;
    int32_t endpoint_iterations_lower;
    int32_t endpoint_iterations_upper;

    char message[EL_MESSAGE_SIZE];
} ElResultC;

void el_options_default(ElOptionsC* options);

/*
 * Estimate one weighted empirical-likelihood mean interval.
 * weights and observed may be NULL. observed[i] == 0 marks a missing record.
 * All input arrays are read-only and owned by the caller.
 */
int el_estimate_c(const double* values,
                  uint64_t count,
                  const double* weights,
                  const uint8_t* observed,
                  const ElOptionsC* options,
                  ElResultC* result);

const char* el_status_name_c(int status);
const char* el_version(void);

#ifdef __cplusplus
}
#endif

#endif
