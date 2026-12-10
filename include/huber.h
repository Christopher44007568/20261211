#ifndef HUBER_ONE_H
#define HUBER_ONE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HUBER_ONE_ABI_VERSION 1
#define HUBER_ONE_MESSAGE_SIZE 256

enum HuberStatus {
    HUBER_OK = 0,
    HUBER_EMPTY_INPUT = 1,
    HUBER_INVALID_INPUT = 2,
    HUBER_NO_POSITIVE_WEIGHT = 3,
    HUBER_BAD_ARGUMENT = 4
};

enum HuberQuantileRule {
    HUBER_QUANTILE_BOUNDARY = 0,
    HUBER_QUANTILE_LOWER = 1
};

typedef struct HuberOptions {
    double tuning;
    double confidence;
    double tolerance;
    int32_t max_iterations;
    int32_t quantile_rule;
    int32_t reserved[4];
} HuberOptions;

typedef struct HuberResult {
    int32_t abi_version;
    int32_t status;
    int64_t input_count;
    int64_t positive_weight_count;
    int64_t unique_count;

    double total_weight;
    double location;
    double scale;
    double mad_scale;
    double fallback_scale;
    double objective_sum;
    double objective_mean;
    double robust_se;
    double confidence_level;
    double interval_low;
    double interval_high;
    double center_quantile;

    int32_t iterations;
    int32_t converged;
    int32_t zero_scale;
    int32_t used_fallback_scale;
    int32_t reserved[4];

    char message[HUBER_ONE_MESSAGE_SIZE];
} HuberResult;

void huber_options_default(HuberOptions *options);

/*
 * Fit one logical batch. weights may be NULL, which means every record has
 * weight one. All numeric arrays are read-only and remain owned by caller.
 */
int huber_fit(const double *values,
              const double *weights,
              int64_t count,
              const HuberOptions *options,
              HuberResult *result);

/*
 * Fit arbitrary shards as one weighted multiset. Each shard may have a NULL
 * weight pointer. Shard order does not affect the sorted canonical solution.
 */
int huber_fit_shards(const double *const *values,
                     const double *const *weights,
                     const int64_t *counts,
                     int32_t shard_count,
                     const HuberOptions *options,
                     HuberResult *result);

const char *huber_version(void);

#ifdef __cplusplus
}
#endif

#endif
