#include "huber.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr long double kMADConsistency = 1.482602218505602L;
constexpr long double kPi = 3.141592653589793238462643383279502884L;

struct Point {
    long double value;
    long double weight;
    long double weight_square;
};

struct WeightedValue {
    long double value;
    long double weight;
};

void set_message(HuberResult *result, const char *message) {
    if (result == nullptr) {
        return;
    }
    std::strncpy(result->message, message, HUBER_ONE_MESSAGE_SIZE - 1);
    result->message[HUBER_ONE_MESSAGE_SIZE - 1] = '\0';
}

long double acklam_normal_quantile(long double probability) {
    // Peter Acklam's inverse normal CDF approximation. The coefficients are
    // accurate far beyond the tolerance needed for a 95% interval.
    constexpr long double a1 = -3.969683028665376e+01L;
    constexpr long double a2 = 2.209460984245205e+02L;
    constexpr long double a3 = -2.759285104469687e+02L;
    constexpr long double a4 = 1.383577518672690e+02L;
    constexpr long double a5 = -3.066479806614716e+01L;
    constexpr long double a6 = 2.506628277459239e+00L;
    constexpr long double b1 = -5.447609879822406e+01L;
    constexpr long double b2 = 1.615858368580409e+02L;
    constexpr long double b3 = -1.556989798598866e+02L;
    constexpr long double b4 = 6.680131188771972e+01L;
    constexpr long double b5 = -1.328068155288572e+01L;
    constexpr long double c1 = -7.784894002430293e-03L;
    constexpr long double c2 = -3.223964580411365e-01L;
    constexpr long double c3 = -2.400758277161838e+00L;
    constexpr long double c4 = -2.549732539343734e+00L;
    constexpr long double c5 = 4.374664141464968e+00L;
    constexpr long double c6 = 2.938163982698783e+00L;
    constexpr long double d1 = 7.784695709041462e-03L;
    constexpr long double d2 = 3.224671290700398e-01L;
    constexpr long double d3 = 2.445134137142996e+00L;
    constexpr long double d4 = 3.754408661907416e+00L;
    constexpr long double d5 = 1.0L;

    const long double p_low = 0.02425L;
    const long double p_high = 1.0L - p_low;

    if (probability < p_low) {
        const long double q = sqrtl(-2.0L * logl(probability));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + d5 * q + 1.0L);
    }
    if (probability <= p_high) {
        const long double q = probability - 0.5L;
        const long double r = q * q;
        const long double numerator =
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q;
        const long double denominator =
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0L);
        return numerator / denominator;
    }

    const long double q = sqrtl(-2.0L * logl(1.0L - probability));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + d5 * q + 1.0L);
}

long double normal_cdf(long double z) {
    return 0.5L * (1.0L + erfl(z / sqrtl(2.0L)));
}

long double normal_quantile(long double probability) {
    long double z = acklam_normal_quantile(probability);
    for (int iteration = 0; iteration < 12; ++iteration) {
        const long double cdf = normal_cdf(z);
        const long double pdf =
            expl(-z * z / 2.0L) / sqrtl(2.0L * kPi);
        const long double step = (cdf - probability) / pdf;
        z -= step;
        if (fabsl(step) <= 1.0e-18L * std::max(1.0L, fabsl(z))) {
            break;
        }
    }
    return z;
}

long double weighted_median(std::vector<WeightedValue> values,
                            long double total_weight,
                            int32_t rule) {
    std::sort(values.begin(), values.end(),
              [](const WeightedValue &a, const WeightedValue &b) {
                  return a.value < b.value;
              });

    const long double half = total_weight / 2.0L;
    long double cumulative = 0.0L;
    size_t chosen = values.size() - 1;

    for (size_t i = 0; i < values.size(); ++i) {
        cumulative += values[i].weight;
        if (cumulative >= half) {
            chosen = i;
            break;
        }
    }

    if (rule == HUBER_QUANTILE_BOUNDARY && chosen + 1 < values.size()) {
        const long double tolerance =
            1.0e-15L * std::max({1.0L, fabsl(total_weight), fabsl(half),
                                 fabsl(cumulative)});
        if (fabsl(cumulative - half) <= tolerance) {
            return values[chosen].value +
                   (values[chosen + 1].value - values[chosen].value) / 2.0L;
        }
    }
    return values[chosen].value;
}

int fit_ranges(const double *const *values,
               const double *const *weights,
               const int64_t *counts,
               int32_t shard_count,
               const HuberOptions &options,
               HuberResult *result) {
    if (result == nullptr || values == nullptr || counts == nullptr ||
        shard_count <= 0) {
        return HUBER_BAD_ARGUMENT;
    }

    std::memset(result, 0, sizeof(*result));
    result->abi_version = HUBER_ONE_ABI_VERSION;
    result->confidence_level = options.confidence;

    std::vector<Point> points;
    int64_t input_count = 0;
    int64_t positive_weight_count = 0;

    for (int32_t shard = 0; shard < shard_count; ++shard) {
        const int64_t count = counts[shard];
        if (count < 0 || values[shard] == nullptr) {
            result->status = HUBER_BAD_ARGUMENT;
            set_message(result, "invalid shard pointer or count");
            return HUBER_BAD_ARGUMENT;
        }
        if (count == 0) {
            continue;
        }

        const double *shard_values = values[shard];
        const double *shard_weights = weights == nullptr ? nullptr : weights[shard];

        for (int64_t i = 0; i < count; ++i) {
            const double raw_value = shard_values[i];
            if (!std::isfinite(raw_value)) {
                result->status = HUBER_INVALID_INPUT;
                std::snprintf(result->message, HUBER_ONE_MESSAGE_SIZE,
                              "non-finite value at shard %d index %lld",
                              static_cast<int>(shard),
                              static_cast<long long>(i));
                return HUBER_INVALID_INPUT;
            }

            long double weight = 1.0L;
            if (shard_weights != nullptr) {
                const double raw_weight = shard_weights[i];
                if (!std::isfinite(raw_weight) || raw_weight < 0.0) {
                    result->status = HUBER_INVALID_INPUT;
                    std::snprintf(result->message, HUBER_ONE_MESSAGE_SIZE,
                                  "invalid weight at shard %d index %lld",
                                  static_cast<int>(shard),
                                  static_cast<long long>(i));
                    return HUBER_INVALID_INPUT;
                }
                weight = static_cast<long double>(raw_weight);
            }

            ++input_count;
            if (weight == 0.0L) {
                continue;
            }
            ++positive_weight_count;
            points.push_back({static_cast<long double>(raw_value), weight,
                              weight * weight});
        }
    }

    result->input_count = input_count;
    result->positive_weight_count = positive_weight_count;

    if (input_count == 0) {
        result->status = HUBER_EMPTY_INPUT;
        set_message(result, "input contains no records");
        return HUBER_EMPTY_INPUT;
    }
    if (positive_weight_count == 0) {
        result->status = HUBER_NO_POSITIVE_WEIGHT;
        set_message(result, "all weights are zero");
        return HUBER_NO_POSITIVE_WEIGHT;
    }

    std::sort(points.begin(), points.end(),
              [](const Point &a, const Point &b) {
                  return a.value < b.value;
              });

    size_t unique_count = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (unique_count == 0 ||
            points[i].value != points[unique_count - 1].value) {
            if (unique_count != i) {
                points[unique_count] = points[i];
            }
            ++unique_count;
        } else {
            points[unique_count - 1].weight += points[i].weight;
            points[unique_count - 1].weight_square +=
                points[i].weight_square;
        }
    }
    points.resize(unique_count);

    long double total_weight = 0.0L;
    for (const Point &point : points) {
        total_weight += point.weight;
    }

    std::vector<WeightedValue> median_values;
    median_values.reserve(points.size());
    for (const Point &point : points) {
        median_values.push_back({point.value, point.weight});
    }

    long double center = weighted_median(
        median_values, total_weight, options.quantile_rule);
    std::vector<WeightedValue>().swap(median_values);

    std::vector<WeightedValue> absolute_deviations;
    absolute_deviations.reserve(points.size());
    for (const Point &point : points) {
        absolute_deviations.push_back(
            {fabsl(point.value - center), point.weight});
    }
    const long double mad = weighted_median(
        absolute_deviations, total_weight, options.quantile_rule);
    std::vector<WeightedValue>().swap(absolute_deviations);
    const long double mad_scale = mad * kMADConsistency;

    long double scale = mad_scale;
    long double fallback_scale = 0.0L;
    bool used_fallback = false;
    bool zero_scale = false;

    if (!(scale > 0.0L) || !std::isfinite(scale)) {
        // Weighted MAD is zero when one repeated central value carries at
        // least half the mass. A spread-proportional floor keeps the Huber
        // fixed point well-defined while making every nonzero separation
        // enter the clipped tail. A constant dataset remains exactly scale 0.
        const long double data_range =
            points.back().value - points.front().value;
        if (data_range > 0.0L && std::isfinite(data_range)) {
            fallback_scale = 1.0e-12L * data_range;
        }
        if (fallback_scale > 0.0L && std::isfinite(fallback_scale)) {
            scale = fallback_scale;
            used_fallback = true;
        } else {
            scale = 0.0L;
            zero_scale = true;
        }
    }

    int32_t iterations = 0;
    bool converged = false;

    if (scale > 0.0L) {
        const long double tuning = options.tuning;
        const long double clipping_distance = tuning * scale;

        for (int32_t iteration = 1;
             iteration <= options.max_iterations;
             ++iteration) {
            long double weight_sum = 0.0L;
            long double weighted_value_sum = 0.0L;
            long double weight_compensation = 0.0L;
            long double value_compensation = 0.0L;

            for (const Point &point : points) {
                const long double residual = point.value - center;
                const long double absolute_residual = fabsl(residual);
                long double robustness_weight = 1.0L;
                if (absolute_residual > clipping_distance) {
                    robustness_weight =
                        clipping_distance / absolute_residual;
                }

                const long double weighted_weight =
                    point.weight * robustness_weight;
                const long double weighted_value =
                    weighted_weight * point.value;

                // Kahan summation keeps extreme-weight accumulations stable.
                const long double weight_y = weighted_weight - weight_compensation;
                const long double weight_t = weight_sum + weight_y;
                weight_compensation = (weight_t - weight_sum) - weight_y;
                weight_sum = weight_t;

                const long double value_y = weighted_value - value_compensation;
                const long double value_t = weighted_value_sum + value_y;
                value_compensation = (value_t - weighted_value_sum) - value_y;
                weighted_value_sum = value_t;
            }

            if (!(weight_sum > 0.0L)) {
                result->status = HUBER_INVALID_INPUT;
                set_message(result, "IRLS weight sum is zero");
                return HUBER_INVALID_INPUT;
            }

            const long double next_center = weighted_value_sum / weight_sum;
            const long double change = fabsl(next_center - center);
            const long double tolerance =
                options.tolerance *
                std::max({1.0L, fabsl(next_center), fabsl(center)});
            center = next_center;
            iterations = iteration;

            if (change <= tolerance) {
                converged = true;
                break;
            }
        }
    } else {
        iterations = 0;
        converged = true;
    }

    long double objective_sum = 0.0L;
    long double psi_weighted_sum = 0.0L;
    long double psi_derivative_weighted_sum = 0.0L;
    long double psi_square_weighted_sum = 0.0L;
    long double sandwich_meat = 0.0L;
    long double below_or_at_center_weight = 0.0L;

    for (const Point &point : points) {
        long double standardized = 0.0L;
        long double psi = 0.0L;
        long double psi_derivative = 1.0L;
        long double rho = 0.0L;

        if (scale > 0.0L) {
            const long double residual = point.value - center;
            standardized = residual / scale;
            const long double absolute_z = fabsl(standardized);

            if (absolute_z <= options.tuning) {
                psi = standardized;
                psi_derivative = 1.0L;
                rho = 0.5L * standardized * standardized;
            } else {
                psi = options.tuning * (standardized < 0.0L ? -1.0L : 1.0L);
                psi_derivative = 0.0L;
                rho = options.tuning * absolute_z -
                      0.5L * options.tuning * options.tuning;
            }
        }

        objective_sum += point.weight * rho;
        psi_weighted_sum += point.weight * psi;
        psi_derivative_weighted_sum += point.weight * psi_derivative;
        psi_square_weighted_sum += point.weight * psi * psi;
        sandwich_meat += point.weight_square * psi * psi;

        const long double quantile_tolerance =
            1.0e-12L *
            std::max({1.0L, fabsl(center), fabsl(point.value)});
        if (point.value <= center + quantile_tolerance) {
            below_or_at_center_weight += point.weight;
        }
    }

    long double robust_se = 0.0L;
    if (scale > 0.0L && psi_derivative_weighted_sum != 0.0L) {
        robust_se = scale * sqrtl(sandwich_meat) /
                    fabsl(psi_derivative_weighted_sum);
    }

    const long double alpha = 1.0L - options.confidence;
    const long double critical = normal_quantile(1.0L - alpha / 2.0L);
    const long double interval_margin = critical * robust_se;

    result->status = HUBER_OK;
    result->unique_count = static_cast<int64_t>(points.size());
    result->total_weight = static_cast<double>(total_weight);
    result->location = static_cast<double>(center);
    result->scale = static_cast<double>(scale);
    result->mad_scale = static_cast<double>(mad_scale);
    result->fallback_scale = static_cast<double>(fallback_scale);
    result->objective_sum = static_cast<double>(objective_sum);
    result->objective_mean =
        static_cast<double>(objective_sum / total_weight);
    result->robust_se = static_cast<double>(robust_se);
    result->confidence_level = options.confidence;
    result->interval_low = static_cast<double>(center - interval_margin);
    result->interval_high = static_cast<double>(center + interval_margin);
    result->center_quantile =
        static_cast<double>(below_or_at_center_weight / total_weight);
    result->iterations = iterations;
    result->converged = converged ? 1 : 0;
    result->zero_scale = zero_scale ? 1 : 0;
    result->used_fallback_scale = used_fallback ? 1 : 0;
    set_message(result, converged ? "ok" : "iteration limit reached");

    return HUBER_OK;
}

}  // namespace

extern "C" void huber_options_default(HuberOptions *options) {
    if (options == nullptr) {
        return;
    }
    std::memset(options, 0, sizeof(*options));
    options->tuning = 1.345;
    options->confidence = 0.95;
    options->tolerance = 1.0e-14;
    options->max_iterations = 200;
    options->quantile_rule = HUBER_QUANTILE_BOUNDARY;
}

extern "C" int huber_fit(const double *values,
                         const double *weights,
                         int64_t count,
                         const HuberOptions *options,
                         HuberResult *result) {
    return huber_fit_shards(&values, &weights, &count, 1, options, result);
}

extern "C" int huber_fit_shards(const double *const *values,
                                const double *const *weights,
                                const int64_t *counts,
                                int32_t shard_count,
                                const HuberOptions *options,
                                HuberResult *result) {
    HuberOptions default_options;
    if (options == nullptr) {
        huber_options_default(&default_options);
        options = &default_options;
    }

    if (options->tuning <= 0.0 || options->tuning > 100.0 ||
        options->confidence <= 0.0 || options->confidence >= 1.0 ||
        options->tolerance <= 0.0 || options->tolerance >= 1.0 ||
        options->max_iterations <= 0 || options->max_iterations > 10000 ||
        options->quantile_rule < HUBER_QUANTILE_BOUNDARY ||
        options->quantile_rule > HUBER_QUANTILE_LOWER) {
        if (result != nullptr) {
            std::memset(result, 0, sizeof(*result));
            result->abi_version = HUBER_ONE_ABI_VERSION;
            result->status = HUBER_BAD_ARGUMENT;
            set_message(result, "invalid HuberOptions");
        }
        return HUBER_BAD_ARGUMENT;
    }

    return fit_ranges(values, weights, counts, shard_count, *options, result);
}

extern "C" const char *huber_version(void) {
    return "1.0.0";
}
