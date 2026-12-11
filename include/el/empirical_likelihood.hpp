#ifndef EL_EMPIRICAL_LIKELIHOOD_HPP
#define EL_EMPIRICAL_LIKELIHOOD_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace el {

enum class Status : int {
    Ok = 0,
    DegenerateConstant = 1,
    Empty = 2,
    NoPositiveWeight = 3,
    InvalidArgument = 4,
    NonFiniteObservation = 5,
    LambdaConvergenceFailed = 6,
    EndpointConvergenceFailed = 7,
    ProfileEvaluationFailed = 8
};

inline const char* status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::DegenerateConstant: return "degenerate_constant";
        case Status::Empty: return "empty";
        case Status::NoPositiveWeight: return "no_positive_weight";
        case Status::InvalidArgument: return "invalid_argument";
        case Status::NonFiniteObservation: return "non_finite_observation";
        case Status::LambdaConvergenceFailed: return "lambda_convergence_failed";
        case Status::EndpointConvergenceFailed: return "endpoint_convergence_failed";
        case Status::ProfileEvaluationFailed: return "profile_evaluation_failed";
    }
    return "unknown";
}

struct Options {
    double confidence = 0.95;
    int max_lambda_iterations = 200;
    int max_endpoint_iterations = 80;
    double lambda_residual_tolerance = 1.0e-15;
    double endpoint_tolerance = 1.0e-16;
};

struct ConstraintReport {
    bool converged = false;
    int iterations = 0;
    long double lambda = 0.0L;
    long double statistic = 0.0L;
    long double normalized_residual = 1.0L;
    long double constraint_value = 0.0L;
    long double derivative_sum = 0.0L;
    std::string message;
};

struct Result {
    Status status = Status::InvalidArgument;
    bool converged = false;
    bool degenerate = false;

    double confidence = 0.95;
    double critical_value = 3.841458820694124;
    double center = std::numeric_limits<double>::quiet_NaN();
    double lower = std::numeric_limits<double>::quiet_NaN();
    double upper = std::numeric_limits<double>::quiet_NaN();

    double lambda_lower = std::numeric_limits<double>::quiet_NaN();
    double lambda_upper = std::numeric_limits<double>::quiet_NaN();
    double statistic_lower = std::numeric_limits<double>::quiet_NaN();
    double statistic_upper = std::numeric_limits<double>::quiet_NaN();
    double residual_lower = std::numeric_limits<double>::quiet_NaN();
    double residual_upper = std::numeric_limits<double>::quiet_NaN();

    std::size_t input_count = 0;
    std::size_t valid_count = 0;
    std::size_t missing_count = 0;
    std::size_t zero_weight_count = 0;

    int lambda_iterations_lower = 0;
    int lambda_iterations_upper = 0;
    int endpoint_iterations_lower = 0;
    int endpoint_iterations_upper = 0;

    std::string message;
};

struct CaseView {
    const double* values = nullptr;
    std::size_t count = 0;
    const double* weights = nullptr;
    const std::uint8_t* observed = nullptr;
    Options options{};
};

namespace detail {

struct KahanAccumulator {
    long double sum = 0.0L;
    long double correction = 0.0L;

    void add(long double value) noexcept {
        long double adjusted = value - correction;
        long double next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
};

struct PreparedSample {
    std::size_t input_count = 0;
    std::size_t valid_count = 0;
    std::size_t missing_count = 0;
    std::size_t zero_weight_count = 0;
    long double total_weight = 0.0L;
    long double weighted_value_sum = 0.0L;
    long double center = 0.0L;
    long double minimum = 0.0L;
    long double maximum = 0.0L;
    bool constant = false;
};

inline bool is_missing_double(double value) noexcept {
    return std::isnan(value);
}

inline Status prepare_sample(const double* values,
                             std::size_t count,
                             const double* weights,
                             const std::uint8_t* observed,
                             PreparedSample& prepared,
                             std::string& message) {
    prepared = PreparedSample{};
    prepared.input_count = count;

    if (values == nullptr) {
        if (count == 0) {
            message = "empty observation set";
            return Status::Empty;
        }
        message = "values pointer is null";
        return Status::InvalidArgument;
    }

    KahanAccumulator weight_sum;
    KahanAccumulator weighted_sum;
    bool has_positive_weight = false;

    for (std::size_t i = 0; i < count; ++i) {
        if (observed != nullptr && observed[i] == 0) {
            ++prepared.missing_count;
            continue;
        }

        const double raw_value = values[i];
        if (is_missing_double(raw_value)) {
            ++prepared.missing_count;
            continue;
        }
        if (!std::isfinite(raw_value)) {
            message = "non-finite observation is not a supported missing value";
            return Status::NonFiniteObservation;
        }

        const double raw_weight = (weights == nullptr) ? 1.0 : weights[i];
        if (!std::isfinite(raw_weight) || raw_weight < 0.0) {
            message = "weights must be finite and non-negative";
            return Status::InvalidArgument;
        }
        if (raw_weight == 0.0) {
            ++prepared.zero_weight_count;
            continue;
        }

        const long double value = static_cast<long double>(raw_value);
        const long double weight = static_cast<long double>(raw_weight);

        weight_sum.add(weight);
        weighted_sum.add(weight * value);

        if (!has_positive_weight) {
            prepared.minimum = value;
            prepared.maximum = value;
            has_positive_weight = true;
        } else {
            prepared.minimum = std::min(prepared.minimum, value);
            prepared.maximum = std::max(prepared.maximum, value);
        }
        ++prepared.valid_count;
    }

    prepared.total_weight = weight_sum.sum;
    prepared.weighted_value_sum = weighted_sum.sum;

    if (prepared.valid_count == 0) {
        if (prepared.zero_weight_count > 0 && prepared.missing_count == 0) {
            message = "all weights are zero";
            return Status::NoPositiveWeight;
        }
        message = "no observed positive-weight records";
        return Status::Empty;
    }

    prepared.center = prepared.weighted_value_sum / prepared.total_weight;
    prepared.constant = (prepared.minimum == prepared.maximum);
    return Status::Ok;
}

inline long double chi_square_one_quantile(double confidence) {
    // For one degree of freedom, CDF(q) = erf(sqrt(q/2)).  Bisection in the
    // erf argument avoids relying on platform-specific inverse CDF helpers.
    long double low = 0.0L;
    long double high = 20.0L;
    const long double target = static_cast<long double>(confidence);

    for (int i = 0; i < 96; ++i) {
        const long double middle = (low + high) * 0.5L;
        if (std::erf(middle) < target) {
            low = middle;
        } else {
            high = middle;
        }
    }

    const long double root = (low + high) * 0.5L;
    return 2.0L * root * root;
}

struct MomentEvaluation {
    bool ok = false;
    long double constraint_value = 0.0L;
    long double derivative_sum = 0.0L;
    long double absolute_moment = 0.0L;
    std::string message;
};

inline MomentEvaluation evaluate_moment(
    long double parameter,
    long double lambda,
    const double* values,
    std::size_t count,
    const double* weights,
    const std::uint8_t* observed) {
    MomentEvaluation evaluation;
    KahanAccumulator constraint_sum;
    KahanAccumulator derivative_sum;
    KahanAccumulator absolute_moment;

    for (std::size_t i = 0; i < count; ++i) {
        if (observed != nullptr && observed[i] == 0) {
            continue;
        }
        const double raw_value = values[i];
        if (std::isnan(raw_value) || !std::isfinite(raw_value)) {
            continue;
        }
        const double raw_weight = (weights == nullptr) ? 1.0 : weights[i];
        if (!std::isfinite(raw_weight) || raw_weight <= 0.0) {
            continue;
        }

        const long double value = static_cast<long double>(raw_value);
        const long double weight = static_cast<long double>(raw_weight);
        const long double deviation = value - parameter;
        const long double argument = lambda * deviation;
        const long double denominator = 1.0L + argument;

        if (!(denominator > 0.0L) || !std::isfinite(denominator)) {
            evaluation.message = "non-positive EL denominator";
            return evaluation;
        }

        constraint_sum.add(weight * deviation / denominator);
        derivative_sum.add(weight * deviation * deviation /
                           (denominator * denominator));
        absolute_moment.add(weight * std::fabs(deviation));
    }

    evaluation.ok = true;
    evaluation.constraint_value = constraint_sum.sum;
    evaluation.derivative_sum = derivative_sum.sum;
    evaluation.absolute_moment = absolute_moment.sum;
    return evaluation;
}

inline ConstraintReport evaluate_constraint(
    long double parameter,
    long double lambda,
    const double* values,
    std::size_t count,
    const double* weights,
    const std::uint8_t* observed) {
    ConstraintReport report;
    const MomentEvaluation moment = evaluate_moment(
        parameter, lambda, values, count, weights, observed);
    if (!moment.ok) {
        report.message = moment.message;
        return report;
    }

    KahanAccumulator likelihood_sum;
    for (std::size_t i = 0; i < count; ++i) {
        if (observed != nullptr && observed[i] == 0) {
            continue;
        }
        const double raw_value = values[i];
        if (std::isnan(raw_value) || !std::isfinite(raw_value)) {
            continue;
        }
        const double raw_weight = (weights == nullptr) ? 1.0 : weights[i];
        if (!std::isfinite(raw_weight) || raw_weight <= 0.0) {
            continue;
        }

        const long double value = static_cast<long double>(raw_value);
        const long double weight = static_cast<long double>(raw_weight);
        const long double deviation = value - parameter;
        const long double argument = lambda * deviation;
        likelihood_sum.add(2.0L * weight * std::log1p(argument));
    }

    report.converged = true;
    report.lambda = lambda;
    report.statistic = likelihood_sum.sum;
    report.constraint_value = moment.constraint_value;
    report.derivative_sum = moment.derivative_sum;
    report.normalized_residual =
        std::fabs(moment.constraint_value) /
        std::max(moment.absolute_moment, std::numeric_limits<long double>::min());
    return report;
}

inline ConstraintReport solve_lambda(
    long double parameter,
    const double* values,
    std::size_t count,
    const double* weights,
    const std::uint8_t* observed,
    const PreparedSample& prepared,
    const Options& options) {
    if (prepared.constant) {
        ConstraintReport report = evaluate_constraint(
            parameter, 0.0L, values, count, weights, observed);
        report.converged = true;
        report.iterations = 0;
        report.normalized_residual = 0.0L;
        return report;
    }

    const long double positive_deviation = prepared.maximum - parameter;
    const long double negative_deviation_magnitude = parameter - prepared.minimum;
    if (!(positive_deviation > 0.0L) ||
        !(negative_deviation_magnitude > 0.0L)) {
        ConstraintReport failed;
        failed.message = "parameter is outside the weighted support";
        return failed;
    }

    const long double negative_lambda_bound = 1.0L / positive_deviation;
    const long double positive_lambda_bound = 1.0L / negative_deviation_magnitude;

    const long double eps = std::numeric_limits<long double>::epsilon();
    const long double residual_tolerance = std::max(
        128.0L * eps,
        static_cast<long double>(options.lambda_residual_tolerance));

    MomentEvaluation initial = evaluate_moment(
        parameter, 0.0L, values, count, weights, observed);
    if (!initial.ok) {
        ConstraintReport failed;
        failed.message = initial.message;
        return failed;
    }
    if (std::fabs(initial.constraint_value) /
            std::max(initial.absolute_moment,
                     std::numeric_limits<long double>::min()) <=
        residual_tolerance) {
        ConstraintReport report = evaluate_constraint(
            parameter, 0.0L, values, count, weights, observed);
        report.iterations = 1;
        report.converged = true;
        return report;
    }

    // Solve on the sign side selected by F(0).  A dimensionless fraction in
    // [0, 1] keeps the Newton coordinates well scaled when lambda itself is
    // very small or very large.
    const bool positive_lambda_side = initial.constraint_value > 0.0L;
    const long double lambda_scale = positive_lambda_side
        ? positive_lambda_bound
        : negative_lambda_bound;
    const long double lambda_sign = positive_lambda_side ? 1.0L : -1.0L;
    auto lambda_at_fraction = [&](long double fraction) {
        return lambda_sign * lambda_scale * fraction;
    };

    long double fraction = 0.0L;
    long double bracket_low = 0.0L;
    long double bracket_high = 1.0L;
    MomentEvaluation current = initial;
    int iteration = 0;

    for (iteration = 1;
         iteration <= options.max_lambda_iterations;
         ++iteration) {
        const long double residual =
            std::fabs(current.constraint_value) /
            std::max(current.absolute_moment,
                     std::numeric_limits<long double>::min());
        if (residual <= residual_tolerance) {
            const long double lambda = lambda_at_fraction(fraction);
            ConstraintReport report = evaluate_constraint(
                parameter, lambda, values, count, weights, observed);
            report.iterations = iteration;
            report.converged = report.converged && std::isfinite(report.statistic);
            return report;
        }

        const bool root_to_right = positive_lambda_side
            ? current.constraint_value > 0.0L
            : current.constraint_value < 0.0L;
        if (root_to_right) {
            bracket_low = fraction;
        } else {
            bracket_high = fraction;
        }

        const long double derivative_with_respect_to_fraction =
            (-current.derivative_sum) * lambda_sign * lambda_scale;
        long double candidate =
            fraction - current.constraint_value /
                          derivative_with_respect_to_fraction;

        const long double margin = 128.0L * eps;
        if (!std::isfinite(candidate) || candidate <= bracket_low ||
            candidate >= bracket_high ||
            (candidate - bracket_low) < margin ||
            (bracket_high - candidate) < margin) {
            candidate = (bracket_low + bracket_high) * 0.5L;
        }

        fraction = candidate;
        current = evaluate_moment(
            parameter,
            lambda_at_fraction(fraction),
            values,
            count,
            weights,
            observed);
        if (!current.ok) {
            fraction = (bracket_low + bracket_high) * 0.5L;
            current = evaluate_moment(
                parameter,
                lambda_at_fraction(fraction),
                values,
                count,
                weights,
                observed);
        }
    }

    ConstraintReport failed;
    failed.converged = false;
    failed.iterations = iteration - 1;
    failed.message = "lambda solver exhausted its iteration budget";
    return failed;
}

struct EndpointSolution {
    bool ok = false;
    long double parameter = 0.0L;
    int profile_evaluations = 0;
    ConstraintReport constraint;
    std::string message;
};

inline EndpointSolution find_endpoint(
    int side,
    const double* values,
    std::size_t count,
    const double* weights,
    const std::uint8_t* observed,
    const PreparedSample& prepared,
    const Options& options,
    long double critical_value) {
    EndpointSolution solution;
    const long double center = prepared.center;
    const long double extreme = (side < 0) ? prepared.minimum : prepared.maximum;
    const long double displacement = extreme - center;

    if (displacement == 0.0L) {
        solution.parameter = center;
        solution.ok = true;
        solution.constraint = solve_lambda(
            center, values, count, weights, observed, prepared, options);
        return solution;
    }

    auto parameter_at_fraction = [&](long double fraction) {
        return center + fraction * displacement;
    };

    long double inner_fraction = 0.0L;
    long double outer_fraction = 0.5L;
    bool outer_bracket_ready = false;
    ConstraintReport outer_report;

    for (int probe = 0; probe < 72; ++probe) {
        const long double parameter = parameter_at_fraction(outer_fraction);
        ConstraintReport report = solve_lambda(
            parameter, values, count, weights, observed, prepared, options);
        ++solution.profile_evaluations;

        if (!report.converged) {
            outer_report = report;
            outer_bracket_ready = true;
            break;
        }

        if (report.statistic >= critical_value) {
            outer_report = report;
            outer_bracket_ready = true;
            break;
        }

        inner_fraction = outer_fraction;
        outer_fraction += (1.0L - outer_fraction) * 0.5L;
        if (!(outer_fraction > inner_fraction) || outer_fraction >= 1.0L) {
            outer_fraction = std::nextafter(1.0L, 0.0L);
            if (outer_fraction <= inner_fraction) {
                break;
            }
        }
    }

    if (!outer_bracket_ready) {
        solution.message = "could not bracket EL endpoint";
        return solution;
    }

    long double low_fraction = inner_fraction;
    long double high_fraction = outer_fraction;
    ConstraintReport last_report;

    for (int iteration = 0; iteration < options.max_endpoint_iterations; ++iteration) {
        const long double middle_fraction = (low_fraction + high_fraction) * 0.5L;
        const long double parameter = parameter_at_fraction(middle_fraction);
        ConstraintReport report = solve_lambda(
            parameter, values, count, weights, observed, prepared, options);
        ++solution.profile_evaluations;
        last_report = report;

        if (!report.converged) {
            // A failure near the support boundary behaves as the outer side.
            high_fraction = middle_fraction;
        } else if (report.statistic < critical_value) {
            low_fraction = middle_fraction;
        } else {
            high_fraction = middle_fraction;
        }

        const long double width = high_fraction - low_fraction;
        const long double tolerance = std::max(
            static_cast<long double>(options.endpoint_tolerance),
            std::numeric_limits<long double>::epsilon());
        const long double scale = std::max({
            1.0L, std::fabs(low_fraction), std::fabs(high_fraction)
        });
        if (width <= tolerance * scale || width == 0.0L) {
            break;
        }
    }

    const long double root_fraction = (low_fraction + high_fraction) * 0.5L;
    const long double root_parameter = parameter_at_fraction(root_fraction);
    ConstraintReport root_report = solve_lambda(
        root_parameter, values, count, weights, observed, prepared, options);
    ++solution.profile_evaluations;

    solution.parameter = root_parameter;
    solution.constraint = root_report;
    solution.ok = root_report.converged;
    if (!solution.ok) {
        solution.message = root_report.message.empty()
            ? "final endpoint constraint did not converge"
            : root_report.message;
    }
    return solution;
}

inline Result estimate_impl(const double* values,
                            std::size_t count,
                            const double* weights,
                            const std::uint8_t* observed,
                            const Options& options) {
    Result result;
    result.confidence = options.confidence;

    if (values == nullptr && count != 0) {
        result.status = Status::InvalidArgument;
        result.message = "values pointer is null";
        return result;
    }
    if (options.confidence <= 0.0 || options.confidence >= 1.0) {
        result.status = Status::InvalidArgument;
        result.message = "confidence must be strictly between 0 and 1";
        return result;
    }
    if (options.max_lambda_iterations < 1 ||
        options.max_endpoint_iterations < 1 ||
        !std::isfinite(options.lambda_residual_tolerance) ||
        !std::isfinite(options.endpoint_tolerance) ||
        options.lambda_residual_tolerance <= 0.0 ||
        options.endpoint_tolerance <= 0.0) {
        result.status = Status::InvalidArgument;
        result.message = "invalid solver options";
        return result;
    }

    PreparedSample prepared;
    std::string prepare_message;
    const Status prepare_status = prepare_sample(
        values, count, weights, observed, prepared, prepare_message);

    result.input_count = prepared.input_count;
    result.valid_count = prepared.valid_count;
    result.missing_count = prepared.missing_count;
    result.zero_weight_count = prepared.zero_weight_count;

    if (prepare_status != Status::Ok) {
        result.status = prepare_status;
        result.message = prepare_message;
        result.converged = false;
        return result;
    }

    const long double critical = chi_square_one_quantile(options.confidence);
    result.critical_value = static_cast<double>(critical);
    result.center = static_cast<double>(prepared.center);

    if (prepared.constant) {
        result.status = Status::DegenerateConstant;
        result.converged = true;
        result.degenerate = true;
        result.lower = result.center;
        result.upper = result.center;
        result.lambda_lower = 0.0;
        result.lambda_upper = 0.0;
        result.statistic_lower = 0.0;
        result.statistic_upper = 0.0;
        result.residual_lower = 0.0;
        result.residual_upper = 0.0;
        result.message = "zero-variance sample has a point EL interval";
        return result;
    }

    EndpointSolution lower = find_endpoint(
        -1, values, count, weights, observed, prepared, options, critical);
    EndpointSolution upper = find_endpoint(
        +1, values, count, weights, observed, prepared, options, critical);

    result.endpoint_iterations_lower = lower.profile_evaluations;
    result.endpoint_iterations_upper = upper.profile_evaluations;
    result.lambda_iterations_lower = lower.constraint.iterations;
    result.lambda_iterations_upper = upper.constraint.iterations;

    if (!lower.ok || !upper.ok) {
        result.status = Status::EndpointConvergenceFailed;
        result.converged = false;
        result.message = !lower.ok ? lower.message : upper.message;
        return result;
    }

    const long double profile_gate = 1.0e-8L * std::max(1.0L, critical);
    if (std::fabs(lower.constraint.statistic - critical) > profile_gate ||
        std::fabs(upper.constraint.statistic - critical) > profile_gate ||
        lower.constraint.normalized_residual > 1.0e-8L ||
        upper.constraint.normalized_residual > 1.0e-8L) {
        result.status = Status::EndpointConvergenceFailed;
        result.converged = false;
        result.message = "endpoint profile or constraint verification failed";
        return result;
    }

    result.lower = static_cast<double>(lower.parameter);
    result.upper = static_cast<double>(upper.parameter);
    result.lambda_lower = static_cast<double>(lower.constraint.lambda);
    result.lambda_upper = static_cast<double>(upper.constraint.lambda);
    result.statistic_lower = static_cast<double>(lower.constraint.statistic);
    result.statistic_upper = static_cast<double>(upper.constraint.statistic);
    result.residual_lower =
        static_cast<double>(lower.constraint.normalized_residual);
    result.residual_upper =
        static_cast<double>(upper.constraint.normalized_residual);

    if (!std::isfinite(result.lower) || !std::isfinite(result.upper) ||
        result.lower > result.upper) {
        result.status = Status::EndpointConvergenceFailed;
        result.converged = false;
        result.message = "endpoint ordering or finiteness check failed";
        return result;
    }

    result.status = Status::Ok;
    result.converged = true;
    result.message = "weighted empirical likelihood interval converged";
    return result;
}

} // namespace detail

inline Result estimate(const double* values,
                       std::size_t count,
                       const double* weights = nullptr,
                       const std::uint8_t* observed = nullptr,
                       const Options& options = Options{}) {
    return detail::estimate_impl(
        values, count, weights, observed, options);
}

inline Result estimate(const std::vector<double>& values,
                       const std::vector<double>* weights = nullptr,
                       const std::vector<std::uint8_t>* observed = nullptr,
                       const Options& options = Options{}) {
    return estimate(
        values.data(),
        values.size(),
        weights == nullptr ? nullptr : weights->data(),
        observed == nullptr ? nullptr : observed->data(),
        options);
}

inline std::vector<Result> estimate_batch(const CaseView* cases,
                                         std::size_t case_count) {
    std::vector<Result> results;
    results.reserve(case_count);
    for (std::size_t i = 0; i < case_count; ++i) {
        const CaseView& sample = cases[i];
        results.push_back(estimate(
            sample.values,
            sample.count,
            sample.weights,
            sample.observed,
            sample.options));
    }
    return results;
}

} // namespace el

#endif
