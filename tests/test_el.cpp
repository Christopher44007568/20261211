#include "el/empirical_likelihood.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool condition, const std::string& label) {
    ++g_checks;
    if (!condition) {
        std::cerr << "CHECK FAILED: " << label << '\n';
        std::abort();
    }
}

bool near_double(double actual, double expected, double tolerance) {
    const double scale = std::max({1.0, std::fabs(actual), std::fabs(expected)});
    return std::isfinite(actual) && std::fabs(actual - expected) <=
           tolerance * scale;
}

void check_basic_symmetric_case() {
    const std::vector<double> values = {0.0, 1.0, 2.0, 3.0};
    const el::Result result = el::estimate(values);

    check(result.status == el::Status::Ok, "basic status");
    check(result.converged, "basic converged");
    check(result.valid_count == 4, "basic count");
    check(near_double(result.center, 1.5, 1e-14), "basic center");
    check(near_double(result.lower, 0.511622062399299, 2e-12), "basic lower");
    check(near_double(result.upper, 2.488377937600701, 2e-12), "basic upper");
    check(near_double(result.critical_value, 3.841458820694124, 1e-14),
          "basic critical");
    check(std::fabs(result.statistic_lower - result.critical_value) < 1e-9,
          "lower profile reaches critical");
    check(std::fabs(result.statistic_upper - result.critical_value) < 1e-9,
          "upper profile reaches critical");
    check(result.residual_lower < 1e-10, "lower constraint residual");
    check(result.residual_upper < 1e-10, "upper constraint residual");
    check(result.lower < result.center && result.center < result.upper,
          "basic interval contains center");
}

void check_zero_variance_and_small_samples() {
    for (double constant : {0.0, 7.0, -123.5, 1.0e20}) {
        const std::vector<double> values = {constant, constant, constant};
        const el::Result result = el::estimate(values);
        check(result.status == el::Status::DegenerateConstant,
              "constant status for " + std::to_string(constant));
        check(result.converged && result.degenerate, "constant convergence");
        check(result.lower == constant && result.upper == constant,
              "constant point interval");
        check(result.center == constant, "constant center");
    }

    const std::vector<double> single = {42.0};
    const el::Result one = el::estimate(single);
    check(one.status == el::Status::DegenerateConstant, "single observation");
    check(one.lower == 42.0 && one.upper == 42.0, "single point interval");

    const std::vector<double> two = {-1.0, 1.0};
    const el::Result two_result = el::estimate(two);
    check(two_result.converged, "two observations converge");
    check(two_result.lower > -1.0 && two_result.upper < 1.0,
          "two-observation roots stay inside support");
    check(two_result.lower < 0.0 && 0.0 < two_result.upper,
          "two-observation interval contains zero");
}

void check_missing_weights_and_permutation() {
    const std::vector<double> complete = {1.0, 2.0, 4.0};
    const std::vector<double> with_nan = {1.0, 2.0, std::nan(""), 4.0};
    const el::Result direct = el::estimate(complete);
    const el::Result nan_result = el::estimate(with_nan);

    check(nan_result.converged, "NaN missing case converges");
    check(nan_result.missing_count == 1, "NaN missing count");
    check(nan_result.valid_count == 3, "NaN valid count");
    check(near_double(nan_result.lower, direct.lower, 1e-14), "NaN parity lower");
    check(near_double(nan_result.upper, direct.upper, 1e-14), "NaN parity upper");

    const std::vector<double> values = {1.0, 2.0, 3.0, 4.0};
    const std::vector<std::uint8_t> observed = {1, 0, 1, 1};
    const std::vector<double> masked_values = {1.0, 999.0, 3.0, 4.0};
    const el::Result masked = el::estimate(masked_values, nullptr, &observed);
    const std::vector<double> expected_values = {1.0, 3.0, 4.0};
    const el::Result expected = el::estimate(expected_values);
    check(masked.missing_count == 1, "mask missing count");
    check(near_double(masked.lower, expected.lower, 1e-14), "mask parity lower");
    check(near_double(masked.upper, expected.upper, 1e-14), "mask parity upper");

    const std::vector<double> weighted_values = {1.0, 2.0, 3.0};
    const std::vector<double> weights = {2.0, 1.0, 1.0};
    const std::vector<double> replicated = {1.0, 1.0, 2.0, 3.0};
    const el::Result weighted = el::estimate(weighted_values, &weights);
    const el::Result replicated_result = el::estimate(replicated);
    check(weighted.converged, "weighted case converges");
    check(near_double(weighted.center, replicated_result.center, 1e-14),
          "weight replication center");
    check(near_double(weighted.lower, replicated_result.lower, 1e-12),
          "weight replication lower");
    check(near_double(weighted.upper, replicated_result.upper, 1e-12),
          "weight replication upper");

    std::vector<double> reordered = values;
    std::reverse(reordered.begin(), reordered.end());
    const el::Result reversed = el::estimate(reordered);
    const el::Result original = el::estimate(values);
    check(near_double(reversed.lower, original.lower, 1e-14),
          "permutation lower exact");
    check(near_double(reversed.upper, original.upper, 1e-14),
          "permutation upper exact");
}

void check_monotone_affine_transforms() {
    const std::vector<double> values = {0.0, 1.0, 2.0, 5.0, 11.0};
    const el::Result base = el::estimate(values);
    check(base.converged, "transform base converges");

    for (double scale : {2.0, -3.0, 0.5}) {
        const double offset = 7.0;
        std::vector<double> transformed(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            transformed[i] = offset + scale * values[i];
        }
        const el::Result moved = el::estimate(transformed);
        check(moved.converged, "affine transformed case converges");

        const double expected_center = offset + scale * base.center;
        check(near_double(moved.center, expected_center, 1e-10),
              "affine center mapping");

        if (scale > 0.0) {
            check(near_double(moved.lower, offset + scale * base.lower, 1e-9),
                  "increasing affine lower mapping");
            check(near_double(moved.upper, offset + scale * base.upper, 1e-9),
                  "increasing affine upper mapping");
        } else {
            check(near_double(moved.lower, offset + scale * base.upper, 1e-9),
                  "decreasing affine lower mapping");
            check(near_double(moved.upper, offset + scale * base.lower, 1e-9),
                  "decreasing affine upper mapping");
        }
    }
}

void check_extreme_and_skewed_cases() {
    const std::vector<double> extreme = {0.0, 1.0, 2.0, 1.0e12};
    const el::Result huge = el::estimate(extreme);
    check(huge.converged, "large extreme converges");
    check(std::isfinite(huge.lower) && std::isfinite(huge.upper),
          "large extreme finite endpoints");
    check(huge.lower >= 0.0 && huge.upper <= 1.0e12,
          "extreme interval remains in support without clipping");
    check(huge.upper - huge.center != huge.center - huge.lower,
          "skewed EL interval is not artificially symmetric");

    const std::vector<double> tiny = {1.0e-12, 2.0e-12, 3.0e-12, 4.0e-12};
    const el::Result small = el::estimate(tiny);
    check(small.converged, "tiny scale converges");
    check(std::isfinite(small.lower) && std::isfinite(small.upper),
          "tiny scale finite endpoints");
    check(small.lower > 0.0 && small.upper < 5.0e-12,
          "tiny interval remains in support");

    const std::vector<double> weighted_extreme_values = {0.0, 1.0, 2.0};
    const std::vector<double> extreme_weights = {0.1, 1.0, 10.0};
    const el::Result weighted_extreme =
        el::estimate(weighted_extreme_values, &extreme_weights);
    check(weighted_extreme.converged, "extreme weights converge");
    check(std::isfinite(weighted_extreme.lower) &&
          std::isfinite(weighted_extreme.upper),
          "extreme weight endpoints finite");
    check(weighted_extreme.lower <= weighted_extreme.center &&
              weighted_extreme.center <= weighted_extreme.upper,
          "extreme weight endpoint order");

    const std::vector<double> large_weight_values = {0.0, 100.0, 200.0};
    const std::vector<double> large_weights = {1.0, 10.0, 100.0};
    const el::Result large_weight =
        el::estimate(large_weight_values, &large_weights);
    check(large_weight.converged, "million-scale weights converge");
    check(std::isfinite(large_weight.lower) && std::isfinite(large_weight.upper),
          "million-scale weight endpoints finite");
}

void check_invalid_inputs_and_batch_isolation() {
    const std::vector<double> empty;
    const el::Result empty_result = el::estimate(empty);
    check(empty_result.status == el::Status::Empty, "empty status");
    check(!empty_result.converged, "empty not converged");

    const std::vector<double> all_zero_weights = {1.0, 2.0, 3.0};
    const std::vector<double> zero_weights = {0.0, 0.0, 0.0};
    const el::Result zero_weight_result =
        el::estimate(all_zero_weights, &zero_weights);
    check(zero_weight_result.status == el::Status::NoPositiveWeight,
          "zero weight status");

    const std::vector<double> negative_weights = {1.0, 2.0};
    const std::vector<double> bad_weights = {1.0, -0.5};
    const el::Result bad_weight =
        el::estimate(negative_weights, &bad_weights);
    check(bad_weight.status == el::Status::InvalidArgument,
          "negative weight status");

    const std::vector<double> bad_nan_only = {std::nan(""), std::nan("")};
    const el::Result nan_only = el::estimate(bad_nan_only);
    check(nan_only.status == el::Status::Empty, "NaN-only status");

    const std::vector<double> valid = {0.0, 1.0, 2.0, 3.0};
    const el::Result before_failure = el::estimate(valid);

    const el::CaseView cases[] = {
        el::CaseView{negative_weights.data(), negative_weights.size(),
                     bad_weights.data(), nullptr, el::Options{}},
        el::CaseView{bad_nan_only.data(), bad_nan_only.size(),
                     nullptr, nullptr, el::Options{}},
        el::CaseView{valid.data(), valid.size(),
                     nullptr, nullptr, el::Options{}},
    };
    const std::vector<el::Result> batch = el::estimate_batch(cases, 3);
    check(batch[0].status == el::Status::InvalidArgument, "batch bad weight");
    check(!batch[0].converged, "batch bad weight not converged");
    check(batch[1].status == el::Status::Empty, "batch NaN failure");
    check(!batch[1].converged, "batch NaN not converged");
    check(batch[2].converged, "later valid batch sample converges");
    check(batch[2].lower == before_failure.lower &&
              batch[2].upper == before_failure.upper &&
              batch[2].center == before_failure.center,
          "failed samples do not reuse prior solution");

    const el::Result after_failure = el::estimate(valid);
    check(after_failure.lower == before_failure.lower &&
              after_failure.upper == before_failure.upper,
          "repeat call deterministic");
}

void check_random_property_suite() {
    std::mt19937_64 rng(20261211U);
    std::uniform_real_distribution<double> uniform(-10.0, 10.0);
    std::normal_distribution<double> normal(0.0, 3.0);
    std::exponential_distribution<double> exponential(1.5);
    std::uniform_real_distribution<double> weight_distribution(0.25, 5.0);

    for (int case_index = 0; case_index < 240; ++case_index) {
        const std::size_t n = 1 + static_cast<std::size_t>(rng() % 150);
        std::vector<double> values(n);
        std::vector<double> weights(n);
        std::vector<std::uint8_t> observed(n, 1);

        const int kind = case_index % 6;
        for (std::size_t i = 0; i < n; ++i) {
            if (kind == 0) values[i] = normal(rng);
            else if (kind == 1) values[i] = uniform(rng);
            else if (kind == 2) values[i] = exponential(rng);
            else if (kind == 3) values[i] = static_cast<double>(rng() % 21) - 10.0;
            else if (kind == 4) {
                const int exponent = static_cast<int>(rng() % 5) - 2;
                values[i] = normal(rng) * std::pow(10.0, exponent);
            }
            else values[i] = (rng() % 4 == 0) ? 1.0e8 * uniform(rng) : uniform(rng);

            weights[i] = (rng() % 7 == 0) ? 0.0 : weight_distribution(rng);
            if (rng() % 17 == 0) observed[i] = 0;
            if (rng() % 23 == 0) values[i] = std::nan("");
        }

        el::Options options;
        options.endpoint_tolerance = 1.0e-16;
        const el::Result result =
            el::estimate(values, &weights, &observed, options);

        if (result.valid_count == 0) {
            check(!result.converged, "random degenerate input reports failure");
            continue;
        }
        if (result.degenerate) {
            check(result.converged, "random constant sample converges");
            check(result.lower == result.center && result.upper == result.center,
                  "random constant sample has a point interval");
            continue;
        }

        check(result.converged,
              "random case converges index=" + std::to_string(case_index) +
                  " message=" + result.message);
        check(std::isfinite(result.lower) && std::isfinite(result.upper),
              "random finite endpoints");
        check(result.lower <= result.center && result.center <= result.upper,
              "random endpoint order");
        check(std::fabs(result.statistic_lower - result.critical_value) < 1.0e-7,
              "random lower root residual");
        check(std::fabs(result.statistic_upper - result.critical_value) < 1.0e-7,
              "random upper root residual");
    }
}

} // namespace

int main() {
    check_basic_symmetric_case();
    check_zero_variance_and_small_samples();
    check_missing_weights_and_permutation();
    check_monotone_affine_transforms();
    check_extreme_and_skewed_cases();
    check_invalid_inputs_and_batch_isolation();
    check_random_property_suite();
    std::cout << "el interval tests passed: " << g_checks << " assertions\n";
    return 0;
}
