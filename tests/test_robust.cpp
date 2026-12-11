#include "robust_regression.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& name) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << name << '\n';
    }
}

bool nearlyEqual(double left, double right, double tolerance = 1.0e-8) {
    const double scale = std::max({1.0, std::abs(left), std::abs(right)});
    return std::abs(left - right) <= tolerance * scale;
}

struct SyntheticData {
    int n = 0;
    int d = 0;
    std::vector<double> X;
    std::vector<double> y;
    std::vector<double> true_beta;
};

SyntheticData makeContaminatedData(int n, int d, int contamination_percent,
                                  unsigned seed, bool duplicates = false) {
    SyntheticData data;
    data.n = n;
    data.d = d;
    data.true_beta.resize(static_cast<std::size_t>(d));
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(-3.0, 3.0);
    std::uniform_real_distribution<double> outlier_shift(-12.0, 12.0);

    for (int j = 0; j < d; ++j) {
        data.true_beta[static_cast<std::size_t>(j)] =
            0.75 + 0.375 * static_cast<double>(j);
    }

    const int base_rows = duplicates ? n / 2 : n;
    std::vector<double> base_X(static_cast<std::size_t>(base_rows) * d);
    std::vector<double> base_y(base_rows);
    for (int i = 0; i < base_rows; ++i) {
        for (int j = 0; j < d; ++j) {
            base_X[static_cast<std::size_t>(i) * d + j] = uniform(rng);
        }
        double prediction = 0.0;
        for (int j = 0; j < d; ++j) {
            prediction += base_X[static_cast<std::size_t>(i) * d + j] *
                          data.true_beta[static_cast<std::size_t>(j)];
        }
        base_y[static_cast<std::size_t>(i)] = prediction + normal(rng) * 0.05;
        if (i * 100 / base_rows < contamination_percent) {
            base_y[static_cast<std::size_t>(i)] +=
                (rng() % 2 == 0 ? 1.0 : -1.0) *
                (18.0 + std::abs(outlier_shift(rng)));
            base_X[static_cast<std::size_t>(i) * d] += outlier_shift(rng);
        }
    }

    const int repeats = duplicates ? 2 : 1;
    data.X.reserve(static_cast<std::size_t>(n) * d);
    data.y.reserve(n);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (int i = 0; i < base_rows; ++i) {
            for (int j = 0; j < d; ++j) {
                data.X.push_back(
                    base_X[static_cast<std::size_t>(i) * d + j]);
            }
            data.y.push_back(base_y[i]);
        }
    }
    data.n = static_cast<int>(data.y.size());
    return data;
}

void testHighContaminationAndDeterminism() {
    SyntheticData data = makeContaminatedData(160, 3, 40, 510051);
    rr::Options options;
    options.seed_budget = 128;
    options.return_residuals = true;

    rr::Result first;
    rr::Status status = rr::fitRobustLinear(
        data.X.data(), data.n, data.d, data.y.data(), options, first);
    check(status == rr::Status::Ok, "high contamination fit status");
    check(first.status == rr::Status::Ok, "high contamination result status");
    check(first.h == 80, "fixed LTS coverage count");
    check(static_cast<int>(first.coefficients.size()) == data.d,
          "coefficient dimension");
    check(static_cast<int>(first.inlier_indices.size()) == first.h,
          "inlier count equals h");
    check(static_cast<int>(first.inlier_mask.size()) == data.n,
          "inlier mask length");
    check(std::is_sorted(first.inlier_indices.begin(),
                         first.inlier_indices.end()),
          "inlier indices sorted");

    int mask_count = 0;
    for (std::uint8_t value : first.inlier_mask) {
        mask_count += value;
    }
    check(mask_count == first.h, "mask cardinality equals h");
    for (int i = 1; i < first.h; ++i) {
        check(first.inlier_indices[i - 1] < first.inlier_indices[i],
              "inlier indices unique");
    }

    for (int j = 0; j < data.d; ++j) {
        check(nearlyEqual(first.coefficients[static_cast<std::size_t>(j)],
                          data.true_beta[static_cast<std::size_t>(j)], 0.08),
              "recovers clean coefficient under 40 percent outliers");
    }

    double recomputed_objective = 0.0;
    for (int index : first.inlier_indices) {
        const double residual =
            first.residuals[static_cast<std::size_t>(index)];
        recomputed_objective += residual * residual;
    }
    check(nearlyEqual(recomputed_objective, first.objective, 1.0e-10),
          "objective equals sum of selected residual squares");

    rr::Result second;
    rr::fitRobustLinear(data.X.data(), data.n, data.d, data.y.data(),
                        options, second);
    check(first.coefficients == second.coefficients,
          "repeated fit gives bit-identical coefficients");
    check(first.inlier_indices == second.inlier_indices,
          "repeated fit gives identical inlier set");
    check(first.objective == second.objective,
          "repeated fit gives identical objective");
}

void testAffineScaleAndDuplicates() {
    SyntheticData data = makeContaminatedData(120, 4, 35, 510052, true);
    rr::Options options;
    options.seed_budget = 96;

    rr::Result original;
    rr::Status status = rr::fitRobustLinear(
        data.X.data(), data.n, data.d, data.y.data(), options, original);
    check(status == rr::Status::Ok, "duplicate data fit");
    check(original.h == std::max(data.d, static_cast<int>(std::ceil(0.5 * data.n))),
          "duplicate data coverage");

    std::vector<double> scaled_X(data.X.size());
    std::vector<double> scaled_y(data.y.size());
    const double scale = 1.0e6;
    for (std::size_t i = 0; i < data.X.size(); ++i) {
        scaled_X[i] = data.X[i] * scale;
    }
    for (std::size_t i = 0; i < data.y.size(); ++i) {
        scaled_y[i] = data.y[i] * scale;
    }
    rr::Result scaled;
    rr::fitRobustLinear(scaled_X.data(), data.n, data.d, scaled_y.data(),
                        options, scaled);
    check(scaled.inlier_indices == original.inlier_indices,
          "positive global scale preserves inlier set");
    for (int j = 0; j < data.d; ++j) {
        check(nearlyEqual(scaled.coefficients[static_cast<std::size_t>(j)],
                          original.coefficients[static_cast<std::size_t>(j)],
                          1.0e-7),
              "matching X and y scale preserves coefficients");
    }
    check(nearlyEqual(scaled.objective,
                      original.objective * scale * scale, 1.0e-8),
          "objective scales quadratically");

    std::vector<double> y_only_scaled(data.y.size());
    for (std::size_t i = 0; i < data.y.size(); ++i) {
        y_only_scaled[i] = data.y[i] * 1.0e-6;
    }
    rr::Result y_scaled;
    rr::fitRobustLinear(data.X.data(), data.n, data.d, y_only_scaled.data(),
                        options, y_scaled);
    check(y_scaled.inlier_indices == original.inlier_indices,
          "target-only scale preserves inlier set");
    for (int j = 0; j < data.d; ++j) {
        check(nearlyEqual(y_scaled.coefficients[static_cast<std::size_t>(j)],
                          original.coefficients[static_cast<std::size_t>(j)] * 1.0e-6,
                          1.0e-8),
              "target scale scales coefficients");
    }
}

void testEmptyAndInvalidInputs() {
    rr::Options options;
    rr::Result empty;
    rr::Status status = rr::fitRobustLinear(nullptr, 0, 3, nullptr, options, empty);
    check(status == rr::Status::EmptyMatrix, "zero-row matrix is handled");
    check(empty.status == rr::Status::EmptyMatrix, "empty result status");
    check(empty.coefficients.empty() && empty.inlier_indices.empty(),
          "empty result has no outputs");

    std::vector<double> y = {3.0, 1.0, 2.0, 1.0, 4.0};
    rr::Result zero_columns;
    status = rr::fitRobustLinear(nullptr, 5, 0, y.data(), options, zero_columns);
    check(status == rr::Status::Ok, "zero-column regression is valid");
    check(zero_columns.h == 3, "zero-column coverage count");
    check(zero_columns.inlier_indices == std::vector<int>({1, 2, 3}),
          "zero-column tie order uses original indices");
    check(nearlyEqual(zero_columns.objective, 1.0 + 1.0 + 4.0, 1.0e-14),
          "zero-column objective uses three smallest squared targets");

    std::vector<double> bad_X = {1.0, 2.0, std::numeric_limits<double>::infinity()};
    std::vector<double> bad_y = {1.0, 2.0, 3.0};
    rr::Result nonfinite;
    status = rr::fitRobustLinear(bad_X.data(), 3, 1, bad_y.data(), options,
                                 nonfinite);
    check(status == rr::Status::NonFiniteInput, "non-finite X rejected");

    std::vector<double> small_X = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::vector<double> small_y = {1.0, 2.0};
    rr::Result underdetermined;
    status = rr::fitRobustLinear(small_X.data(), 2, 3, small_y.data(), options,
                                 underdetermined);
    check(status == rr::Status::RankDeficient, "fewer rows than columns rejected");

    rr::Options bad_options = options;
    bad_options.coverage_fraction = 1.5;
    rr::Result bad_options_result;
    status = rr::fitRobustLinear(small_X.data(), 2, 1, small_y.data(),
                                 bad_options, bad_options_result);
    check(status == rr::Status::InvalidArgument, "invalid coverage rejected");
}

void testCheckpointResumeMatchesFullRun() {
    SyntheticData data = makeContaminatedData(90, 3, 30, 510053);
    rr::Options options;
    options.seed_budget = 40;
    options.max_refinements = 12;

    rr::Result full;
    rr::Status status = rr::fitRobustLinear(
        data.X.data(), data.n, data.d, data.y.data(), options, full);
    check(status == rr::Status::Ok, "checkpoint test full fit");

    rr::RobustFitSession partial(data.X.data(), data.n, data.d, data.y.data(),
                                 options);
    check(partial.initialize() == rr::Status::Ok, "partial session initialize");
    for (int i = 0; i < 7; ++i) {
        check(partial.runNextSeed(), "partial seed step advances");
    }
    rr::CheckpointState state = partial.checkpointState();
    const std::string checkpoint_path =
        (std::filesystem::temp_directory_path() / "rr-test-checkpoint.rrcp")
            .string();
    std::filesystem::remove(checkpoint_path);
    check(rr::writeCheckpoint(checkpoint_path, state) == rr::Status::Ok,
          "checkpoint write");

    rr::CheckpointState loaded;
    check(rr::readCheckpoint(checkpoint_path, loaded) == rr::Status::Ok,
          "checkpoint read");

    rr::RobustFitSession resumed(data.X.data(), data.n, data.d, data.y.data(),
                                 options);
    check(resumed.initialize() == rr::Status::Ok, "resumed session initialize");
    check(resumed.restoreCheckpointState(loaded) == rr::Status::Ok,
          "checkpoint restore matches input and options");
    while (resumed.runNextSeed()) {
    }
    rr::Result recovered;
    resumed.finish(recovered);

    check(recovered.status == rr::Status::Ok, "resumed finish");
    check(recovered.coefficients == full.coefficients,
          "resumed coefficients match uninterrupted run");
    check(recovered.inlier_indices == full.inlier_indices,
          "resumed inlier set matches uninterrupted run");
    check(recovered.objective == full.objective,
          "resumed objective matches uninterrupted run");
    check(recovered.selected_seed == full.selected_seed,
          "resumed selected seed matches");
    std::filesystem::remove(checkpoint_path);
}

} // namespace

int main() {
    testHighContaminationAndDeterminism();
    testAffineScaleAndDuplicates();
    testEmptyAndInvalidInputs();
    testCheckpointResumeMatchesFullRun();

    std::cout << "robust regression checks: " << checks
              << ", failures: " << failures << '\n';
    if (failures != 0) {
        return 1;
    }
    std::cout << "ALL_ROBUST_TESTS_PASSED\n";
    return 0;
}
