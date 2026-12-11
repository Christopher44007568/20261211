#include "robust_regression.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace rr {
namespace {

constexpr long double kMadhScale = 1.4826022185056020458814337392L;
constexpr long double kTieTolerance = 1.0e-18L;

bool finiteDouble(double value) {
    return std::isfinite(value);
}

bool allFinite(const double* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!finiteDouble(values[i])) {
            return false;
        }
    }
    return true;
}

std::uint64_t fnv1a64(const void* data, std::size_t bytes) {
    const auto* bytes_ptr = static_cast<const unsigned char*>(data);
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= static_cast<std::uint64_t>(bytes_ptr[i]);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

unsigned long long binomialSaturated(int n, int k) {
    if (k < 0 || k > n || n < 0) {
        return 0;
    }
    k = std::min(k, n - k);
    unsigned long long result = 1;
    for (int i = 1; i <= k; ++i) {
        unsigned __int128 next =
            static_cast<unsigned __int128>(result) *
            static_cast<unsigned long long>(n - k + i);
        next /= static_cast<unsigned long long>(i);
        if (next > std::numeric_limits<unsigned long long>::max()) {
            return std::numeric_limits<unsigned long long>::max();
        }
        result = static_cast<unsigned long long>(next);
    }
    return result;
}

void unrankCombination(int n, int k, unsigned long long rank,
                      std::vector<int>& combination) {
    combination.resize(static_cast<std::size_t>(k));
    int first = 0;
    for (int position = 0; position < k; ++position) {
        bool found = false;
        for (int value = first; value < n; ++value) {
            unsigned long long count =
                binomialSaturated(n - value - 1, k - position - 1);
            if (rank >= count) {
                rank -= count;
            } else {
                combination[static_cast<std::size_t>(position)] = value;
                first = value + 1;
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::logic_error("combination rank is out of range");
        }
    }
}

void buildSeedPlan(int n, int d, int budget,
                   std::vector<std::vector<int>>& seeds) {
    seeds.clear();
    const unsigned long long total_combinations =
        binomialSaturated(n, d);

    if (total_combinations <= static_cast<unsigned long long>(budget) &&
        total_combinations < std::numeric_limits<int>::max()) {
        std::vector<int> current(static_cast<std::size_t>(d));
        for (int i = 0; i < d; ++i) {
            current[static_cast<std::size_t>(i)] = i;
        }
        while (true) {
            seeds.push_back(current);
            int increment = d - 1;
            while (increment >= 0 &&
                   current[static_cast<std::size_t>(increment)] ==
                       n - d + increment) {
                --increment;
            }
            if (increment < 0) {
                break;
            }
            ++current[static_cast<std::size_t>(increment)];
            for (int j = increment + 1; j < d; ++j) {
                current[static_cast<std::size_t>(j)] =
                    current[static_cast<std::size_t>(j - 1)] + 1;
            }
        }
        return;
    }

    seeds.reserve(static_cast<std::size_t>(budget));
    const int family_size = (budget + 2) / 3;

    for (int seed_index = 0; seed_index < budget; ++seed_index) {
        const int family = seed_index % 3;
        const int q = seed_index / 3;
        std::vector<int> seed;

        if (family == 0) {
            const int pool_size = std::min(n, std::max(4 * d, 24));
            const unsigned long long combinations =
                binomialSaturated(pool_size, d);
            unsigned long long rank = 0;
            if (combinations <= static_cast<unsigned long long>(family_size)) {
                rank = static_cast<unsigned long long>(
                    q % std::max(1, static_cast<int>(combinations)));
            } else {
                rank = static_cast<unsigned long long>(
                    static_cast<unsigned __int128>(q) * combinations /
                    static_cast<unsigned long long>(std::max(1, family_size)));
            }
            std::vector<int> pool_combination;
            unrankCombination(pool_size, d, rank, pool_combination);
            seed.resize(static_cast<std::size_t>(d));
            for (int j = 0; j < d; ++j) {
                const int pool_position = pool_combination[static_cast<std::size_t>(j)];
                if (pool_size == 1) {
                    seed[static_cast<std::size_t>(j)] = 0;
                } else {
                    seed[static_cast<std::size_t>(j)] =
                        static_cast<int>(
                            static_cast<long long>(pool_position) * (n - 1) /
                            (pool_size - 1));
                }
            }
        } else if (family == 1) {
            seed.resize(static_cast<std::size_t>(d));
            const int start = (q * 37 + 11) % n;
            for (int j = 0; j < d; ++j) {
                const int offset =
                    static_cast<int>(static_cast<long long>(j) * n / d);
                seed[static_cast<std::size_t>(j)] = (start + offset) % n;
            }
        } else {
            const int pool_size = std::min(n, std::max(2 * d + 4, 16));
            const unsigned long long combinations =
                binomialSaturated(pool_size, d);
            const unsigned long long rank =
                static_cast<unsigned long long>(q) %
                std::max<unsigned long long>(1, combinations);
            std::vector<int> pool_combination;
            unrankCombination(pool_size, d, rank, pool_combination);
            seed = pool_combination;
        }

        std::sort(seed.begin(), seed.end());
        seed.erase(std::unique(seed.begin(), seed.end()), seed.end());
        if (static_cast<int>(seed.size()) == d) {
            seeds.push_back(std::move(seed));
        }
    }
}

bool solveOlsRows(const double* X, const double* y, int d,
                  const std::vector<int>& rows, std::vector<double>& beta) {
    const int m = static_cast<int>(rows.size());
    if (d <= 0 || m < d) {
        return false;
    }

    std::vector<double> column_scale(static_cast<std::size_t>(d), 0.0);
    for (int row_index : rows) {
        for (int j = 0; j < d; ++j) {
            column_scale[static_cast<std::size_t>(j)] = std::max(
                column_scale[static_cast<std::size_t>(j)],
                std::abs(X[static_cast<std::size_t>(row_index) * d + j]));
        }
    }
    for (int j = 0; j < d; ++j) {
        if (column_scale[static_cast<std::size_t>(j)] == 0.0) {
            column_scale[static_cast<std::size_t>(j)] = 1.0;
        }
    }

    // Augmented normal equations [X_scaled^T X_scaled | X_scaled^T y].
    // long double accumulation keeps scale changes and repeated C-steps stable.
    std::vector<long double> matrix(
        static_cast<std::size_t>(d) * (d + 1), 0.0L);
    for (int row_index : rows) {
        std::vector<long double> scaled_x(static_cast<std::size_t>(d));
        for (int j = 0; j < d; ++j) {
            scaled_x[static_cast<std::size_t>(j)] =
                static_cast<long double>(
                    X[static_cast<std::size_t>(row_index) * d + j]) /
                static_cast<long double>(
                    column_scale[static_cast<std::size_t>(j)]);
        }
        const long double target = static_cast<long double>(y[row_index]);
        for (int j = 0; j < d; ++j) {
            const long double xj = scaled_x[static_cast<std::size_t>(j)];
            for (int k = 0; k < d; ++k) {
                matrix[static_cast<std::size_t>(j) * (d + 1) + k] +=
                    xj * scaled_x[static_cast<std::size_t>(k)];
            }
            matrix[static_cast<std::size_t>(j) * (d + 1) + d] += xj * target;
        }
    }

    long double matrix_scale = 1.0L;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            matrix_scale = std::max(
                matrix_scale,
                std::abs(matrix[static_cast<std::size_t>(i) * (d + 1) + j]));
        }
    }
    const long double pivot_tolerance = 1.0e-18L * matrix_scale;

    for (int col = 0; col < d; ++col) {
        int pivot_row = col;
        long double pivot_value = std::abs(
            matrix[static_cast<std::size_t>(col) * (d + 1) + col]);
        for (int row = col + 1; row < d; ++row) {
            const long double value = std::abs(
                matrix[static_cast<std::size_t>(row) * (d + 1) + col]);
            if (value > pivot_value) {
                pivot_value = value;
                pivot_row = row;
            }
        }
        if (pivot_value < pivot_tolerance) {
            return false;
        }
        if (pivot_row != col) {
            for (int j = col; j <= d; ++j) {
                std::swap(
                    matrix[static_cast<std::size_t>(col) * (d + 1) + j],
                    matrix[static_cast<std::size_t>(pivot_row) * (d + 1) + j]);
            }
        }

        const long double pivot =
            matrix[static_cast<std::size_t>(col) * (d + 1) + col];
        for (int row = col + 1; row < d; ++row) {
            const long double factor =
                matrix[static_cast<std::size_t>(row) * (d + 1) + col] / pivot;
            if (factor == 0.0L) {
                continue;
            }
            matrix[static_cast<std::size_t>(row) * (d + 1) + col] = 0.0L;
            for (int j = col + 1; j <= d; ++j) {
                matrix[static_cast<std::size_t>(row) * (d + 1) + j] -=
                    factor *
                    matrix[static_cast<std::size_t>(col) * (d + 1) + j];
            }
        }
    }

    std::vector<long double> scaled_beta(static_cast<std::size_t>(d));
    for (int row = d - 1; row >= 0; --row) {
        long double value =
            matrix[static_cast<std::size_t>(row) * (d + 1) + d];
        for (int j = row + 1; j < d; ++j) {
            value -=
                matrix[static_cast<std::size_t>(row) * (d + 1) + j] *
                scaled_beta[static_cast<std::size_t>(j)];
        }
        const long double diagonal =
            matrix[static_cast<std::size_t>(row) * (d + 1) + row];
        if (std::abs(diagonal) < pivot_tolerance) {
            return false;
        }
        scaled_beta[static_cast<std::size_t>(row)] = value / diagonal;
    }

    beta.resize(static_cast<std::size_t>(d));
    for (int j = 0; j < d; ++j) {
        beta[static_cast<std::size_t>(j)] = static_cast<double>(
            scaled_beta[static_cast<std::size_t>(j)] /
            static_cast<long double>(column_scale[static_cast<std::size_t>(j)]));
        if (!finiteDouble(beta[static_cast<std::size_t>(j)])) {
            return false;
        }
    }
    return true;
}

void computeResiduals(const double* X, const double* y, int n, int d,
                      const std::vector<double>& beta,
                      std::vector<double>& residuals) {
    residuals.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        long double prediction = 0.0L;
        for (int j = 0; j < d; ++j) {
            prediction +=
                static_cast<long double>(
                    X[static_cast<std::size_t>(i) * d + j]) *
                static_cast<long double>(beta[static_cast<std::size_t>(j)]);
        }
        residuals[static_cast<std::size_t>(i)] = static_cast<double>(
            static_cast<long double>(y[i]) - prediction);
    }
}

void selectSmallestScores(const std::vector<double>& scores, int h,
                              std::vector<int>& order) {
    const int n = static_cast<int>(scores.size());
    order.resize(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);

    auto compare = [&](int left, int right) {
        const double left_score = scores[static_cast<std::size_t>(left)];
        const double right_score = scores[static_cast<std::size_t>(right)];
        if (left_score != right_score) {
            return left_score < right_score;
        }
        return left < right;
    };

    if (h >= n) {
        std::sort(order.begin(), order.end(), compare);
    } else {
        // nth_element gives exactly the fixed-order first h members in linear
        // average time. The caller canonicalizes the selected row numbers.
        std::nth_element(order.begin(), order.begin() + h, order.end(), compare);
    }
}

long double trimmedObjective(const std::vector<double>& residuals,
                             const std::vector<int>& order, int h) {
    long double sum = 0.0L;
    long double compensation = 0.0L;
    for (int k = 0; k < h; ++k) {
        const int index = order[static_cast<std::size_t>(k)];
        const long double value =
            static_cast<long double>(residuals[static_cast<std::size_t>(index)]);
        const long double adjusted = value - compensation;
        const long double next_sum = sum + adjusted;
        compensation = (next_sum - sum) - adjusted;
        sum = next_sum;
    }
    return sum;
}

double medianLongDouble(std::vector<long double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return static_cast<double>(values[middle]);
    }
    return static_cast<double>((values[middle - 1] + values[middle]) / 2.0L);
}

Status fitZeroColumns(const double* y, int n, const Options& options,
                      Result& result) {
    if (!allFinite(y, static_cast<std::size_t>(n))) {
        result.status = Status::NonFiniteInput;
        result.message = "target contains NaN or infinity";
        return Status::NonFiniteInput;
    }
    if (!(options.coverage_fraction > 0.0 &&
          options.coverage_fraction <= 1.0)) {
        result.status = Status::InvalidArgument;
        result.message = "coverage_fraction must be in (0, 1]";
        return Status::InvalidArgument;
    }

    int h = static_cast<int>(std::ceil(options.coverage_fraction * n - 1.0e-12));
    h = std::max(1, std::min(n, h));

    std::vector<double> residuals(n);
    for (int i = 0; i < n; ++i) {
        residuals[static_cast<std::size_t>(i)] = y[i] * y[i];
    }
    std::vector<int> order;
    selectSmallestScores(residuals, h, order);
    const long double objective = trimmedObjective(residuals, order, h);

    result.status = Status::Ok;
    result.n = n;
    result.d = 0;
    result.h = h;
    result.coefficients.clear();
    result.inlier_indices.assign(order.begin(), order.begin() + h);
    result.inlier_mask.assign(static_cast<std::size_t>(n), 0);
    for (int index : result.inlier_indices) {
        result.inlier_mask[static_cast<std::size_t>(index)] = 1;
    }
    result.objective = static_cast<double>(objective);
    result.objective_mean = result.objective / static_cast<double>(h);
    result.seeds_evaluated = 1;
    result.selected_seed = 0;
    std::sort(result.inlier_indices.begin(), result.inlier_indices.end());

    std::vector<long double> selected_residuals;
    selected_residuals.reserve(static_cast<std::size_t>(h));
    for (int index : result.inlier_indices) {
        selected_residuals.push_back(
            static_cast<long double>(residuals[static_cast<std::size_t>(index)]));
    }
    const double median_residual = medianLongDouble(selected_residuals);
    std::vector<long double> deviations;
    deviations.reserve(selected_residuals.size());
    for (long double value : selected_residuals) {
        deviations.push_back(std::abs(value - static_cast<long double>(median_residual)));
    }
    const double mad = medianLongDouble(deviations);
    result.robust_scale = static_cast<double>(kMadhScale * static_cast<long double>(mad));
    result.diagnostic_threshold = 3.0 * result.robust_scale;
    result.auxiliary_bytes =
        static_cast<std::size_t>(n) * sizeof(double) +
        static_cast<std::size_t>(n) * sizeof(int) +
        static_cast<std::size_t>(h) * sizeof(int) +
        static_cast<std::size_t>(n) * sizeof(std::uint8_t);
    if (options.return_residuals) {
        result.residuals = residuals;
    }
    return Status::Ok;
}

} // namespace

const char* statusName(Status status) {
    switch (status) {
    case Status::Ok: return "ok";
    case Status::EmptyMatrix: return "empty_matrix";
    case Status::InvalidArgument: return "invalid_argument";
    case Status::NonFiniteInput: return "non_finite_input";
    case Status::RankDeficient: return "rank_deficient";
    case Status::CheckpointError: return "checkpoint_error";
    case Status::InternalError: return "internal_error";
    }
    return "unknown";
}

std::uint64_t inputFingerprint(const double* X, int n, int d, const double* y) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    if (X != nullptr && n > 0 && d > 0) {
        hash ^= fnv1a64(X, static_cast<std::size_t>(n) * d * sizeof(double));
        hash *= 0x100000001b3ULL;
    }
    if (y != nullptr && n > 0) {
        hash ^= fnv1a64(y, static_cast<std::size_t>(n) * sizeof(double));
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

RobustFitSession::RobustFitSession(const double* X, int n, int d,
                                    const double* y, Options options)
    : X_(X), y_(y), n_(n), d_(d), options_(options) {}

Status RobustFitSession::initialize() {
    if (n_ < 0 || d_ < 0 || (n_ > 0 && (X_ == nullptr || y_ == nullptr))) {
        return Status::InvalidArgument;
    }
    if (n_ == 0 || d_ == 0) {
        return Status::InvalidArgument;
    }
    if (!allFinite(X_, static_cast<std::size_t>(n_) * d_) ||
        !allFinite(y_, static_cast<std::size_t>(n_))) {
        return Status::NonFiniteInput;
    }
    if (n_ < d_) {
        return Status::RankDeficient;
    }
    if (!(options_.coverage_fraction > 0.0 &&
          options_.coverage_fraction <= 1.0) ||
        options_.seed_budget < 1 || options_.seed_budget > 100000 ||
        options_.max_refinements < 0 || options_.max_refinements > 256 ||
        options_.polish_rounds < 0 || options_.polish_rounds > 1000 ||
        !std::isfinite(options_.coefficient_tolerance) ||
        options_.coefficient_tolerance <= 0.0) {
        return Status::InvalidArgument;
    }

    h_ = static_cast<int>(
        std::ceil(options_.coverage_fraction * n_ - 1.0e-12));
    h_ = std::max(d_, std::min(n_, h_));
    buildSeedPlan(n_, d_, options_.seed_budget, seeds_);
    initialized_ = true;
    return Status::Ok;
}

int RobustFitSession::seedCount() const {
    return static_cast<int>(seeds_.size());
}

bool RobustFitSession::runNextSeed() {
    if (!initialized_ || next_seed_ >= static_cast<int>(seeds_.size())) {
        return false;
    }
    const int index = next_seed_++;
    Candidate candidate;
    if (evaluateSeed(seeds_[static_cast<std::size_t>(index)], index, candidate) ==
        Status::Ok) {
        considerCandidate(std::move(candidate));
    }
    return true;
}

Status RobustFitSession::refineCandidate(Candidate& candidate,
                                        int max_rounds) const {
    std::vector<double> scores;
    std::vector<int> order;
    std::vector<int> previous_set;
    int rounds = 0;

    for (int iteration = 0; iteration < max_rounds; ++iteration) {
        computeResiduals(X_, y_, n_, d_, candidate.beta, scores);
        for (double& value : scores) {
            value *= value;
        }
        selectSmallestScores(scores, h_, order);
        std::vector<int> current_set(order.begin(), order.begin() + h_);
        std::sort(current_set.begin(), current_set.end());
        const long double objective = trimmedObjective(scores, order, h_);
        rounds = iteration + 1;

        if (iteration > 0 && current_set == previous_set) {
            candidate.inliers = std::move(current_set);
            candidate.objective_ld = objective;
            candidate.objective = static_cast<double>(objective);
            candidate.rounds = rounds;
            return Status::Ok;
        }
        previous_set = current_set;

        std::vector<double> next_beta;
        if (!solveOlsRows(X_, y_, d_, current_set, next_beta)) {
            return Status::RankDeficient;
        }
        candidate.beta = std::move(next_beta);
    }

    computeResiduals(X_, y_, n_, d_, candidate.beta, scores);
    for (double& value : scores) {
        value *= value;
    }
    selectSmallestScores(scores, h_, order);
    candidate.inliers.assign(order.begin(), order.begin() + h_);
    std::sort(candidate.inliers.begin(), candidate.inliers.end());
    candidate.objective_ld = trimmedObjective(scores, order, h_);
    candidate.objective = static_cast<double>(candidate.objective_ld);
    candidate.rounds = rounds;
    return Status::Ok;
}

Status RobustFitSession::evaluateSeed(const std::vector<int>& seed,
                                      int seed_index,
                                      Candidate& candidate) const {
    std::vector<double> beta;
    if (!solveOlsRows(X_, y_, d_, seed, beta)) {
        return Status::RankDeficient;
    }
    candidate.seed_index = seed_index;
    candidate.beta = std::move(beta);
    return refineCandidate(candidate, options_.max_refinements);
}

void RobustFitSession::considerCandidate(Candidate candidate) {
    total_rounds_ += candidate.rounds;
    max_rounds_ = std::max(max_rounds_, candidate.rounds);
    bool better = !has_best_;
    if (has_best_) {
        const long double scale =
            std::max(1.0L, std::abs(best_.objective_ld));
        const long double difference =
            candidate.objective_ld - best_.objective_ld;
        if (difference < -kTieTolerance * scale) {
            better = true;
        } else if (difference > kTieTolerance * scale) {
            better = false;
        } else if (candidate.inliers != best_.inliers) {
            better = candidate.inliers < best_.inliers;
        } else {
            better = candidate.beta < best_.beta;
        }
    }
    if (better) {
        best_ = std::move(candidate);
        has_best_ = true;
    }
}

void RobustFitSession::finish(Result& result) const {
    if (!initialized_ || !has_best_) {
        result.status = Status::RankDeficient;
        result.message = "no deterministic seed produced a full-rank fit";
        return;
    }

    Candidate polished = best_;
    Status polish_status = refineCandidate(polished, options_.polish_rounds);
    const Candidate& chosen =
        polish_status == Status::Ok ? polished : best_;
    const int polish_rounds_used =
        polish_status == Status::Ok ? polished.rounds : 0;

    std::vector<double> residuals;
    computeResiduals(X_, y_, n_, d_, chosen.beta, residuals);

    result.status = Status::Ok;
    result.message.clear();
    result.n = n_;
    result.d = d_;
    result.h = h_;
    result.coefficients = chosen.beta;
    result.inlier_indices = chosen.inliers;
    std::sort(result.inlier_indices.begin(), result.inlier_indices.end());
    result.inlier_mask.assign(static_cast<std::size_t>(n_), 0);
    for (int index : result.inlier_indices) {
        result.inlier_mask[static_cast<std::size_t>(index)] = 1;
    }
    result.objective = chosen.objective;
    result.objective_mean = chosen.objective / static_cast<double>(h_);
    result.seeds_evaluated = next_seed_;
    result.selected_seed = chosen.seed_index;
    result.max_cstep_rounds = std::max(max_rounds_, polish_rounds_used);
    result.total_cstep_rounds = total_rounds_ + polish_rounds_used;

    std::vector<long double> selected_residuals;
    selected_residuals.reserve(static_cast<std::size_t>(h_));
    for (int index : result.inlier_indices) {
        selected_residuals.push_back(
            static_cast<long double>(residuals[static_cast<std::size_t>(index)]));
    }
    const double median_residual = medianLongDouble(selected_residuals);
    std::vector<long double> deviations;
    deviations.reserve(selected_residuals.size());
    for (long double value : selected_residuals) {
        deviations.push_back(
            std::abs(value - static_cast<long double>(median_residual)));
    }
    const double mad = medianLongDouble(deviations);
    result.robust_scale =
        static_cast<double>(kMadhScale * static_cast<long double>(mad));
    result.diagnostic_threshold = 3.0 * result.robust_scale;
    result.scale_floor_used = false;

    std::size_t auxiliary_bytes =
        static_cast<std::size_t>(n_) * sizeof(double) +
        static_cast<std::size_t>(n_) * sizeof(int) +
        static_cast<std::size_t>(n_) * sizeof(std::uint8_t) +
        static_cast<std::size_t>(h_) * sizeof(int) +
        static_cast<std::size_t>(d_) * sizeof(double) +
        static_cast<std::size_t>(d_) * (d_ + 1) * sizeof(long double) +
        seeds_.size() * sizeof(std::vector<int>);
    for (const auto& seed : seeds_) {
        auxiliary_bytes += seed.size() * sizeof(int);
    }
    result.auxiliary_bytes = auxiliary_bytes;

    if (options_.return_residuals) {
        result.residuals = std::move(residuals);
    }
}

CheckpointState RobustFitSession::checkpointState() const {
    CheckpointState state;
    state.fingerprint = inputFingerprint(X_, n_, d_, y_);
    state.n = n_;
    state.d = d_;
    state.options = options_;
    state.next_seed = next_seed_;
    state.completed = next_seed_ >= static_cast<int>(seeds_.size());
    state.has_best = has_best_;
    state.selected_seed = best_.seed_index;
    state.best_objective = best_.objective;
    state.best_coefficients = best_.beta;
    state.best_inlier.assign(static_cast<std::size_t>(n_), 0);
    for (int index : best_.inliers) {
        state.best_inlier[static_cast<std::size_t>(index)] = 1;
    }
    state.best_inlier_indices = best_.inliers;
    state.max_cstep_rounds = max_rounds_;
    state.total_cstep_rounds = total_rounds_;
    return state;
}

Status RobustFitSession::restoreCheckpointState(const CheckpointState& state) {
    if (!initialized_) {
        return Status::InternalError;
    }
    if (state.fingerprint != inputFingerprint(X_, n_, d_, y_) ||
        state.n != n_ || state.d != d_ ||
        state.options.coverage_fraction != options_.coverage_fraction ||
        state.options.seed_budget != options_.seed_budget ||
        state.options.max_refinements != options_.max_refinements ||
        state.options.polish_rounds != options_.polish_rounds ||
        state.options.coefficient_tolerance != options_.coefficient_tolerance ||
        state.options.return_residuals != options_.return_residuals) {
        return Status::CheckpointError;
    }
    if (state.next_seed < 0 || state.next_seed > static_cast<int>(seeds_.size()) ||
        state.best_coefficients.size() != static_cast<std::size_t>(d_) ||
        state.best_inlier.size() != static_cast<std::size_t>(n_) ||
        state.best_inlier_indices.size() != static_cast<std::size_t>(h_)) {
        return Status::CheckpointError;
    }

    next_seed_ = state.next_seed;
    max_rounds_ = state.max_cstep_rounds;
    total_rounds_ = state.total_cstep_rounds;
    has_best_ = state.has_best;
    if (has_best_) {
        best_.beta = state.best_coefficients;
        best_.inliers = state.best_inlier_indices;
        best_.objective = state.best_objective;
        best_.objective_ld = static_cast<long double>(state.best_objective);
        best_.seed_index = state.selected_seed;
        best_.rounds = 0;
    }
    return Status::Ok;
}

Status fitRobustLinear(const double* X, int n, int d, const double* y,
                       const Options& options, Result& result) {
    result = Result{};
    if (n < 0 || d < 0 || (n > 0 && y == nullptr) ||
        (n > 0 && d > 0 && X == nullptr)) {
        result.status = Status::InvalidArgument;
        result.message = "invalid dimensions or null input buffer";
        return Status::InvalidArgument;
    }
    if (!(options.coverage_fraction > 0.0 &&
          options.coverage_fraction <= 1.0) ||
        options.seed_budget < 1 || options.seed_budget > 100000 ||
        options.max_refinements < 0 || options.max_refinements > 256 ||
        !std::isfinite(options.coefficient_tolerance) ||
        options.coefficient_tolerance <= 0.0) {
        result.status = Status::InvalidArgument;
        result.message = "invalid robust regression options";
        return Status::InvalidArgument;
    }

    if (n == 0) {
        result.status = Status::EmptyMatrix;
        result.message = "empty observation matrix";
        result.n = 0;
        result.d = d;
        return Status::EmptyMatrix;
    }
    if (!allFinite(y, static_cast<std::size_t>(n)) ||
        (d > 0 && !allFinite(X, static_cast<std::size_t>(n) * d))) {
        result.status = Status::NonFiniteInput;
        result.message = "input contains NaN or infinity";
        return Status::NonFiniteInput;
    }
    if (d == 0) {
        return fitZeroColumns(y, n, options, result);
    }
    if (n < d) {
        result.status = Status::RankDeficient;
        result.message = "fewer observations than coefficients";
        return Status::RankDeficient;
    }

    RobustFitSession session(X, n, d, y, options);
    Status status = session.initialize();
    if (status != Status::Ok) {
        result.status = status;
        result.message = statusName(status);
        return status;
    }
    while (session.runNextSeed()) {
    }
    session.finish(result);
    return result.status;
}

namespace {

class CheckpointWriter {
public:
    explicit CheckpointWriter(std::ofstream& stream) : stream_(stream) {}

    void writePod(const void* value, std::size_t size) {
        stream_.write(static_cast<const char*>(value),
                      static_cast<std::streamsize>(size));
        if (!stream_) {
            throw std::runtime_error("failed writing checkpoint");
        }
    }

    template <typename T>
    void writeValue(const T& value) {
        writePod(&value, sizeof(T));
    }

    void writeBytes(const std::vector<double>& values) {
        const std::uint64_t size = static_cast<std::uint64_t>(values.size());
        writeValue(size);
        if (size != 0) {
            writePod(values.data(), size * sizeof(double));
        }
    }

    void writeBytes(const std::vector<std::uint8_t>& values) {
        const std::uint64_t size = static_cast<std::uint64_t>(values.size());
        writeValue(size);
        if (size != 0) {
            writePod(values.data(), size * sizeof(std::uint8_t));
        }
    }

    void writeInts(const std::vector<int>& values) {
        const std::uint64_t size = static_cast<std::uint64_t>(values.size());
        writeValue(size);
        if (size != 0) {
            writePod(values.data(), size * sizeof(int));
        }
    }

private:
    std::ofstream& stream_;
};

class CheckpointReader {
public:
    explicit CheckpointReader(std::ifstream& stream) : stream_(stream) {}

    void readPod(void* value, std::size_t size) {
        stream_.read(static_cast<char*>(value),
                     static_cast<std::streamsize>(size));
        if (!stream_) {
            throw std::runtime_error("failed reading checkpoint");
        }
    }

    template <typename T>
    T readValue() {
        T value{};
        readPod(&value, sizeof(T));
        return value;
    }

    std::vector<double> readDoubles() {
        const std::uint64_t size = readValue<std::uint64_t>();
        std::vector<double> values(static_cast<std::size_t>(size));
        if (size != 0) {
            readPod(values.data(), size * sizeof(double));
        }
        return values;
    }

    std::vector<std::uint8_t> readBytes() {
        const std::uint64_t size = readValue<std::uint64_t>();
        std::vector<std::uint8_t> values(static_cast<std::size_t>(size));
        if (size != 0) {
            readPod(values.data(), size * sizeof(std::uint8_t));
        }
        return values;
    }

    std::vector<int> readInts() {
        const std::uint64_t size = readValue<std::uint64_t>();
        std::vector<int> values(static_cast<std::size_t>(size));
        if (size != 0) {
            readPod(values.data(), size * sizeof(int));
        }
        return values;
    }

private:
    std::ifstream& stream_;
};

} // namespace

Status writeCheckpoint(const std::string& path, const CheckpointState& state) {
    try {
        std::filesystem::path target(path);
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path());
        }
        const std::string temporary = path + ".tmp";
        {
            std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
            if (!stream) {
                return Status::CheckpointError;
            }
            CheckpointWriter writer(stream);
            writer.writeValue(state.magic);
            writer.writeValue(state.version);
            writer.writeValue(state.fingerprint);
            writer.writeValue(state.n);
            writer.writeValue(state.d);
            writer.writeValue(state.options.coverage_fraction);
            writer.writeValue(state.options.seed_budget);
            writer.writeValue(state.options.max_refinements);
            writer.writeValue(state.options.polish_rounds);
            writer.writeValue(state.options.coefficient_tolerance);
            writer.writeValue(static_cast<std::uint8_t>(
                state.options.return_residuals ? 1 : 0));
            writer.writeValue(state.next_seed);
            writer.writeValue(static_cast<std::uint8_t>(state.completed ? 1 : 0));
            writer.writeValue(static_cast<std::uint8_t>(state.has_best ? 1 : 0));
            writer.writeValue(state.selected_seed);
            writer.writeValue(state.best_objective);
            writer.writeBytes(state.best_coefficients);
            writer.writeBytes(state.best_inlier);
            writer.writeInts(state.best_inlier_indices);
            writer.writeValue(state.max_cstep_rounds);
            writer.writeValue(state.total_cstep_rounds);
            stream.flush();
            if (!stream) {
                return Status::CheckpointError;
            }
        }
        std::filesystem::rename(temporary, target);
        return Status::Ok;
    } catch (const std::exception&) {
        return Status::CheckpointError;
    }
}

Status readCheckpoint(const std::string& path, CheckpointState& state) {
    try {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return Status::CheckpointError;
        }
        CheckpointReader reader(stream);
        CheckpointState loaded;
        loaded.magic = reader.readValue<std::uint32_t>();
        loaded.version = reader.readValue<std::uint32_t>();
        loaded.fingerprint = reader.readValue<std::uint64_t>();
        loaded.n = reader.readValue<int>();
        loaded.d = reader.readValue<int>();
        loaded.options.coverage_fraction = reader.readValue<double>();
        loaded.options.seed_budget = reader.readValue<int>();
        loaded.options.max_refinements = reader.readValue<int>();
        loaded.options.polish_rounds = reader.readValue<int>();
        loaded.options.coefficient_tolerance = reader.readValue<double>();
        loaded.options.return_residuals = reader.readValue<std::uint8_t>() != 0;
        loaded.next_seed = reader.readValue<int>();
        loaded.completed = reader.readValue<std::uint8_t>() != 0;
        loaded.has_best = reader.readValue<std::uint8_t>() != 0;
        loaded.selected_seed = reader.readValue<int>();
        loaded.best_objective = reader.readValue<double>();
        loaded.best_coefficients = reader.readDoubles();
        loaded.best_inlier = reader.readBytes();
        loaded.best_inlier_indices = reader.readInts();
        loaded.max_cstep_rounds = reader.readValue<int>();
        loaded.total_cstep_rounds = reader.readValue<int>();
        if (!stream || loaded.magic != 0x52524350u || loaded.version != 1 ||
            loaded.n < 0 || loaded.d < 0 || loaded.next_seed < 0) {
            return Status::CheckpointError;
        }
        state = std::move(loaded);
        return Status::Ok;
    } catch (const std::exception&) {
        return Status::CheckpointError;
    }
}

} // namespace rr
