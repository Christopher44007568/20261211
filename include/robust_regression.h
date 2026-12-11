#ifndef ROBUST_REGRESSION_H
#define ROBUST_REGRESSION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rr {

inline constexpr int kVersionMajor = 1;
inline constexpr int kVersionMinor = 0;
inline constexpr int kVersionPatch = 0;

enum class Status : int {
    Ok = 0,
    EmptyMatrix = 1,
    InvalidArgument = 2,
    NonFiniteInput = 3,
    RankDeficient = 4,
    CheckpointError = 5,
    InternalError = 6,
};

const char* statusName(Status status);

struct Options {
    // Fraction of observations retained by the trimmed squared-error objective.
    // The count is fixed before search and is never changed to accommodate failures.
    double coverage_fraction = 0.50;

    // Maximum number of deterministic elemental starts evaluated.
    // Small problems enumerate every d-point subset when that count is bounded.
    int seed_budget = 16;

    // Short C-step budget used while ranking deterministic starts.
    int max_refinements = 2;

    // Full C-step budget for polishing the best ranked candidate.
    int polish_rounds = 24;

    // Relative coefficient convergence check used only as a safety stop.
    double coefficient_tolerance = 1.0e-12;

    // Return raw residuals in Result::residuals.
    bool return_residuals = false;
};

struct Result {
    Status status = Status::Ok;
    std::string message;

    int n = 0;
    int d = 0;
    int h = 0;

    std::vector<double> coefficients;

    // Sorted original row indices of the fixed-size inlier set.
    std::vector<int> inlier_indices;

    // Length n, with 1 exactly at Result::inlier_indices.
    std::vector<std::uint8_t> inlier_mask;

    // Sum of the h smallest squared residuals at the final coefficients.
    double objective = 0.0;
    double objective_mean = 0.0;

    // MAD-based scale of the selected residuals and the fixed diagnostic cutoff.
    double robust_scale = 0.0;
    double diagnostic_threshold = 0.0;
    bool scale_floor_used = false;

    int seeds_evaluated = 0;
    int selected_seed = -1;
    int max_cstep_rounds = 0;
    int total_cstep_rounds = 0;

    // Approximate bytes owned by the solver's transient and result arrays.
    std::size_t auxiliary_bytes = 0;

    std::vector<double> residuals;
};

// Fit row-major X[n * d] against y[n]. The input buffers are read-only.
// An empty n==0 matrix is a handled EmptyMatrix result rather than a crash.
Status fitRobustLinear(const double* X, int n, int d, const double* y,
                       const Options& options, Result& result);

std::uint64_t inputFingerprint(const double* X, int n, int d, const double* y);

struct CheckpointState {
    std::uint32_t magic = 0x52524350u; // "RCPR"
    std::uint32_t version = 1;
    std::uint64_t fingerprint = 0;
    int n = 0;
    int d = 0;
    Options options;

    int next_seed = 0;
    bool completed = false;
    bool has_best = false;
    int selected_seed = -1;
    double best_objective = 0.0;
    std::vector<double> best_coefficients;
    std::vector<std::uint8_t> best_inlier;
    std::vector<int> best_inlier_indices;
    int max_cstep_rounds = 0;
    int total_cstep_rounds = 0;
};

Status writeCheckpoint(const std::string& path, const CheckpointState& state);
Status readCheckpoint(const std::string& path, CheckpointState& state);

// Deterministic resumable search used by the command-line recovery path and tests.
class RobustFitSession {
public:
    RobustFitSession(const double* X, int n, int d, const double* y,
                     Options options);

    Status initialize();
    int seedCount() const;
    bool runNextSeed();
    void finish(Result& result) const;

    CheckpointState checkpointState() const;
    Status restoreCheckpointState(const CheckpointState& state);

private:
    struct Candidate {
        std::vector<double> beta;
        std::vector<int> inliers;
        double objective = 0.0;
        long double objective_ld = 0.0L;
        int seed_index = -1;
        int rounds = 0;
    };

    const double* X_;
    const double* y_;
    int n_;
    int d_;
    Options options_;

    int h_ = 0;
    std::vector<std::vector<int>> seeds_;
    int next_seed_ = 0;
    bool initialized_ = false;
    bool has_best_ = false;
    Candidate best_;
    int max_rounds_ = 0;
    int total_rounds_ = 0;

    Status evaluateSeed(const std::vector<int>& seed, int seed_index,
                          Candidate& candidate) const;
    Status refineCandidate(Candidate& candidate, int max_rounds) const;
    void considerCandidate(Candidate candidate);
};

} // namespace rr

#endif
