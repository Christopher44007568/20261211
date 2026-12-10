#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace psi {

enum class BinState : std::uint8_t {
    Occupied = 0,
    ReferenceEmpty = 1,
    CurrentEmpty = 2,
    BothEmpty = 3,
};

enum class BoundarySide : std::uint8_t {
    Left = 0,
    Right = 1,
};

struct BinDefinition {
    double lower = 0.0;
    double upper = 0.0;
    bool lower_inclusive = true;
    bool upper_inclusive = true;
    bool assignable = true;
};

struct BinReport {
    std::uint64_t reference_count = 0;
    std::uint64_t current_count = 0;
    double reference_share = 0.0;
    double current_share = 0.0;
    double contribution = 0.0;
    BinState state = BinState::BothEmpty;
};

struct PsiReport {
    double value = 0.0;
    std::uint64_t reference_count = 0;
    std::uint64_t current_count = 0;
    std::vector<BinReport> bins;
};

namespace detail {

inline bool finite_value(double value) noexcept {
    return std::isfinite(value);
}

inline std::size_t assign_fixed(double value, const std::vector<BinDefinition>& bins) {
    for (std::size_t i = 0; i < bins.size(); ++i) {
        const BinDefinition& bin = bins[i];
        if (!bin.assignable) {
            continue;
        }
        const bool above_lower = bin.lower_inclusive ? value >= bin.lower : value > bin.lower;
        const bool below_upper = bin.upper_inclusive ? value <= bin.upper : value < bin.upper;
        if (above_lower && below_upper) {
            return i;
        }
    }
    throw std::out_of_range("PSI value is outside the fixed bins");
}

inline double next_step(double value) noexcept {
    return std::nextafter(value, std::numeric_limits<double>::infinity());
}

}  // namespace detail

class FixedBins {
public:
    explicit FixedBins(std::vector<BinDefinition> bins)
        : FixedBins(std::move(bins), true) {}

private:
    static FixedBins for_reference_ranks(std::vector<BinDefinition> bins) {
        return FixedBins(std::move(bins), false);
    }

    FixedBins(std::vector<BinDefinition> bins, bool strict_boundaries)
        : bins_(std::move(bins)) {
        if (bins_.empty()) {
            throw std::invalid_argument("FixedBins requires at least one bin");
        }
        for (const BinDefinition& bin : bins_) {
            if ((bin.assignable &&
                 (!detail::finite_value(bin.lower) || !detail::finite_value(bin.upper))) ||
                bin.lower > bin.upper) {
                throw std::invalid_argument("Fixed bin boundaries must be finite and ordered");
            }
        }
        for (std::size_t i = 1; i < bins_.size(); ++i) {
            const BinDefinition& previous = bins_[i - 1];
            const BinDefinition& current = bins_[i];
            if (!strict_boundaries ||
                !previous.assignable || !current.assignable) {
                continue;
            }
            if (current.lower < previous.upper ||
                (current.lower == previous.upper &&
                 current.lower_inclusive && previous.upper_inclusive)) {
                throw std::invalid_argument("Fixed bins must not overlap");
            }
        }
    }

    friend class PsiModel;

public:
    std::size_t size() const noexcept { return bins_.size(); }
    const std::vector<BinDefinition>& definitions() const noexcept { return bins_; }

    std::size_t assign(double value) const {
        if (!detail::finite_value(value)) {
            throw std::invalid_argument("PSI values must be finite");
        }
        if (std::any_of(bins_.begin(), bins_.end(),
                        [](const BinDefinition& bin) { return !bin.assignable; })) {
            throw std::logic_error("This boundary set requires reference-rank assignment");
        }
        return detail::assign_fixed(value, bins_);
    }

private:
    std::vector<BinDefinition> bins_;
};

class QuantileBins {
public:
    QuantileBins(std::size_t bin_count, BoundarySide tie_side = BoundarySide::Right)
        : bin_count_(bin_count), tie_side_(tie_side) {
        if (bin_count_ == 0) {
            throw std::invalid_argument("QuantileBins requires at least one bin");
        }
    }

    std::size_t size() const noexcept { return bin_count_; }
    BoundarySide tie_side() const noexcept { return tie_side_; }

private:
    std::size_t bin_count_;
    BoundarySide tie_side_;
};

class DistributionAccumulator {
public:
    explicit DistributionAccumulator(std::size_t bin_count)
        : counts_(bin_count, 0) {
        if (bin_count == 0) {
            throw std::invalid_argument("DistributionAccumulator requires at least one bin");
        }
    }

    void add(std::size_t bin_index, std::uint64_t weight = 1) {
        if (bin_index >= counts_.size()) {
            throw std::out_of_range("Bin index is outside the accumulator");
        }
        const std::uint64_t current = counts_[bin_index];
        if (weight > std::numeric_limits<std::uint64_t>::max() - current) {
            throw std::overflow_error("PSI bin count overflow");
        }
        counts_[bin_index] = current + weight;
    }

    void merge(const DistributionAccumulator& other) {
        if (other.counts_.size() != counts_.size()) {
            throw std::invalid_argument("Accumulators must use the same bin count");
        }
        for (std::size_t i = 0; i < counts_.size(); ++i) {
            add(i, other.counts_[i]);
        }
    }

    std::uint64_t count(std::size_t bin_index) const {
        if (bin_index >= counts_.size()) {
            throw std::out_of_range("Bin index is outside the accumulator");
        }
        return counts_[bin_index];
    }

    std::uint64_t total() const noexcept {
        return std::accumulate(counts_.begin(), counts_.end(), std::uint64_t{0});
    }

    std::size_t bin_count() const noexcept { return counts_.size(); }

private:
    std::vector<std::uint64_t> counts_;
};

class PsiModel {
public:
    PsiModel(FixedBins bins, DistributionAccumulator reference)
        : fixed_(true),
          bin_count_(bins.size()),
          fixed_bins_(std::move(bins)),
          reference_(std::move(reference)) {
        validate_reference_shape();
    }

    PsiModel(QuantileBins bins, std::vector<double> reference_values)
        : fixed_(false),
          bin_count_(bins.size()),
          tie_side_(bins.tie_side()),
          reference_(bins.size()) {
        if (reference_values.empty()) {
            throw std::invalid_argument("PSI reference must not be empty");
        }
        for (double value : reference_values) {
            if (!detail::finite_value(value)) {
                throw std::invalid_argument("PSI values must be finite");
            }
        }

        std::sort(reference_values.begin(), reference_values.end());
        minimum_ = reference_values.front();
        maximum_ = reference_values.back();

        if (minimum_ == maximum_) {
            constant_ = true;
            fixed_bins_ = make_constant_bins(minimum_, bin_count_);
            for (std::size_t i = 0; i < reference_values.size(); ++i) {
                reference_.add(0);
            }
        } else {
            sorted_reference_ = reference_values;
            build_dynamic_bins(reference_values);
            for (double value : reference_values) {
                reference_.add(assign(value));
            }
        }
    }

    std::size_t bin_count() const noexcept { return bin_count_; }

    const std::vector<BinDefinition>& bin_definitions() const {
        return fixed_bins_.definitions();
    }

    const DistributionAccumulator& reference() const noexcept { return reference_; }

    std::size_t assign(double value) const {
        if (constant_) {
            if (!detail::finite_value(value)) {
                throw std::invalid_argument("PSI values must be finite");
            }
            return value == minimum_ ? 0 : bin_count_;
        }
        if (!fixed_ && (value < minimum_ || value > maximum_)) {
            return bin_count_;
        }
        if (!detail::finite_value(value)) {
            throw std::invalid_argument("PSI values must be finite");
        }
        if (!fixed_) {
            return assign_dynamic(value);
        }
        return fixed_bins_.assign(value);
    }

    DistributionAccumulator make_accumulator() const {
        return DistributionAccumulator(bin_count_);
    }

    void add(DistributionAccumulator& accumulator, double value) const {
        const std::size_t index = assign(value);
        if (index == bin_count_) {
            throw std::out_of_range("PSI value is outside the reference range");
        }
        accumulator.add(index);
    }

    void add_batch(DistributionAccumulator& accumulator,
                   const std::vector<double>& values) const {
        for (double value : values) {
            add(accumulator, value);
        }
    }

    void merge_into(DistributionAccumulator& target,
                    const DistributionAccumulator& batch) const {
        if (batch.bin_count() != bin_count_) {
            throw std::invalid_argument("Accumulators must use this model's bin count");
        }
        target.merge(batch);
    }

    PsiReport evaluate(const DistributionAccumulator& current) const {
        if (current.bin_count() != bin_count_) {
            throw std::invalid_argument("Current accumulator must use this model's bins");
        }

        const std::uint64_t reference_total = reference_.total();
        const std::uint64_t current_total = current.total();
        if (reference_total == 0 || current_total == 0) {
            throw std::invalid_argument("PSI evaluation requires non-empty distributions");
        }

        PsiReport report;
        report.reference_count = reference_total;
        report.current_count = current_total;
        report.bins.reserve(bin_count_);

        constexpr double epsilon = 0.0001;
        for (std::size_t i = 0; i < bin_count_; ++i) {
            const std::uint64_t reference_observed = reference_.count(i);
            const std::uint64_t current_observed = current.count(i);
            const double reference_share =
                static_cast<double>(reference_observed) /
                static_cast<double>(reference_total);
            const double current_share =
                static_cast<double>(current_observed) /
                static_cast<double>(current_total);
            const double adjusted_reference =
                std::max(reference_share, epsilon);
            const double adjusted_current = std::max(current_share, epsilon);

            BinState state = BinState::Occupied;
            if (reference_observed == 0 && current_observed == 0) {
                state = BinState::BothEmpty;
            } else if (reference_observed == 0) {
                state = BinState::ReferenceEmpty;
            } else if (current_observed == 0) {
                state = BinState::CurrentEmpty;
            }

            const double contribution =
                (current_share - reference_share) *
                std::log(adjusted_current / adjusted_reference);
            report.value += contribution;
            report.bins.push_back({
                reference_observed,
                current_observed,
                reference_share,
                current_share,
                contribution,
                state,
            });
        }
        return report;
    }

private:
    std::size_t assign_dynamic(double value) const {
        const auto boundary = std::lower_bound(
            dynamic_upper_bounds_.begin(),
            dynamic_upper_bounds_.end(),
            value
        );
        if (boundary != dynamic_upper_bounds_.end()) {
            const std::size_t candidate = static_cast<std::size_t>(
                boundary - dynamic_upper_bounds_.begin()
            );
            if (dynamic_assignable_[candidate] &&
                !dynamic_rank_split_boundary_[candidate]) {
                return candidate;
            }
        }

        const auto lower = std::lower_bound(
            sorted_reference_.begin(), sorted_reference_.end(), value
        );
        const auto upper = std::upper_bound(
            sorted_reference_.begin(), sorted_reference_.end(), value
        );
        const std::size_t first_rank = static_cast<std::size_t>(
            lower - sorted_reference_.begin()
        );
        const std::size_t after_last_rank = static_cast<std::size_t>(
            upper - sorted_reference_.begin()
        );
        if (tie_side_ == BoundarySide::Left) {
            return rank_to_bin(after_last_rank - 1);
        }
        return rank_to_bin(first_rank);
    }

    std::size_t rank_to_bin(std::size_t rank) const noexcept {
        return std::min(
            bin_count_ - 1,
            rank * bin_count_ / sorted_reference_.size()
        );
    }

    void validate_reference_shape() const {
        if (reference_.bin_count() != bin_count_) {
            throw std::invalid_argument("Reference accumulator must use the fixed bins");
        }
        if (reference_.total() == 0) {
            throw std::invalid_argument("PSI reference must not be empty");
        }
    }

    static FixedBins make_constant_bins(double value, std::size_t bin_count) {
        std::vector<BinDefinition> definitions;
        definitions.reserve(bin_count);
        definitions.push_back({value, value, true, true});
        double boundary = value;
        for (std::size_t i = 1; i < bin_count; ++i) {
            boundary = detail::next_step(boundary);
            const double gap_lower = boundary;
            const double gap_upper = boundary;
            definitions.push_back({gap_lower, gap_upper, true, true, false});
        }
        return FixedBins(std::move(definitions));
    }

    void build_dynamic_bins(const std::vector<double>& sorted_values) {
        std::vector<BinDefinition> definitions;
        definitions.reserve(bin_count_);
        const std::size_t n = sorted_values.size();

        std::vector<std::size_t> target_bins(n);
        for (std::size_t rank = 0; rank < n; ++rank) {
            target_bins[rank] = std::min(
                bin_count_ - 1,
                (rank * bin_count_) / n
            );
        }

        std::vector<bool> occupied(bin_count_, false);
        std::vector<double> minima(bin_count_, 0.0);
        std::vector<double> maxima(bin_count_, 0.0);
        for (std::size_t rank = 0; rank < n; ++rank) {
            const std::size_t target_bin = target_bins[rank];
            if (!occupied[target_bin]) {
                occupied[target_bin] = true;
                minima[target_bin] = sorted_values[rank];
            }
            maxima[target_bin] = sorted_values[rank];
        }

        for (std::size_t i = 0; i < bin_count_; ++i) {
            double lower = minima[i];
            double upper = maxima[i];
            const bool assignable = occupied[i];
            if (!occupied[i] && i > 0) {
                lower = detail::next_step(definitions.back().upper);
                upper = lower;
            }
            definitions.push_back({lower, upper, true, true, assignable});
            dynamic_upper_bounds_.push_back(upper);
            dynamic_assignable_.push_back(assignable);
            bool rank_split_boundary = false;
            for (std::size_t rank = 1; rank < n; ++rank) {
                const std::size_t previous_bin =
                    (rank - 1) * bin_count_ / n;
                const std::size_t current_bin = rank * bin_count_ / n;
                if (previous_bin != current_bin &&
                    sorted_values[rank - 1] == sorted_values[rank] &&
                    sorted_values[rank] == upper) {
                    rank_split_boundary = true;
                    break;
                }
            }
            dynamic_rank_split_boundary_.push_back(rank_split_boundary);
        }

        fixed_bins_ = FixedBins::for_reference_ranks(std::move(definitions));
    }

    bool fixed_ = false;
    bool constant_ = false;
    std::size_t bin_count_ = 0;
    BoundarySide tie_side_ = BoundarySide::Right;
    double minimum_ = 0.0;
    double maximum_ = 0.0;
    std::vector<double> sorted_reference_;
    std::vector<double> dynamic_upper_bounds_;
    std::vector<bool> dynamic_assignable_;
    std::vector<bool> dynamic_rank_split_boundary_;
    FixedBins fixed_bins_{std::vector<BinDefinition>{{0.0, 0.0}}};
    DistributionAccumulator reference_;
};

}  // namespace psi
