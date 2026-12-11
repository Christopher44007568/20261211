#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace brier {

// A labeled binary forecast.
//
// `has_label == false` represents a missing label. Missing labels are counted
// separately and never become y=0 records.
struct Record {
    double probability = 0.0;
    double weight = 1.0;
    int label = 0;
    bool has_label = true;
};

struct InputCounts {
    std::uint64_t input = 0;
    std::uint64_t missing_label = 0;
    std::uint64_t invalid = 0;
    std::uint64_t valid = 0;
};

// Sufficient statistics for one exact probability level.
//
// The map key is the IEEE-754 bit pattern of `probability`, so numerically
// equal decimal inputs parsed to the same double share one level. The state
// size is O(number of distinct probability levels), not O(number of records).
struct LevelState {
    double probability = 0.0;
    std::uint64_t probability_bits = 0;
    std::uint64_t record_count = 0;
    long double weight = 0.0L;
    long double positive_weight = 0.0L;
    long double loss_sum = 0.0L;
};

struct LevelReport {
    double probability = 0.0;
    std::uint64_t probability_bits = 0;
    std::uint64_t record_count = 0;
    long double weight = 0.0L;
    long double positive_weight = 0.0L;
    long double negative_weight = 0.0L;
    std::optional<long double> observed_positive_rate;
    long double reliability_numerator = 0.0L;
    long double resolution_numerator = 0.0L;
    bool empty = true;
};

struct Report {
    std::string status = "empty";
    std::string empty_reason;
    InputCounts counts;
    std::size_t level_count = 0;
    std::size_t active_level_count = 0;

    long double total_weight = 0.0L;
    long double positive_weight = 0.0L;
    long double negative_weight = 0.0L;
    std::optional<long double> positive_rate;

    std::optional<long double> brier_score;
    std::optional<long double> reliability;
    std::optional<long double> resolution;
    std::optional<long double> uncertainty;
    std::optional<long double> decomposition_score;
    std::optional<long double> identity_gap;

    std::vector<LevelReport> levels;
};

inline std::uint64_t probability_bits(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}

inline bool valid_probability(double value) {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

inline bool valid_weight(double value) {
    return std::isfinite(value) && value >= 0.0;
}

class Accumulator {
public:
    InputCounts counts;
    long double total_weight = 0.0L;
    long double positive_weight = 0.0L;
    long double total_loss = 0.0L;
    std::unordered_map<std::uint64_t, LevelState> levels;

    // Adds one record. Returns false when the record is missing or invalid.
    // Missing labels and invalid records are excluded from all decomposition
    // denominators.
    bool add(const Record& record) {
        ++counts.input;

        if (!record.has_label) {
            ++counts.missing_label;
            return false;
        }
        if (record.label != 0 && record.label != 1) {
            ++counts.invalid;
            return false;
        }
        if (!valid_probability(record.probability) || !valid_weight(record.weight)) {
            ++counts.invalid;
            return false;
        }

        ++counts.valid;
        const std::uint64_t key = probability_bits(record.probability);
        LevelState& level = levels[key];
        if (level.record_count == 0) {
            level.probability = record.probability;
            level.probability_bits = key;
        }

        const long double probability = static_cast<long double>(record.probability);
        const long double weight = static_cast<long double>(record.weight);
        const long double label = static_cast<long double>(record.label);
        const long double residual = probability - label;
        const long double loss = weight * residual * residual;

        ++level.record_count;
        level.weight += weight;
        level.positive_weight += weight * label;
        level.loss_sum += loss;

        total_weight += weight;
        positive_weight += weight * label;
        total_loss += loss;
        return true;
    }

    // Merges another shard accumulator. The resulting statistics are the same
    // as adding all records to one accumulator, apart from floating-point
    // summation order.
    void merge(const Accumulator& other) {
        counts.input += other.counts.input;
        counts.missing_label += other.counts.missing_label;
        counts.invalid += other.counts.invalid;
        counts.valid += other.counts.valid;

        total_weight += other.total_weight;
        positive_weight += other.positive_weight;
        total_loss += other.total_loss;

        for (const auto& [key, source] : other.levels) {
            LevelState& target = levels[key];
            if (target.record_count == 0) {
                target.probability = source.probability;
                target.probability_bits = key;
            }
            target.record_count += source.record_count;
            target.weight += source.weight;
            target.positive_weight += source.positive_weight;
            target.loss_sum += source.loss_sum;
        }
    }

    Report finish() const {
        Report report;
        report.counts = counts;
        report.level_count = levels.size();
        report.total_weight = total_weight;
        report.positive_weight = positive_weight;
        report.negative_weight = total_weight - positive_weight;

        if (counts.valid == 0) {
            report.status = "empty";
            report.empty_reason = "no_valid_labeled_records";
            return report;
        }
        if (total_weight <= 0.0L) {
            report.status = "empty";
            report.empty_reason = "zero_total_weight";
            return report;
        }

        report.status = "ready";
        const long double weight_total = total_weight;
        const long double global_positive_rate = positive_weight / weight_total;
        report.positive_rate = global_positive_rate;

        long double reliability_numerator = 0.0L;
        long double resolution_numerator = 0.0L;
        report.levels.reserve(levels.size());

        for (const auto& [key, state] : levels) {
            LevelReport level_report;
            level_report.probability = state.probability;
            level_report.probability_bits = key;
            level_report.record_count = state.record_count;
            level_report.weight = state.weight;
            level_report.positive_weight = state.positive_weight;
            level_report.negative_weight = state.weight - state.positive_weight;

            if (state.weight > 0.0L) {
                const long double observed_rate = state.positive_weight / state.weight;
                const long double reliability_error =
                    static_cast<long double>(state.probability) - observed_rate;
                const long double resolution_error = observed_rate - global_positive_rate;

                level_report.observed_positive_rate = observed_rate;
                level_report.reliability_numerator =
                    state.weight * reliability_error * reliability_error;
                level_report.resolution_numerator =
                    state.weight * resolution_error * resolution_error;
                level_report.empty = false;

                reliability_numerator += level_report.reliability_numerator;
                resolution_numerator += level_report.resolution_numerator;
                ++report.active_level_count;
            }

            report.levels.push_back(level_report);
        }

        std::sort(report.levels.begin(), report.levels.end(),
                  [](const LevelReport& left, const LevelReport& right) {
                      if (left.probability != right.probability) {
                          return left.probability < right.probability;
                      }
                      return left.probability_bits < right.probability_bits;
                  });

        const long double uncertainty =
            global_positive_rate * (1.0L - global_positive_rate);
        const long double reliability = reliability_numerator / weight_total;
        const long double resolution = resolution_numerator / weight_total;
        const long double brier = total_loss / weight_total;
        const long double decomposition = reliability - resolution + uncertainty;

        report.uncertainty = uncertainty;
        report.reliability = reliability;
        report.resolution = resolution;
        report.brier_score = brier;
        report.decomposition_score = decomposition;
        report.identity_gap = std::fabs(brier - decomposition);
        return report;
    }
};

}  // namespace brier
