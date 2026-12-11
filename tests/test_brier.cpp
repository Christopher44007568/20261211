#include "brier_decomposition/brier.hpp"

#include <cmath>
#include <iostream>
#include <string>

using brier::Accumulator;
using brier::LevelReport;
using brier::Record;
using brier::Report;

namespace {

int failures = 0;

bool nearly_equal(long double actual, long double expected, long double tolerance = 1e-15L) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        return actual == expected;
    }
    return std::fabs(actual - expected) <=
           tolerance * std::max(1.0L, std::fabs(expected));
}

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "CHECK FAILED: " << message << '\n';
        ++failures;
    }
}

Record forecast(double probability, int label, double weight = 1.0, bool has_label = true) {
    return Record{probability, weight, label, has_label};
}

void test_weighted_hand_example() {
    Accumulator acc;
    acc.add(forecast(0.2, 1, 1.0));
    acc.add(forecast(0.2, 0, 2.0));
    acc.add(forecast(0.8, 0, 1.0));
    acc.add(forecast(0.8, 1, 1.0));

    const Report report = acc.finish();
    check(report.status == "ready", "hand example is ready");
    check(report.counts.valid == 4, "four valid records");
    check(report.counts.missing_label == 0, "no missing labels");
    check(report.level_count == 2, "two exact probability levels");
    check(report.active_level_count == 2, "both levels active");
    check(nearly_equal(report.total_weight, 5.0L), "weight total is five");
    check(nearly_equal(report.positive_weight, 2.0L), "positive weight is two");
    check(nearly_equal(*report.positive_rate, 0.4L), "global positive rate is 0.4");
    check(nearly_equal(*report.brier_score, 0.28L), "weighted Brier score is 0.28");
    check(nearly_equal(*report.reliability, 0.04666666666666667L), "reliability");
    check(nearly_equal(*report.resolution, 0.006666666666666667L), "resolution");
    check(nearly_equal(*report.uncertainty, 0.24L), "uncertainty");
    check(nearly_equal(*report.decomposition_score, 0.28L), "Murphy identity");
    check(*report.identity_gap < 1e-18L, "identity gap is negligible");
}

void test_missing_labels_are_not_negatives() {
    Accumulator acc;
    for (int i = 0; i < 100; ++i) {
        acc.add(forecast(0.2, 0, 1.0, false));
    }
    acc.add(forecast(0.2, 1, 3.0));

    const Report report = acc.finish();
    check(report.counts.input == 101, "all input records counted");
    check(report.counts.missing_label == 100, "missing labels counted");
    check(report.counts.valid == 1, "only labeled record is valid");
    check(report.level_count == 1, "missing-only probability does not create extra level");
    check(nearly_equal(*report.positive_rate, 1.0L), "missing records are not y=0");
    check(nearly_equal(*report.brier_score, 0.64L), "single positive at p=0.2 has loss 0.64");
}

void test_empty_and_zero_weight_levels() {
    Accumulator empty;
    const Report empty_report = empty.finish();
    check(empty_report.status == "empty", "empty accumulator status");
    check(!empty_report.brier_score.has_value(), "empty score is null");
    check(!empty_report.reliability.has_value(), "empty reliability is null");

    Accumulator weighted;
    weighted.add(forecast(0.1, 0, 0.0));
    weighted.add(forecast(0.1, 1, 0.0));
    weighted.add(forecast(0.5, 1, 1.0));

    const Report report = weighted.finish();
    check(report.level_count == 2, "zero-weight level is retained");
    check(report.active_level_count == 1, "zero-weight level is inactive");
    check(report.levels.front().empty == false || report.levels.back().empty == false,
          "at least one active level");

    const brier::LevelReport* zero_level = nullptr;
    const brier::LevelReport* active_level = nullptr;
    for (const LevelReport& level : report.levels) {
        if (level.probability == 0.1) {
            zero_level = &level;
        } else if (level.probability == 0.5) {
            active_level = &level;
        }
    }
    check(zero_level != nullptr && zero_level->empty, "zero-weight bucket is explicit empty");
    check(active_level != nullptr && !active_level->empty, "positive-weight bucket active");
    check(nearly_equal(*report.brier_score, 0.25L), "zero-weight bucket does not alter score");
    check(nearly_equal(*report.reliability, 0.25L), "zero-weight bucket does not alter reliability");
    check(nearly_equal(*report.resolution, 0.0L), "zero-weight bucket does not alter resolution");
}

void test_all_predictions_equal_and_shards() {
    Accumulator whole;
    Accumulator first_shard;
    Accumulator second_shard;

    for (int i = 0; i < 5000; ++i) {
        const double probability = 0.375;
        const int label = (i * 7 + 3) % 3 == 0 ? 1 : 0;
        const double weight = (i % 5 == 0) ? 2.0 : 1.0;
        const bool missing = (i % 37 == 0);
        Record record = forecast(probability, label, weight, !missing);
        whole.add(record);
        if (i < 2000) {
            first_shard.add(record);
        } else {
            second_shard.add(record);
        }
    }

    Accumulator merged;
    merged.merge(first_shard);
    merged.merge(second_shard);

    const Report whole_report = whole.finish();
    const Report merged_report = merged.finish();

    check(whole_report.level_count == 1, "one distinct probability");
    check(whole_report.resolution.has_value() &&
          std::fabs(*whole_report.resolution) < 1e-20L,
          "constant predictions have zero resolution");
    check(std::fabs(*whole_report.brier_score -
                     (*whole_report.reliability + *whole_report.uncertainty)) < 1e-18L,
          "constant prediction Brier identity");
    check(nearly_equal(*merged_report.brier_score, *whole_report.brier_score, 1e-15L),
          "sharded constant case matches whole batch");
    check(nearly_equal(*merged_report.reliability, *whole_report.reliability, 1e-15L),
          "sharded constant reliability matches");
    check(nearly_equal(*merged_report.resolution, *whole_report.resolution, 1e-15L),
          "sharded constant resolution matches");
    check(merged_report.counts.valid == whole_report.counts.valid, "valid counts merge");
    check(merged_report.counts.missing_label == whole_report.counts.missing_label,
          "missing counts merge");
}

void test_order_and_duplicate_probabilities() {
    std::vector<Record> records = {
        forecast(0.10, 1, 1.0),
        forecast(0.10, 0, 1.0),
        forecast(0.20, 0, 3.0),
        forecast(0.20, 1, 1.0),
        forecast(0.90, 1, 2.0),
    };

    Accumulator ordered;
    for (const Record& record : records) {
        ordered.add(record);
    }

    Accumulator reversed;
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        reversed.add(*it);
    }

    const Report left = ordered.finish();
    const Report right = reversed.finish();
    check(left.level_count == 3, "duplicate probabilities collapse to levels");
    check(left.levels[0].record_count == 2, "duplicate level count");
    check(nearly_equal(*left.brier_score, *right.brier_score, 1e-18L), "order independent Brier");
    check(nearly_equal(*left.reliability, *right.reliability, 1e-18L), "order independent REL");
    check(nearly_equal(*left.resolution, *right.resolution, 1e-18L), "order independent RES");
}

void test_shard_merge_is_additive() {
    Accumulator expected;
    Accumulator a;
    Accumulator b;
    Accumulator c;

    for (int i = 0; i < 3000; ++i) {
        const double p = static_cast<double>((i % 17) + 1) / 20.0;
        const int y = i % 2;
        const double w = 0.25 * (1 + (i % 7));
        const Record record = forecast(p, y, w);
        expected.add(record);
        if (i % 3 == 0) {
            a.add(record);
        } else if (i % 3 == 1) {
            b.add(record);
        } else {
            c.add(record);
        }
    }

    Accumulator merged;
    merged.merge(a);
    merged.merge(b);
    merged.merge(c);

    const Report expected_report = expected.finish();
    const Report merged_report = merged.finish();
    check(merged_report.counts.valid == expected_report.counts.valid, "merged valid count");
    check(nearly_equal(merged_report.total_weight, expected_report.total_weight, 1e-15L),
          "merged weight");
    check(nearly_equal(*merged_report.brier_score, *expected_report.brier_score, 1e-14L),
          "merged Brier");
    check(nearly_equal(*merged_report.reliability, *expected_report.reliability, 1e-14L),
          "merged reliability");
    check(nearly_equal(*merged_report.resolution, *expected_report.resolution, 1e-14L),
          "merged resolution");
}

}  // namespace

int main() {
    test_weighted_hand_example();
    test_missing_labels_are_not_negatives();
    test_empty_and_zero_weight_levels();
    test_all_predictions_equal_and_shards();
    test_order_and_duplicate_probabilities();
    test_shard_merge_is_additive();

    if (failures != 0) {
        std::cerr << failures << " Brier core test(s) failed\n";
        return 1;
    }
    std::cout << "All Brier decomposition core tests passed\n";
    return 0;
}
