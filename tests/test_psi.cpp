#include "psi/population_stability_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using psi::BinState;
using psi::BoundarySide;
using psi::DistributionAccumulator;
using psi::FixedBins;
using psi::PsiModel;
using psi::QuantileBins;

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void check_near(double actual, double expected, double tolerance,
                const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        ++failures;
        std::cerr << "FAIL: " << message << " expected " << expected
                  << " actual " << actual << '\n';
    }
}

void check_throws(const auto& callable, const std::string& message) {
    try {
        callable();
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    } catch (const std::exception&) {
    }
}

std::vector<std::size_t> assignments(const PsiModel& model,
                                     const std::vector<double>& values) {
    std::vector<std::size_t> result;
    result.reserve(values.size());
    for (double value : values) {
        result.push_back(model.assign(value));
    }
    return result;
}

void test_fixed_bins_and_empty_status() {
    FixedBins fixed({
        {0.0, 1.0, true, false},
        {1.0, 2.0, true, false},
        {2.0, 3.0, true, true},
    });
    DistributionAccumulator reference(3);
    reference.add(0, 2);
    reference.add(2, 2);
    PsiModel model(std::move(fixed), std::move(reference));

    DistributionAccumulator current = model.make_accumulator();
    model.add(current, 0.25);
    model.add(current, 1.25);
    model.add(current, 2.25);
    model.add(current, 3.0);

    const auto report = model.evaluate(current);
    check(report.bins.size() == 3, "fixed report keeps all three bins");
    check(report.bins[0].state == BinState::Occupied, "first fixed bin is occupied");
    check(report.bins[1].state == BinState::ReferenceEmpty,
          "reference-empty fixed bin keeps explicit status");
    check(report.bins[2].state == BinState::Occupied, "last fixed bin is occupied");
    check(report.bins[0].reference_count == 2, "fixed reference count is retained");
    check(report.bins[1].reference_count == 0, "empty fixed reference count is zero");
    check_near(report.bins[0].reference_share, 0.5, 1e-15,
               "reference share uses complete reference denominator");
    check_near(report.bins[1].current_share, 0.25, 1e-15,
               "current share uses complete current denominator");
}

void test_dynamic_reference_matches_whole_batch() {
    const std::vector<double> reference = {
        1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6
    };
    PsiModel model(QuantileBins(4, BoundarySide::Right), reference);

    DistributionAccumulator whole = model.make_accumulator();
    for (double value : reference) {
        model.add(whole, value);
    }

    const std::vector<std::vector<double>> batches = {
        {6, 1, 3},
        {5, 2, 4},
        {1, 2, 3},
        {4, 5, 6},
    };
    DistributionAccumulator merged = model.make_accumulator();
    for (const auto& batch : batches) {
        DistributionAccumulator partial = model.make_accumulator();
        model.add_batch(partial, batch);
        model.merge_into(merged, partial);
    }

    check(whole.bin_count() == merged.bin_count(),
          "whole and merged accumulators have same shape");
    for (std::size_t i = 0; i < whole.bin_count(); ++i) {
        check(whole.count(i) == merged.count(i),
              "dynamic bin counts match whole reference after batch merge");
    }

    const std::vector<std::size_t> direct = assignments(model, reference);
    DistributionAccumulator rebuilt = model.make_accumulator();
    for (std::size_t index : direct) {
        rebuilt.add(index);
    }
    for (std::size_t i = 0; i < rebuilt.bin_count(); ++i) {
        check(rebuilt.count(i) == model.reference().count(i),
              "dynamic assignment reproduces frozen reference bin counts");
    }
}

void test_dynamic_order_invariance_and_empty_bins() {
    const std::vector<double> reference = {1, 1, 1, 1, 8, 8, 8, 8};
    PsiModel right(QuantileBins(4, BoundarySide::Right), reference);
    PsiModel left(QuantileBins(4, BoundarySide::Left), reference);

    const std::vector<double> shuffled = {8, 1, 8, 1, 1, 8, 1, 8};
    DistributionAccumulator right_reference = right.make_accumulator();
    DistributionAccumulator right_shuffled = right.make_accumulator();
    DistributionAccumulator left_reference = left.make_accumulator();
    DistributionAccumulator left_shuffled = left.make_accumulator();
    right.add_batch(right_reference, reference);
    right.add_batch(right_shuffled, shuffled);
    left.add_batch(left_reference, reference);
    left.add_batch(left_shuffled, shuffled);
    for (std::size_t i = 0; i < right.bin_count(); ++i) {
        check(right_reference.count(i) == right_shuffled.count(i),
              "right-boundary dynamic batch assignment is order invariant");
        check(left_reference.count(i) == left_shuffled.count(i),
              "left-boundary dynamic batch assignment is order invariant");
    }

    DistributionAccumulator empty_current = right.make_accumulator();
    empty_current.add(0, 1);
    const auto empty_report = right.evaluate(empty_current);
    const std::size_t empty_bins = std::count_if(
        empty_report.bins.begin(), empty_report.bins.end(),
        [](const auto& bin) { return bin.reference_count == 0; }
    );
    check(empty_bins > 0, "dynamic model retains empty quantile bins");

    const auto right_report = right.evaluate(right_reference);
    const auto left_report = left.evaluate(left_reference);
    const bool right_has_empty = std::any_of(
        right_report.bins.begin(), right_report.bins.end(),
        [](const auto& bin) { return bin.state == BinState::BothEmpty; }
    );
    const bool left_has_empty = std::any_of(
        left_report.bins.begin(), left_report.bins.end(),
        [](const auto& bin) { return bin.state == BinState::BothEmpty; }
    );
    check(right_has_empty || left_has_empty,
          "duplicate values produce an explicit both-empty dynamic bin");

    const std::vector<double> tie_reference = {
        1, 1, 1, 1, 1, 1, 2, 2, 2, 2
    };
    PsiModel tie_right(QuantileBins(2, BoundarySide::Right), tie_reference);
    PsiModel tie_left(QuantileBins(2, BoundarySide::Left), tie_reference);
    check(tie_right.assign(1) == 0, "right-side rule puts the 1 tie in the first bin");
    check(tie_left.assign(1) == 1,
          "left-side rule moves the 1 tie across the frozen rank boundary");
}

void test_fixed_state_size_across_many_batches() {
    FixedBins fixed({{0, 1, true, true}, {1, 2, false, true}});
    DistributionAccumulator reference(2);
    reference.add(0, 1);
    reference.add(1, 1);
    PsiModel model(std::move(fixed), std::move(reference));

    DistributionAccumulator merged = model.make_accumulator();
    const auto accumulator_size = sizeof(merged);
    for (int batch = 0; batch < 1000; ++batch) {
        DistributionAccumulator partial = model.make_accumulator();
        model.add(partial, static_cast<double>(batch % 2));
        model.merge_into(merged, partial);
        check(sizeof(merged) == accumulator_size,
              "accumulator state size remains fixed as batches accumulate");
    }
    check(merged.total() == 1000, "all batch samples are retained");
}

void test_constant_feature() {
    PsiModel model(QuantileBins(4), {7, 7, 7, 7});
    check(model.bin_count() == 4, "constant model retains requested bin count");
    check(model.assign(7) == 0, "all constant reference values map to first bin");
    check(model.assign(7.0000001) == 4, "non-constant value gets no reference bin");

    DistributionAccumulator current = model.make_accumulator();
    model.add(current, 7);
    const auto report = model.evaluate(current);
    check(report.bins[0].state == BinState::Occupied,
          "constant occupied bin has occupied state");
    for (std::size_t i = 1; i < report.bins.size(); ++i) {
        check(report.bins[i].state == BinState::BothEmpty,
              "constant feature empty bins keep both-empty state");
    }
}

void test_extreme_constant_feature() {
    const double huge = std::numeric_limits<double>::max();
    PsiModel model(QuantileBins(4), {huge, huge, huge});
    check(model.assign(huge) == 0, "extreme constant maps to its occupied reference bin");
    check(model.bin_definitions().at(1).assignable == false,
          "unrepresentable extreme empty bin is explicitly non-assignable");

    DistributionAccumulator current = model.make_accumulator();
    model.add(current, huge);
    const auto report = model.evaluate(current);
    check(report.bins[1].state == BinState::BothEmpty,
          "extreme constant empty bin retains both-empty state");
}

void test_extreme_values_and_out_of_range() {
    const double huge = std::numeric_limits<double>::max();
    PsiModel model(QuantileBins(3), {-huge, 0, huge});

    check(model.assign(-huge) == 0, "negative extreme maps inside first bin");
    check(model.assign(0) == 1, "zero maps inside middle bin");
    check(model.assign(huge) == 2, "positive extreme maps inside last bin");
    check(model.assign(-std::numeric_limits<double>::infinity()) == 3,
          "infinity is explicitly outside reference range");

    DistributionAccumulator current = model.make_accumulator();
    model.add(current, -huge);
    model.add(current, huge);
    check_throws([&] { model.add(current, std::nan("")); },
                 "NaN cannot be assigned to a bin");
    check_throws([&] { model.add(current, huge * 2.0); },
                 "values beyond reference range cannot alter a denominator");
}

void test_empty_current_bins_keep_explicit_status() {
    FixedBins fixed({{0, 1, true, true}, {1, 2, false, true}});
    DistributionAccumulator reference(2);
    reference.add(0, 4);
    reference.add(1, 6);
    PsiModel model(std::move(fixed), std::move(reference));

    DistributionAccumulator current = model.make_accumulator();
    model.add(current, 0.5);
    const auto report = model.evaluate(current);
    check(report.bins[0].state == BinState::Occupied, "occupied current bin is reported");
    check(report.bins[1].state == BinState::CurrentEmpty,
          "current-empty bin keeps explicit status without removing the bin");
    check_near(report.bins[1].current_share, 0.0, 0.0,
               "current-empty share remains zero");
}

void test_per_feature_failure_is_visible() {
    FixedBins bins_a({{0, 1, true, true}, {1, 2, false, true}});
    FixedBins bins_b({{0, 10, true, true}, {10, 20, false, true}});

    DistributionAccumulator ref_a(2);
    ref_a.add(0, 5);
    ref_a.add(1, 5);
    DistributionAccumulator ref_b(2);
    ref_b.add(0, 5);
    ref_b.add(1, 5);

    PsiModel model_a(std::move(bins_a), std::move(ref_a));
    PsiModel model_b(std::move(bins_b), std::move(ref_b));

    DistributionAccumulator current_b = model_b.make_accumulator();
    DistributionAccumulator current_a = model_a.make_accumulator();
    for (int i = 0; i < 7; ++i) {
        model_a.add(current_a, 0.5);
        model_b.add(current_b, 15.0);
    }
    for (int i = 0; i < 3; ++i) {
        model_a.add(current_a, 1.5);
        model_b.add(current_b, 5.0);
    }

    const auto report_a = model_a.evaluate(current_a);
    const auto report_b = model_b.evaluate(current_b);
    check_near(report_a.value, report_b.value, 1e-12,
               "two features can have the same aggregate PSI");
    bool feature_b_misaligned = false;
    for (const auto& bin : report_b.bins) {
        feature_b_misaligned = feature_b_misaligned ||
            std::abs(bin.current_share - bin.reference_share) > 1e-12;
    }
    check(feature_b_misaligned, "per-bin mismatch remains visible despite aggregate value");
}

void test_psi_formula_and_batch_identity() {
    FixedBins fixed({{0, 1, true, true}, {1, 2, false, true}});
    DistributionAccumulator reference(2);
    reference.add(0, 8);
    reference.add(1, 2);
    PsiModel model(std::move(fixed), std::move(reference));

    const std::vector<double> first_batch = {0.2, 0.4, 1.2};
    const std::vector<double> second_batch = {0.6, 0.8, 1.4, 1.6};
    DistributionAccumulator merged = model.make_accumulator();
    DistributionAccumulator partial = model.make_accumulator();
    model.add_batch(partial, first_batch);
    model.merge_into(merged, partial);
    partial = model.make_accumulator();
    model.add_batch(partial, second_batch);
    model.merge_into(merged, partial);

    DistributionAccumulator whole = model.make_accumulator();
    model.add_batch(whole, {0.2, 0.4, 1.2, 0.6, 0.8, 1.4, 1.6});

    const auto merged_report = model.evaluate(merged);
    const auto whole_report = model.evaluate(whole);
    check_near(merged_report.value, whole_report.value, 1e-15,
               "batch merging gives the same final PSI as one whole batch");
    for (std::size_t i = 0; i < 2; ++i) {
        check_near(merged_report.bins[i].current_share,
                   whole_report.bins[i].current_share, 1e-15,
                   "batch merging gives the same per-bin share");
    }

    const double p_ref_0 = 0.8;
    const double p_cur_0 = 4.0 / 7.0;
    const double p_ref_1 = 0.2;
    const double p_cur_1 = 3.0 / 7.0;
    const double expected =
        (p_cur_0 - p_ref_0) * std::log(p_cur_0 / p_ref_0) +
        (p_cur_1 - p_ref_1) * std::log(p_cur_1 / p_ref_1);
    check_near(whole_report.value, expected, 1e-15, "PSI uses standard contribution formula");
}

void benchmark_hot_path() {
    constexpr std::size_t bin_count = 32;
    constexpr std::size_t sample_count = 4'000'000;
    const std::vector<double> reference = [] {
        std::vector<double> values;
        values.reserve(sample_count);
        std::mt19937_64 generator(20261211);
        std::normal_distribution<double> distribution(0.0, 1.0);
        for (std::size_t i = 0; i < sample_count; ++i) {
            values.push_back(distribution(generator));
        }
        return values;
    }();

    PsiModel model(QuantileBins(bin_count), reference);
    DistributionAccumulator accumulator = model.make_accumulator();
    const auto start = std::chrono::steady_clock::now();
    for (double value : reference) {
        accumulator.add(model.assign(value));
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(elapsed).count();
    const double updates_per_second = static_cast<double>(sample_count) / seconds;

    std::cout << std::fixed << std::setprecision(0)
              << "hot_path_updates_per_second=" << updates_per_second << '\n';
    check(accumulator.total() == sample_count, "benchmark counted every update");
}

}  // namespace

int main() {
    test_fixed_bins_and_empty_status();
    test_dynamic_reference_matches_whole_batch();
    test_dynamic_order_invariance_and_empty_bins();
    test_fixed_state_size_across_many_batches();
    test_constant_feature();
    test_extreme_constant_feature();
    test_extreme_values_and_out_of_range();
    test_empty_current_bins_keep_explicit_status();
    test_per_feature_failure_is_visible();
    test_psi_formula_and_batch_identity();
    benchmark_hot_path();

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all PSI checks passed\n";
    return 0;
}
