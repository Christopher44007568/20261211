#include "stable_partition_batch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kRecordBytes = 64;

struct Record {
  std::uint64_t key = 0;
  std::uint64_t payload[kRecordBytes / sizeof(std::uint64_t) - 1]{};
};

bool predicate(const Record& record) noexcept {
  return (record.key & 1U) == 0;
}

std::vector<Record> make_input(std::size_t count) {
  std::vector<Record> input(count);
  for (std::size_t index = 0; index < count; ++index) {
    input[index].key = static_cast<std::uint64_t>(index * 2654435761U);
    input[index].payload[0] = index;
  }
  return input;
}

using Clock = std::chrono::steady_clock;

template <typename Function>
double measure_seconds(Function&& function) {
  const auto start = Clock::now();
  function();
  const auto finish = Clock::now();
  return std::chrono::duration<double>(finish - start).count();
}

struct Totals {
  std::size_t selected = 0;
  std::size_t rejected = 0;
  std::uint64_t checksum = 0;
};

Totals baseline(std::vector<Record> input, bool checksum = true) {
  auto middle = std::stable_partition(input.begin(), input.end(), predicate);
  spb::RecordBuffer<Record> selected;
  spb::RecordBuffer<Record> rejected;
  selected.reserve(static_cast<std::size_t>(middle - input.begin()));
  rejected.reserve(static_cast<std::size_t>(input.end() - middle));
  for (auto iterator = input.begin(); iterator != middle; ++iterator) {
    selected.push_back(std::move(*iterator));
  }
  for (auto iterator = middle; iterator != input.end(); ++iterator) {
    rejected.push_back(std::move(*iterator));
  }
  Totals totals;
  totals.selected = selected.size();
  totals.rejected = rejected.size();
  if (checksum) {
    for (const Record& record : selected) {
      totals.checksum += record.payload[0];
    }
    for (const Record& record : rejected) {
      totals.checksum += record.payload[0];
    }
  }
  return totals;
}

Totals optimized(std::vector<Record>&& input, const spb::Options& options,
                 std::size_t* scratch_bytes, bool checksum = true) {
  auto result = spb::stable_partition_batch(std::move(input), predicate, options);
  Totals totals;
  totals.selected = result.selected.size();
  totals.rejected = result.rejected.size();
  if (checksum) {
    for (const Record& record : result.selected) {
      totals.checksum += record.payload[0];
    }
    for (const Record& record : result.rejected) {
      totals.checksum += record.payload[0];
    }
  }
  *scratch_bytes = result.scratch_bytes;
  if (!result.ok() || result.size() != totals.selected + totals.rejected) {
    std::cerr << "optimized result is incomplete\n";
    std::exit(EXIT_FAILURE);
  }
  return totals;
}

}  // namespace

int main(int argc, char** argv) {
  const std::size_t count =
      argc > 1 ? static_cast<std::size_t>(std::stoull(argv[1]))
               : std::size_t{1} << 20;
  const int repetitions = argc > 2 ? std::stoi(argv[2]) : 3;
  const auto input = make_input(count);

  spb::Options options;
  options.min_parallel_batch = 16 * 1024;
  options.gather_chunk_size = 8 * 1024;
  options.parallel_predicate = true;
  options.parallel_gather = true;

  baseline(input);
  const Totals expected = baseline(input);
  std::size_t scratch_bytes = 0;
  const Totals warm = optimized(make_input(count), options, &scratch_bytes);
  if (expected.selected != warm.selected || expected.rejected != warm.rejected ||
      expected.checksum != warm.checksum) {
    std::cerr << "baseline and optimized results differ\n";
    return EXIT_FAILURE;
  }

  double baseline_seconds = 1e100;
  double optimized_seconds = 1e100;
  for (int run = 0; run < repetitions; ++run) {
    std::vector<Record> baseline_input = input;
    baseline_seconds = std::min(
        baseline_seconds,
        measure_seconds([&] { baseline(std::move(baseline_input), false); }));
    std::vector<Record> optimized_input = input;
    optimized_seconds = std::min(
        optimized_seconds,
        measure_seconds([&] {
          optimized(std::move(optimized_input), options, &scratch_bytes, false);
        }));
  }

  const double baseline_rate =
      static_cast<double>(count) / baseline_seconds;
  const double optimized_rate =
      static_cast<double>(count) / optimized_seconds;
  const double speedup = optimized_rate / baseline_rate;
  const double record_bytes =
      static_cast<double>(sizeof(Record)) * static_cast<double>(count);
  const double scratch_ratio =
      static_cast<double>(scratch_bytes) / record_bytes;

  std::cout << "records=" << count << " threads=" << options.thread_count
            << " selected=" << expected.selected
            << " rejected=" << expected.rejected << '\n';
  std::cout << std::fixed << std::setprecision(2)
            << "baseline=" << baseline_rate / 1e6 << " Mrecords/s "
            << "optimized=" << optimized_rate / 1e6 << " Mrecords/s "
            << "speedup=" << speedup << "x\n";
  std::cout << std::setprecision(4)
            << "scratch=" << static_cast<double>(scratch_bytes) / (1024 * 1024)
            << " MiB ratio=" << scratch_ratio << "x\n";

  if (scratch_ratio > 1.2) {
    std::cerr << "scratch memory budget exceeded\n";
    return EXIT_FAILURE;
  }
  if (speedup < 5.0) {
    std::cerr << "throughput target not reached: expected at least 5x\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
