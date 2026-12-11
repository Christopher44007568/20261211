#include "batch_det4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<double> make_input(std::size_t count) {
  std::vector<double> input(count * 16);
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (std::size_t matrix = 0; matrix < count; ++matrix) {
    for (int row = 0; row < 4; ++row) {
      double off_diagonal = 0.0;
      for (int column = 0; column < 4; ++column) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double value =
            static_cast<double>(static_cast<std::int64_t>(state >> 12) %
                                2000001) /
            1000000.0;
        input[matrix * 16 + static_cast<std::size_t>(row * 4 + column)] =
            value;
        if (row != column) {
          off_diagonal += std::fabs(value);
        }
      }
      input[matrix * 16 + static_cast<std::size_t>(row * 5)] +=
          off_diagonal + 1.0;
    }
  }
  return input;
}

template <typename Function>
double measure(Function&& function) {
  const auto start = Clock::now();
  function();
  const auto finish = Clock::now();
  return std::chrono::duration<double>(finish - start).count();
}

}  // namespace

int main(int argc, char** argv) {
  const std::size_t count =
      argc > 1 ? static_cast<std::size_t>(std::stoull(argv[1]))
               : std::size_t{1} << 20;
  const int repetitions = argc > 2 ? std::stoi(argv[2]) : 4;
  const std::vector<double> input = make_input(count);

  bd4::Options options;
  options.threads = 0;
  options.max_threads = 64;
  options.parallel_threshold = 512;
  options.min_items_per_thread = 128;
  bd4::BatchDeterminant engine(options);

  std::vector<bd4::Result> baseline_output(count);
  std::vector<bd4::Result> batch_output(count);
  for (std::size_t index = 0; index < count; ++index) {
    baseline_output[index] =
        bd4::determinant_single(input.data() + index * 16);
  }
  engine.process(input.data(), count, batch_output.data());
  for (std::size_t index = 0; index < count; ++index) {
    if (baseline_output[index].status != batch_output[index].status ||
        baseline_output[index].value != batch_output[index].value) {
      std::cerr << "baseline and batch results differ at " << index << '\n';
      return EXIT_FAILURE;
    }
  }

  double baseline_seconds = std::numeric_limits<double>::infinity();
  double batch_seconds = std::numeric_limits<double>::infinity();
  for (int run = 0; run < repetitions; ++run) {
    baseline_seconds = std::min(
        baseline_seconds,
        measure([&] {
          for (std::size_t index = 0; index < count; ++index) {
            baseline_output[index] =
                bd4::determinant_single(input.data() + index * 16);
          }
        }));
    batch_seconds = std::min(
        batch_seconds, measure([&] {
          engine.process(input.data(), count, batch_output.data());
        }));
  }

  const double baseline_rate = count / baseline_seconds;
  const double batch_rate = count / batch_seconds;
  const double speedup = batch_rate / baseline_rate;
  const double input_bytes = static_cast<double>(count) * 16 * sizeof(double);
  const double output_bytes = static_cast<double>(count) * sizeof(bd4::Result);
  const double scratch_ratio =
      static_cast<double>(engine.scratch_bytes()) /
      (input_bytes + output_bytes);

  std::cout << "matrices=" << count << " workers="
            << engine.worker_capacity() << '\n'
            << std::fixed << std::setprecision(2)
            << "single=" << baseline_rate / 1e6 << " Mmatrices/s "
            << "batch=" << batch_rate / 1e6 << " Mmatrices/s "
            << "speedup=" << speedup << "x\n"
            << std::setprecision(6)
            << "scratch=" << engine.scratch_bytes() << " bytes ratio="
            << scratch_ratio << '\n';

  if (scratch_ratio >= 0.20) {
    std::cerr << "scratch memory ratio exceeds 20%\n";
    return EXIT_FAILURE;
  }
  if (speedup < 6.0) {
    std::cerr << "throughput is below 6x item-by-item\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
