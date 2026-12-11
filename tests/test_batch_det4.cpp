#include "batch_det4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void check_close(long double actual, long double expected,
                 long double tolerance, const std::string& message) {
  if (!(std::fabs(actual - expected) <= tolerance)) {
    std::cerr << "FAIL: " << message << " actual=" << actual
              << " expected=" << expected << " diff="
              << std::fabs(actual - expected) << '\n';
    ++failures;
  }
}

std::vector<double> transpose(const std::vector<double>& input) {
  std::vector<double> output(16);
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      output[static_cast<std::size_t>(column * 4 + row)] =
          input[static_cast<std::size_t>(row * 4 + column)];
    }
  }
  return output;
}

std::vector<double> diagonal(double a, double b, double c, double d) {
  return {a, 0, 0, 0, 0, b, 0, 0, 0, 0, c, 0, 0, 0, 0, d};
}

std::vector<double> make_matrix(std::uint64_t seed) {
  std::vector<double> matrix(16);
  for (int row = 0; row < 4; ++row) {
    double off_diagonal = 0.0;
    for (int column = 0; column < 4; ++column) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      const double value =
          static_cast<double>(static_cast<std::int64_t>(seed >> 11) %
                              2000001) /
          1000000.0;
      matrix[static_cast<std::size_t>(row * 4 + column)] = value;
      if (column != row) {
        off_diagonal += std::fabs(value);
      }
    }
    matrix[static_cast<std::size_t>(row * 5)] += off_diagonal + 1.0;
  }
  return matrix;
}

void test_reference_vectors() {
  const std::vector<double> integer_matrix = {
      1, 2, 3, 4, 5, 6, 7, 8, 2, 6, 4, 8, 3, 1, 1, 2};
  const std::vector<double> random_integer = {
      3, -1, 4, 1, 5, 9, -2, 6, -5, 3, 8, 0, 2, -7, 1, 4};
  const std::vector<double> dynamic_range =
      diagonal(std::ldexp(1.0, 300), std::ldexp(1.0, 300),
               std::ldexp(1.0, 300), std::ldexp(1.0, -1000));
  const std::vector<double> mixed_scale =
      diagonal(1.0e300, 1.0e-300, 1.0e300, 1.0e-300);
  const std::vector<double> tiny_pivot = diagonal(1, 1, 1, 1.0e-18);
  const std::vector<double> huge_diagonal =
      diagonal(1.0e300, 1.0e300, 1.0e300, 1.0e300);

  check_close(bd4::determinant_single(integer_matrix.data()).value, 72.0L,
              1e-12L, "integer determinant");
  check_close(bd4::determinant_single(random_integer.data()).value, 3222.0L,
              1e-12L, "random integer determinant");
  check_close(bd4::determinant_single(dynamic_range.data()).value,
              std::strtold(
                  "7.88860905221011805411728565282786229673206435109023e-31",
                  nullptr),
              1e-12L, "wide dynamic range determinant");
  check_close(bd4::determinant_single(mixed_scale.data()).value,
              std::strtold(
                  "1.00000000000000015512770418082636851639559992268992",
                  nullptr),
              1e-12L, "mixed scale determinant");
  check_close(bd4::determinant_single(tiny_pivot.data()).value,
              std::strtold(
                  "1.00000000000000007154242405462192450852805618492325e-18",
                  nullptr),
              1e-12L, "tiny pivot is not truncated");
  const long double huge_relative =
      std::fabs(bd4::determinant_single(huge_diagonal.data()).value -
                std::strtold(
                    "1.00000000000000021001904102081769753531697106339564e+1200",
                    nullptr)) /
      std::strtold(
          "1.00000000000000021001904102081769753531697106339564e+1200",
          nullptr);
  check(huge_relative < 1e-17L, "huge determinant relative accuracy");
}

void test_transpose_and_layout() {
  const std::vector<double> matrix = {
      1, 2, 3, 4, 5, 6, 7, 8, 2, 6, 4, 8, 3, 1, 1, 2};
  const std::vector<double> transposed = transpose(matrix);
  const long double expected = 72.0L;
  check_close(bd4::determinant_single(transposed.data()).value, expected,
              1e-12L, "transpose row-major");
  check_close(
      bd4::determinant_single(matrix.data(), bd4::MatrixLayout::column_major)
          .value,
      expected, 1e-12L, "column-major layout computes transposed matrix");
}

void test_status_separation() {
  const auto zero_row = diagonal(1, 2, 3, 4);
  auto matrix = zero_row;
  matrix[4] = matrix[5] = matrix[6] = matrix[7] = 0.0;
  const bd4::Result singular = bd4::determinant_single(matrix.data());
  check(singular.status == bd4::Status::ok, "zero row is not an error");
  check(singular.is_zero(), "zero row determinant is zero");

  auto repeated = matrix;
  repeated = {1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const bd4::Result dependent = bd4::determinant_single(repeated.data());
  check(dependent.status == bd4::Status::ok,
        "dependent rows are not an error");
  check(dependent.is_zero(), "dependent rows determinant is exactly zero");

  const bd4::Result tiny = bd4::determinant_single(
      diagonal(1, 1, 1, 1.0e-18).data());
  check(tiny.status == bd4::Status::ok, "near-degenerate is not an error");
  check(tiny.value != 0.0L, "near-degenerate value is preserved");

  const double largest = std::numeric_limits<double>::max();
  const bd4::Result extreme =
      bd4::determinant_single(diagonal(largest, largest, largest, largest).data());
  check(extreme.status == bd4::Status::ok && std::isfinite(extreme.value),
        "four DBL_MAX diagonal entries do not overflow long double");
  const long double expected_extreme =
      static_cast<long double>(largest) * static_cast<long double>(largest) *
      static_cast<long double>(largest) * static_cast<long double>(largest);
  check(std::fabs(extreme.value - expected_extreme) <=
            std::fabs(expected_extreme) * 1e-17L,
        "extreme diagonal determinant");

  const double smallest = std::numeric_limits<double>::denorm_min();
  const bd4::Result underflow =
      bd4::determinant_single(diagonal(smallest, smallest, smallest, smallest)
                                  .data());
  check(underflow.status == bd4::Status::ok && underflow.value > 0.0L,
        "four denormal diagonal entries remain nonzero");
}

bd4::Options parallel_options() {
  bd4::Options options;
  options.threads = 4;
  options.max_threads = 4;
  options.parallel_threshold = 16;
  options.min_items_per_thread = 4;
  return options;
}

void test_empty_and_batch_sizes() {
  bd4::BatchDeterminant engine(parallel_options());
  engine.process(nullptr, 0, nullptr);
  const std::vector<bd4::Result> empty = engine.process(nullptr, 0);
  check(empty.empty(), "empty batch returns an empty result");

  const std::size_t sizes[] = {1, 2, 3, 15, 16, 17, 4095, 4096, 4097};
  for (std::size_t count : sizes) {
    std::vector<double> input(count * 16);
    for (std::size_t index = 0; index < count; ++index) {
      const std::vector<double> matrix = make_matrix(index + 1);
      std::copy(matrix.begin(), matrix.end(),
                input.begin() + static_cast<std::ptrdiff_t>(index * 16));
    }
    const std::vector<bd4::Result> results = engine.process(input.data(), count);
    check(results.size() == count, "batch size preserved");
    for (std::size_t index = 0; index < count; ++index) {
      const bd4::Result single =
          bd4::determinant_single(input.data() + index * 16);
      check(results[index].status == single.status,
            "batch status matches single result");
      check_close(results[index].value, single.value, 1e-12L,
                  "batch value matches single result");
    }
  }

  const std::vector<bd4::Result> empty_after_parallel =
      engine.process(nullptr, 0);
  check(empty_after_parallel.empty(),
        "empty batch after a parallel batch leaves no state");
  const std::vector<double> one = make_matrix(7);
  const std::vector<bd4::Result> after_empty = engine.process(one.data(), 1);
  check(after_empty.size() == 1 && after_empty[0].status == bd4::Status::ok,
        "batch works after an empty batch");
}

void test_non_finite_isolation() {
  std::vector<double> input(5 * 16);
  const std::vector<double> finite = make_matrix(11);
  std::copy(finite.begin(), finite.end(), input.begin());
  std::copy(finite.begin(), finite.end(),
            input.begin() + static_cast<std::ptrdiff_t>(4 * 16));

  std::vector<double> nan_matrix = finite;
  nan_matrix[0] = std::numeric_limits<double>::quiet_NaN();
  std::copy(nan_matrix.begin(), nan_matrix.end(),
            input.begin() + static_cast<std::ptrdiff_t>(16));

  std::vector<double> inf_matrix = finite;
  inf_matrix[5] = std::numeric_limits<double>::infinity();
  std::copy(inf_matrix.begin(), inf_matrix.end(),
            input.begin() + static_cast<std::ptrdiff_t>(2 * 16));

  std::vector<double> neg_inf_matrix = finite;
  neg_inf_matrix[15] = -std::numeric_limits<double>::infinity();
  std::copy(neg_inf_matrix.begin(), neg_inf_matrix.end(),
            input.begin() + static_cast<std::ptrdiff_t>(3 * 16));

  bd4::BatchDeterminant engine(parallel_options());
  const std::vector<bd4::Result> results = engine.process(input.data(), 5);
  check(results[0].status == bd4::Status::ok, "finite input before NaN");
  check(results[1].status == bd4::Status::non_finite_input,
        "NaN is rejected");
  check(results[1].error_index == 0, "NaN error index");
  check(results[2].status == bd4::Status::non_finite_input,
        "Inf is rejected");
  check(results[2].error_index == 5, "Inf error index");
  check(results[3].status == bd4::Status::non_finite_input,
        "-Inf is rejected");
  check(results[3].error_index == 15, "-Inf error index");
  check(results[4].status == bd4::Status::ok,
        "finite input after non-finite input is unaffected");
  check(std::isnan(static_cast<double>(results[1].value)),
        "non-finite result value is NaN");
}

void test_read_only_repeat_and_order() {
  const std::size_t count = 257;
  std::vector<double> input(count * 16);
  for (std::size_t index = 0; index < count; ++index) {
    const std::vector<double> matrix = make_matrix(index + 1000);
    std::copy(matrix.begin(), matrix.end(),
              input.begin() + static_cast<std::ptrdiff_t>(index * 16));
  }
  const std::vector<double> original = input;
  bd4::BatchDeterminant engine(parallel_options());
  const std::vector<bd4::Result> first = engine.process(input.data(), count);
  check(std::memcmp(input.data(), original.data(),
                    input.size() * sizeof(double)) == 0,
        "input is read-only");

  for (int round = 0; round < 4; ++round) {
    const std::vector<bd4::Result> repeated =
        engine.process(input.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      check(repeated[index].value == first[index].value,
            "repeated calls are bitwise stable");
      check(repeated[index].status == first[index].status,
            "repeated calls keep status");
    }
  }

  std::vector<double> reversed(count * 16);
  for (std::size_t index = 0; index < count; ++index) {
    const std::size_t source = count - 1 - index;
    std::copy(input.begin() + static_cast<std::ptrdiff_t>(source * 16),
              input.begin() + static_cast<std::ptrdiff_t>((source + 1) * 16),
              reversed.begin() + static_cast<std::ptrdiff_t>(index * 16));
  }
  const std::vector<bd4::Result> permuted =
      engine.process(reversed.data(), count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::size_t original_index = count - 1 - index;
    check(permuted[index].value == first[original_index].value,
          "request order does not change values");
    check(permuted[index].status == first[original_index].status,
          "request order does not change status");
  }
}

}  // namespace

int main() {
  test_reference_vectors();
  test_transpose_and_layout();
  test_status_separation();
  test_empty_and_batch_sizes();
  test_non_finite_isolation();
  test_read_only_repeat_and_order();
  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "all tests passed\n";
  return 0;
}
