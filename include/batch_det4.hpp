#ifndef BATCH_DET4_HPP
#define BATCH_DET4_HPP

#include <array>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace bd4 {

enum class MatrixLayout : std::uint8_t {
  row_major = 0,
  column_major = 1,
};

enum class Status : std::uint8_t {
  ok = 0,
  non_finite_input = 1,
};

struct Result {
  long double value = std::numeric_limits<long double>::quiet_NaN();
  Status status = Status::ok;
  std::uint8_t error_index = 0xff;

  [[nodiscard]] bool ok() const noexcept { return status == Status::ok; }
  [[nodiscard]] bool is_zero() const noexcept {
    return status == Status::ok && value == 0.0L;
  }
};

struct Options {
  std::size_t threads = 0;
  std::size_t max_threads = 32;
  std::size_t parallel_threshold = 1024;
  std::size_t min_items_per_thread = 256;
};

class BatchDeterminant;

Result determinant_single(
    const double* matrix, MatrixLayout layout = MatrixLayout::row_major) noexcept;

std::vector<Result> determinant_batch(
    const double* matrices, std::size_t count,
    MatrixLayout layout = MatrixLayout::row_major, Options options = {});

namespace detail {

__extension__ using U128 = unsigned __int128;

struct U256 {
  std::uint64_t word[4]{};
};

struct Dyadic {
  std::uint64_t mantissa = 0;
  int exponent = 0;
  bool negative = false;
};

inline bool split_finite_double(double value, Dyadic& result) noexcept {
  if (value == 0.0) {
    result = {};
    return true;
  }
  int exponent = 0;
  const double fraction = std::frexp(std::fabs(value), &exponent);
  const double integer_mantissa = std::ldexp(fraction, 53);
  if (!std::isfinite(integer_mantissa) ||
      integer_mantissa < 0.0 ||
      integer_mantissa >= 9007199254740992.0) {
    return false;
  }
  result.mantissa = static_cast<std::uint64_t>(integer_mantissa);
  result.exponent = exponent - 53;
  result.negative = std::signbit(value);
  return result.mantissa != 0;
}

inline U256 multiply_mantissas(std::uint64_t a, std::uint64_t b,
                               std::uint64_t c, std::uint64_t d) noexcept {
  const U128 ab = static_cast<U128>(a) * b;
  const U128 cd = static_cast<U128>(c) * d;
  const std::uint64_t alo = static_cast<std::uint64_t>(ab);
  const std::uint64_t ahi = static_cast<std::uint64_t>(ab >> 64);
  const std::uint64_t blo = static_cast<std::uint64_t>(cd);
  const std::uint64_t bhi = static_cast<std::uint64_t>(cd >> 64);

  U128 accumulator = static_cast<U128>(alo) * blo;
  U256 product;
  product.word[0] = static_cast<std::uint64_t>(accumulator);
  std::uint64_t carry = static_cast<std::uint64_t>(accumulator >> 64);

  accumulator = static_cast<U128>(alo) * bhi +
                static_cast<U128>(ahi) * blo + carry;
  product.word[1] = static_cast<std::uint64_t>(accumulator);
  carry = static_cast<std::uint64_t>(accumulator >> 64);

  accumulator = static_cast<U128>(ahi) * bhi + carry;
  product.word[2] = static_cast<std::uint64_t>(accumulator);
  product.word[3] = static_cast<std::uint64_t>(accumulator >> 64);
  return product;
}

constexpr std::size_t kExactLimbs = 144;

struct BigUnsigned {
  std::uint64_t limb[kExactLimbs]{};
  std::size_t used = 0;

  [[nodiscard]] bool empty() const noexcept { return used == 0; }

  void trim() noexcept {
    while (used != 0 && limb[used - 1] == 0) {
      --used;
    }
  }

  void add_word(std::size_t index, std::uint64_t value) noexcept {
    if (value == 0) {
      return;
    }
    while (value != 0) {
      const std::uint64_t previous = limb[index];
      limb[index] = previous + value;
      value = limb[index] < previous ? 1 : 0;
      index += 1;
    }
    used = std::max(used, index);
  }

  void add_shifted(const U256& value, std::size_t shift) noexcept {
    const std::size_t limb_shift = shift / 64;
    const unsigned bit_shift = static_cast<unsigned>(shift % 64);
    for (std::size_t index = 0; index < 4; ++index) {
      const std::uint64_t word = value.word[index];
      if (bit_shift == 0) {
        add_word(limb_shift + index, word);
      } else {
        add_word(limb_shift + index, word << bit_shift);
        add_word(limb_shift + index + 1, word >> (64 - bit_shift));
      }
    }
  }
};

inline int compare_big(const BigUnsigned& lhs,
                       const BigUnsigned& rhs) noexcept {
  if (lhs.used != rhs.used) {
    return lhs.used < rhs.used ? -1 : 1;
  }
  for (std::size_t index = lhs.used; index != 0; --index) {
    if (lhs.limb[index - 1] != rhs.limb[index - 1]) {
      return lhs.limb[index - 1] < rhs.limb[index - 1] ? -1 : 1;
    }
  }
  return 0;
}

inline void subtract_big(BigUnsigned& lhs, const BigUnsigned& rhs) noexcept {
  std::uint64_t borrow = 0;
  for (std::size_t index = 0; index < lhs.used; ++index) {
    const std::uint64_t subtrahend =
        index < rhs.used ? rhs.limb[index] : 0;
    const std::uint64_t difference = lhs.limb[index] - subtrahend - borrow;
    borrow = (lhs.limb[index] < subtrahend) ||
             (borrow != 0 && lhs.limb[index] == subtrahend);
    lhs.limb[index] = difference;
  }
  lhs.trim();
}

inline int highest_bit(std::uint64_t word) noexcept {
  return 63 - __builtin_clzll(word);
}

inline std::uint64_t bit_window(const BigUnsigned& value,
                                std::size_t shift) noexcept {
  const std::size_t limb_index = shift / 64;
  const unsigned bit_index = static_cast<unsigned>(shift % 64);
  std::uint64_t low = limb_index < value.used ? value.limb[limb_index] : 0;
  std::uint64_t high =
      limb_index + 1 < value.used ? value.limb[limb_index + 1] : 0;
  if (bit_index == 0) {
    return low;
  }
  return (low >> bit_index) | (high << (64 - bit_index));
}

inline bool any_bits_below(const BigUnsigned& value,
                           std::size_t count) noexcept {
  const std::size_t full_words = count / 64;
  const unsigned partial = static_cast<unsigned>(count % 64);
  const std::size_t limit = std::min(full_words, value.used);
  for (std::size_t index = 0; index < limit; ++index) {
    if (value.limb[index] != 0) {
      return true;
    }
  }
  if (partial != 0 && full_words < value.used) {
    const std::uint64_t mask = (std::uint64_t{1} << partial) - 1;
    return (value.limb[full_words] & mask) != 0;
  }
  return false;
}

inline long double big_to_long_double(const BigUnsigned& value, int base_exp,
                                      bool negative) noexcept {
  if (value.empty()) {
    return 0.0L;
  }
  const std::size_t top_limb = value.used - 1;
  const int top_bit =
      static_cast<int>(top_limb * 64) + highest_bit(value.limb[top_limb]);

  long double magnitude = 0.0L;
  if (top_bit <= 63) {
    magnitude = std::ldexp(static_cast<long double>(value.limb[0]), base_exp);
  } else {
    std::size_t shift = static_cast<std::size_t>(top_bit - 63);
    std::uint64_t mantissa = bit_window(value, shift);
    const bool round_bit = ((value.limb[(shift - 1) / 64] >>
                            ((shift - 1) % 64)) &
                           1U) != 0;
    const bool sticky = any_bits_below(value, shift - 1);
    if (round_bit && (sticky || (mantissa & 1U) != 0)) {
      ++mantissa;
      if (mantissa == 0) {
        mantissa = std::uint64_t{1} << 63;
        ++shift;
      }
    }
    magnitude = std::ldexp(static_cast<long double>(mantissa),
                           base_exp + static_cast<int>(shift));
  }
  return negative ? -magnitude : magnitude;
}

struct ExactTerm {
  U256 mantissa{};
  int exponent = 0;
  bool negative = false;
};

inline long double determinant_exact(const double* matrix) noexcept {
  std::array<Dyadic, 16> entries{};
  for (std::size_t index = 0; index < entries.size(); ++index) {
    if (!split_finite_double(matrix[index], entries[index])) {
      return std::numeric_limits<long double>::quiet_NaN();
    }
  }

  std::array<ExactTerm, 24> terms{};
  std::size_t term_count = 0;
  std::array<int, 4> permutation{0, 1, 2, 3};
  do {
    int inversions = 0;
    for (int left = 0; left < 4; ++left) {
      for (int right = left + 1; right < 4; ++right) {
        inversions += permutation[left] > permutation[right] ? 1 : 0;
      }
    }

    bool negative = (inversions & 1) != 0;
    bool zero = false;
    int exponent = 0;
    std::array<std::uint64_t, 4> mantissas{};
    for (int row = 0; row < 4; ++row) {
      const Dyadic& entry = entries[static_cast<std::size_t>(row * 4 +
                                                            permutation[row])];
      if (entry.mantissa == 0) {
        zero = true;
        break;
      }
      mantissas[static_cast<std::size_t>(row)] = entry.mantissa;
      exponent += entry.exponent;
      negative ^= entry.negative;
    }
    if (zero) {
      continue;
    }
    terms[term_count].mantissa =
        multiply_mantissas(mantissas[0], mantissas[1], mantissas[2],
                           mantissas[3]);
    terms[term_count].exponent = exponent;
    terms[term_count].negative = negative;
    ++term_count;
  } while (std::next_permutation(permutation.begin(), permutation.end()));

  if (term_count == 0) {
    return 0.0L;
  }

  int base_exp = terms[0].exponent;
  for (std::size_t index = 1; index < term_count; ++index) {
    base_exp = std::min(base_exp, terms[index].exponent);
  }

  BigUnsigned positive;
  BigUnsigned negative;
  for (std::size_t index = 0; index < term_count; ++index) {
    const std::size_t shift = static_cast<std::size_t>(
        terms[index].exponent - base_exp);
    if (terms[index].negative) {
      negative.add_shifted(terms[index].mantissa, shift);
    } else {
      positive.add_shifted(terms[index].mantissa, shift);
    }
  }

  const int comparison = compare_big(positive, negative);
  if (comparison == 0) {
    return 0.0L;
  }
  if (comparison > 0) {
    subtract_big(positive, negative);
    return big_to_long_double(positive, base_exp, false);
  }
  subtract_big(negative, positive);
  return big_to_long_double(negative, base_exp, true);
}

inline Result determinant_finite(const double* matrix,
                                 MatrixLayout layout) noexcept {
  const auto element = [matrix, layout](int row, int column) {
    if (layout == MatrixLayout::row_major) {
      return matrix[static_cast<std::size_t>(row * 4 + column)];
    }
    return matrix[static_cast<std::size_t>(column * 4 + row)];
  };

  long double a[4][4]{};
  long double max_abs = 0.0L;
  long double row_product = 1.0L;
  for (int row = 0; row < 4; ++row) {
    long double row_sum = 0.0L;
    for (int column = 0; column < 4; ++column) {
      const long double value =
          static_cast<long double>(element(row, column));
      a[row][column] = value;
      const long double magnitude = std::fabs(value);
      max_abs = std::max(max_abs, magnitude);
      row_sum += magnitude;
    }
    if (row_sum == 0.0L) {
      return Result{0.0L, Status::ok, 0xff};
    }
    row_product *= row_sum;
  }

  if (!std::isfinite(row_product)) {
    return Result{determinant_exact(matrix), Status::ok, 0xff};
  }

  long double determinant = 1.0L;
  bool unreliable = false;
  const long double tiny_pivot = std::ldexp(max_abs, -40);
  for (int column = 0; column < 4; ++column) {
    int pivot = column;
    long double pivot_magnitude = std::fabs(a[column][column]);
    for (int row = column + 1; row < 4; ++row) {
      const long double candidate = std::fabs(a[row][column]);
      if (candidate > pivot_magnitude) {
        pivot = row;
        pivot_magnitude = candidate;
      }
    }
    if (pivot_magnitude == 0.0L) {
      return Result{determinant_exact(matrix), Status::ok, 0xff};
    }
    if (pivot_magnitude <= tiny_pivot) {
      unreliable = true;
    }
    if (pivot != column) {
      for (int index = 0; index < 4; ++index) {
        std::swap(a[column][index], a[pivot][index]);
      }
      determinant = -determinant;
    }

    const long double divisor = a[column][column];
    determinant *= divisor;
    for (int row = column + 1; row < 4; ++row) {
      const long double factor = a[row][column] / divisor;
      for (int index = column + 1; index < 4; ++index) {
        a[row][index] -= factor * a[column][index];
      }
    }
  }

  const long double error_bound =
      256.0L * std::numeric_limits<long double>::epsilon() * row_product;
  const long double magnitude = std::fabs(determinant);
  const long double tolerance =
      magnitude <= 8.0e9L ? 2.5e-10L : magnitude * 0x1p-48L;
  if (unreliable || !std::isfinite(determinant) ||
      error_bound > tolerance) {
    return Result{determinant_exact(matrix), Status::ok, 0xff};
  }
  return Result{determinant, Status::ok, 0xff};
}

inline Result compute_one(const double* matrix, MatrixLayout layout) noexcept {
  for (std::size_t index = 0; index < 16; ++index) {
    if (!std::isfinite(matrix[index])) {
      return Result{std::numeric_limits<long double>::quiet_NaN(),
                    Status::non_finite_input,
                    static_cast<std::uint8_t>(index)};
    }
  }
  return determinant_finite(matrix, layout);
}

}  // namespace detail

class BatchDeterminant {
 public:
  explicit BatchDeterminant(Options options = {}) {
    if (options.max_threads == 0) {
      options.max_threads = 1;
    }
    const unsigned hardware = std::thread::hardware_concurrency();
    const std::size_t detected = hardware == 0 ? 4 : hardware;
    const std::size_t requested =
        options.threads == 0 ? detected : options.threads;
    capacity_ = std::max<std::size_t>(
        1, std::min(requested, options.max_threads));
    options_ = options;
    options_.threads = capacity_;
    options_.parallel_threshold =
        std::max<std::size_t>(1, options_.parallel_threshold);
    options_.min_items_per_thread =
        std::max<std::size_t>(1, options_.min_items_per_thread);
    scratch_per_worker_ =
        2 * sizeof(detail::BigUnsigned) +
        sizeof(std::array<detail::ExactTerm, 24>) +
        sizeof(std::array<detail::Dyadic, 16>) + 1024;
    scratch_bytes_.store(scratch_per_worker_, std::memory_order_relaxed);
  }

  ~BatchDeterminant() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    work_ready_.notify_all();
    for (std::thread& thread : workers_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  BatchDeterminant(const BatchDeterminant&) = delete;
  BatchDeterminant& operator=(const BatchDeterminant&) = delete;

  [[nodiscard]] std::size_t worker_capacity() const noexcept {
    return capacity_;
  }

  [[nodiscard]] std::size_t scratch_bytes() const noexcept {
    return scratch_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] const Options& options() const noexcept { return options_; }

  void process(const double* matrices, std::size_t count, Result* output,
               MatrixLayout layout = MatrixLayout::row_major) {
    if (count == 0) {
      return;
    }
    if (matrices == nullptr || output == nullptr) {
      throw std::invalid_argument("non-empty batch needs input and output");
    }
    std::lock_guard<std::mutex> process_lock(process_mutex_);
    const std::size_t active = active_workers(count);
    if (active <= 1) {
      process_range(0, 1, matrices, output, layout, count);
      return;
    }

    start_workers(active);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_input_ = matrices;
      job_output_ = output;
      job_count_ = count;
      job_layout_ = layout;
      job_active_ = active;
      pending_ = active - 1;
      ++generation_;
    }
    work_ready_.notify_all();
    process_range(0, active, matrices, output, layout, count);

    std::unique_lock<std::mutex> lock(mutex_);
    work_done_.wait(lock, [this] { return pending_ == 0; });
  }

  [[nodiscard]] std::vector<Result> process(
      const double* matrices, std::size_t count,
      MatrixLayout layout = MatrixLayout::row_major) {
    std::vector<Result> results(count);
    process(matrices, count, results.data(), layout);
    return results;
  }

 private:
  [[nodiscard]] std::size_t active_workers(std::size_t count) const noexcept {
    if (count < options_.parallel_threshold) {
      return 1;
    }
    const std::size_t by_work =
        std::max<std::size_t>(1, count / options_.min_items_per_thread);
    return std::max<std::size_t>(1, std::min(capacity_, by_work));
  }

  static void process_range(std::size_t worker, std::size_t workers,
                            const double* matrices, Result* output,
                            MatrixLayout layout, std::size_t count) {
    if (worker >= workers) {
      return;
    }
    const std::size_t block = (count + workers - 1) / workers;
    const std::size_t begin = worker * block;
    const std::size_t end = std::min(count, begin + block);
    for (std::size_t index = begin; index < end; ++index) {
      output[index] =
          detail::compute_one(matrices + index * 16, layout);
    }
  }

  void start_workers(std::size_t active);
  void worker_loop(std::size_t worker_slot);

  Options options_{};
  std::size_t capacity_ = 1;
  std::size_t scratch_per_worker_ = 0;
  std::atomic<std::size_t> scratch_bytes_{0};
  std::vector<std::thread> workers_;

  std::mutex process_mutex_;
  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable work_done_;
  bool stop_ = false;
  std::uint64_t generation_ = 0;
  std::size_t pending_ = 0;
  const double* job_input_ = nullptr;
  Result* job_output_ = nullptr;
  std::size_t job_count_ = 0;
  std::size_t job_active_ = 1;
  MatrixLayout job_layout_ = MatrixLayout::row_major;
};

inline void BatchDeterminant::start_workers(std::size_t active) {
  std::lock_guard<std::mutex> lock(mutex_);
  workers_.reserve(capacity_ > 0 ? capacity_ - 1 : 0);
  for (std::size_t slot = workers_.size() + 1; slot < active; ++slot) {
    workers_.emplace_back([this, slot] { worker_loop(slot); });
  }
  scratch_bytes_.store(
      (workers_.size() + 1) * scratch_per_worker_ +
          workers_.size() * sizeof(std::thread),
      std::memory_order_relaxed);
}

inline void BatchDeterminant::worker_loop(std::size_t worker_slot) {
  std::uint64_t seen = 0;
  for (;;) {
    const double* input = nullptr;
    Result* output = nullptr;
    std::size_t count = 0;
    std::size_t active = 1;
    MatrixLayout layout = MatrixLayout::row_major;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_ready_.wait(lock,
                       [this, seen] { return stop_ || generation_ != seen; });
      if (stop_) {
        return;
      }
      seen = generation_;
      input = job_input_;
      output = job_output_;
      count = job_count_;
      active = job_active_;
      layout = job_layout_;
    }

    process_range(worker_slot, active, input, output, layout, count);

    if (worker_slot < active) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) {
        work_done_.notify_one();
      }
    }
  }
}

inline Result determinant_single(const double* matrix,
                                 MatrixLayout layout) noexcept {
  if (matrix == nullptr) {
    return Result{std::numeric_limits<long double>::quiet_NaN(),
                  Status::non_finite_input, 0};
  }
  return detail::compute_one(matrix, layout);
}

inline std::vector<Result> determinant_batch(const double* matrices,
                                             std::size_t count,
                                             MatrixLayout layout,
                                             Options options) {
  BatchDeterminant engine(options);
  return engine.process(matrices, count, layout);
}

}  // namespace bd4

#endif
