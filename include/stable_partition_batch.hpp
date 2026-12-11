#pragma once

#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace spb {

struct Options {
  // Zero selects std::thread::hardware_concurrency().
  std::size_t thread_count = 0;

  // Small batches use the serial path to avoid thread setup costs.
  std::size_t min_parallel_batch = 16 * 1024;
  std::size_t gather_chunk_size = 4 * 1024;

  // A stateful predicate must be concurrent to enable this. The default keeps
  // predicate calls in input order and is therefore reproducible for counters,
  // generators, exception-at-N predicates, and other dynamic predicates.
  bool parallel_predicate = false;

  // Moving distinct records into distinct output slots is independent. The
  // serial path remains available for constrained or comparison workloads.
  bool parallel_gather = true;

  // Scratch memory (classification bits and chunk metadata) divided by
  // sizeof(Record) * input_size(). Output record storage is not scratch.
  double max_scratch_ratio = 1.2;
};

struct Failure {
  // Index in the original input vector.
  std::size_t index = 0;
  std::exception_ptr exception;
};

// A contiguous, move-only record container backed by uninitialized storage.
// Output slots can be filled in parallel without the mandatory zero/default
// initialization performed by std::vector::resize.
template <typename Record>
class RecordBuffer {
  static_assert(std::is_nothrow_move_constructible_v<Record>,
                "RecordBuffer requires a noexcept move constructor");

 public:
  using value_type = Record;
  using iterator = Record*;
  using const_iterator = const Record*;

  RecordBuffer() noexcept = default;
  ~RecordBuffer() { release(); }

  RecordBuffer(RecordBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        capacity_(std::exchange(other.capacity_, 0)) {}

  RecordBuffer& operator=(RecordBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  RecordBuffer(const RecordBuffer&) = delete;
  RecordBuffer& operator=(const RecordBuffer&) = delete;

  [[nodiscard]] Record* data() noexcept { return data_; }
  [[nodiscard]] const Record* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] iterator begin() noexcept { return data_; }
  [[nodiscard]] const_iterator begin() const noexcept { return data_; }
  [[nodiscard]] const_iterator cbegin() const noexcept { return data_; }
  [[nodiscard]] iterator end() noexcept {
    return data_ == nullptr ? nullptr : data_ + size_;
  }
  [[nodiscard]] const_iterator end() const noexcept {
    return data_ == nullptr ? nullptr : data_ + size_;
  }
  [[nodiscard]] const_iterator cend() const noexcept { return end(); }

  [[nodiscard]] Record& operator[](std::size_t index) noexcept {
    return data_[index];
  }
  [[nodiscard]] const Record& operator[](std::size_t index) const noexcept {
    return data_[index];
  }
  [[nodiscard]] Record& at(std::size_t index) {
    if (index >= size_) {
      throw std::out_of_range("RecordBuffer::at");
    }
    return data_[index];
  }
  [[nodiscard]] const Record& at(std::size_t index) const {
    if (index >= size_) {
      throw std::out_of_range("RecordBuffer::at");
    }
    return data_[index];
  }
  [[nodiscard]] Record& front() noexcept { return data_[0]; }
  [[nodiscard]] const Record& front() const noexcept { return data_[0]; }
  [[nodiscard]] Record& back() noexcept { return data_[size_ - 1]; }
  [[nodiscard]] const Record& back() const noexcept { return data_[size_ - 1]; }

  void reserve(std::size_t requested) {
    if (requested <= capacity_) {
      return;
    }
    std::allocator<Record> allocator;
    Record* replacement = allocator.allocate(requested);
    for (std::size_t index = 0; index < size_; ++index) {
      ::new (static_cast<void*>(replacement + index))
          Record(std::move(data_[index]));
    }
    destroy_and_deallocate(allocator);
    data_ = replacement;
    capacity_ = requested;
  }

  template <typename... Args>
  Record& emplace_back(Args&&... args) {
    if (size_ == capacity_) {
      reserve(capacity_ == 0 ? 1 : capacity_ * 2);
    }
    ::new (static_cast<void*>(data_ + size_))
        Record(std::forward<Args>(args)...);
    return data_[size_++];
  }

  void push_back(Record&& value) { emplace_back(std::move(value)); }

  // Used only after every slot in [0, count) has been placement-constructed.
  void unsafe_set_size(std::size_t count) noexcept {
    assert(count <= capacity_);
    size_ = count;
  }

  void clear() noexcept {
    if (data_ != nullptr) {
      std::destroy_n(data_, size_);
    }
    size_ = 0;
  }

 private:
  void destroy_and_deallocate(std::allocator<Record>& allocator) noexcept {
    if (data_ != nullptr) {
      std::destroy_n(data_, size_);
      allocator.deallocate(data_, capacity_);
    }
  }

  void release() noexcept {
    std::allocator<Record> allocator;
    destroy_and_deallocate(allocator);
    data_ = nullptr;
    size_ = 0;
    capacity_ = 0;
  }

  Record* data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t capacity_ = 0;
};

template <typename Record>
struct BatchPartitionResult {
  // Records for which the predicate returned true, in input order.
  RecordBuffer<Record> selected;

  // Records for which the predicate returned false, in input order. If the
  // predicate throws, the failing record and the entire remaining suffix are
  // placed here without further predicate calls.
  RecordBuffer<Record> rejected;

  std::optional<Failure> failure;
  // Sequential reference call count. With parallel_predicate enabled, workers
  // may evaluate records after the earliest failure; this count remains the
  // reproducible "stop at the first failure" count.
  std::size_t predicate_calls = 0;
  std::size_t scratch_bytes = 0;

  [[nodiscard]] bool ok() const noexcept { return !failure.has_value(); }
  [[nodiscard]] bool has_error() const noexcept { return failure.has_value(); }
  [[nodiscard]] std::size_t size() const noexcept {
    return selected.size() + rejected.size();
  }
};

namespace detail {

class StartGate {
 public:
  [[nodiscard]] bool wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return started_; });
    return cancelled_;
  }

  void release(bool cancelled) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cancelled_ = cancelled;
      started_ = true;
    }
    condition_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  bool started_ = false;
  bool cancelled_ = false;
};

inline std::size_t worker_count(const Options& options) {
  if (options.thread_count != 0) {
    return std::max<std::size_t>(1, options.thread_count);
  }
  const unsigned detected = std::thread::hardware_concurrency();
  return std::max<std::size_t>(1, detected == 0 ? 4U : detected);
}

inline std::size_t parallel_parts(const Options& options, std::size_t count) {
  const std::size_t threshold =
      std::max<std::size_t>(1, options.min_parallel_batch);
  return std::min(worker_count(options),
                  std::max<std::size_t>(1, count / threshold));
}

inline bool bit_is_set(const std::vector<std::uint64_t>& bits,
                       std::size_t index) noexcept {
  return (bits[index / 64] >> (index % 64)) & 1U;
}

inline void set_bit(std::vector<std::uint64_t>& bits,
                    std::size_t index) noexcept {
  bits[index / 64] |= std::uint64_t{1} << (index % 64);
}

inline std::size_t popcount(std::uint64_t value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<std::size_t>(__builtin_popcountll(value));
#else
  std::size_t count = 0;
  while (value != 0) {
    value &= value - 1;
    ++count;
  }
  return count;
#endif
}

inline std::size_t scratch_limit(std::size_t record_size,
                                 std::size_t count,
                                 double ratio) {
  if (ratio < 0.0) {
    return 0;
  }
  const long double bytes =
      static_cast<long double>(record_size) * static_cast<long double>(count);
  return static_cast<std::size_t>(bytes * ratio);
}

}  // namespace detail

template <typename Record, typename Predicate>
BatchPartitionResult<Record> stable_partition_batch(
    std::vector<Record>&& input, Predicate&& predicate,
    const Options& options = {}) {
  using Result = BatchPartitionResult<Record>;
  static_assert(std::is_nothrow_move_constructible_v<Record>,
                "Record must have a noexcept move constructor so ownership "
                "cannot be lost while a result is being assembled");

  Result result;
  const std::size_t count = input.size();
  if (count == 0) {
    return result;
  }

  const std::size_t bit_words = (count + 63) / 64;
  std::vector<std::uint64_t> selected_bits(bit_words, 0);

  const std::size_t workers = detail::parallel_parts(options, count);
  const std::size_t parallel_threshold =
      std::max<std::size_t>(1, options.min_parallel_batch);
  const bool parallel_predicate =
      options.parallel_predicate && workers > 1 && count >= parallel_threshold;

  std::size_t failed_index = count;
  std::exception_ptr failed_exception;
  std::size_t calls = 0;
  std::size_t transient_scratch_bytes = 0;

  auto invoke_predicate = [&](std::size_t index) {
    if constexpr (std::is_invocable_r_v<bool, Predicate&,
                                         const Record&>) {
      return std::invoke(predicate, std::as_const(input[index]));
    } else {
      return static_cast<bool>(std::invoke(predicate, input[index]));
    }
  };

  auto classify_serially = [&] {
    for (std::size_t index = 0; index < count; ++index) {
      ++calls;
      try {
        if (invoke_predicate(index)) {
          detail::set_bit(selected_bits, index);
        }
      } catch (...) {
        failed_index = index;
        failed_exception = std::current_exception();
        break;
      }
    }
  };

  if (!parallel_predicate) {
    classify_serially();
  } else {
    std::vector<Failure> failures(workers);
    std::vector<std::uint8_t> has_failure(workers, 0);
    std::vector<std::vector<std::uint64_t>> local_bits(workers);
    std::vector<std::thread> threads;
    threads.reserve(workers);
    detail::StartGate gate;
    bool launch_failed = false;

    const std::size_t block = (count + workers - 1) / workers;

    try {
      for (std::size_t worker = 0; worker < workers; ++worker) {
        const std::size_t begin = worker * block;
        const std::size_t end = std::min(count, begin + block);
        if (begin >= end) {
          continue;
        }
        local_bits[worker].assign((end - begin + 63) / 64, 0);
        threads.emplace_back([&, worker, begin, end] {
          if (gate.wait()) {
            return;
          }
          for (std::size_t index = begin; index < end; ++index) {
            try {
              if (invoke_predicate(index)) {
                detail::set_bit(local_bits[worker], index - begin);
              }
            } catch (...) {
              failures[worker].index = index;
              failures[worker].exception = std::current_exception();
              has_failure[worker] = 1;
              return;
            }
          }
        });
      }
    } catch (...) {
      launch_failed = true;
    }
    gate.release(launch_failed);
    for (std::thread& thread : threads) {
      thread.join();
    }
    for (const auto& bits : local_bits) {
      transient_scratch_bytes += bits.capacity() * sizeof(std::uint64_t);
    }

    if (launch_failed) {
      classify_serially();
    } else {
      calls = count;
      for (std::size_t worker = 0; worker < workers; ++worker) {
        if (has_failure[worker] && failures[worker].index < failed_index) {
          failed_index = failures[worker].index;
          failed_exception = failures[worker].exception;
        }
        const std::size_t begin = worker * block;
        const std::size_t end = std::min(count, begin + block);
        const std::size_t merge_end =
            has_failure[worker] ? failures[worker].index : end;
        for (std::size_t offset = begin; offset < merge_end; ++offset) {
          if (detail::bit_is_set(local_bits[worker], offset - begin)) {
            detail::set_bit(selected_bits, offset);
          }
        }
      }
      if (failed_index != count) {
        // Results at or after the first failure are deliberately not trusted.
        for (std::size_t index = failed_index; index < count; ++index) {
          selected_bits[index / 64] &=
              ~(std::uint64_t{1} << (index % 64));
        }
        calls = failed_index + 1;
      }
    }
  }

  std::size_t selected_count = 0;
  for (std::uint64_t word : selected_bits) {
    selected_count += detail::popcount(word);
  }
  const std::size_t rejected_count = count - selected_count;

  const std::size_t chunk_size =
      std::max<std::size_t>(1, options.gather_chunk_size);
  const std::size_t chunks = (count + chunk_size - 1) / chunk_size;
  struct Chunk {
    std::size_t begin;
    std::size_t end;
    std::size_t selected_before;
    std::size_t rejected_before;
  };
  std::vector<Chunk> chunk_info(chunks);

  std::size_t selected_before = 0;
  std::size_t rejected_before = 0;
  for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
    const std::size_t begin = chunk * chunk_size;
    const std::size_t end = std::min(count, begin + chunk_size);
    chunk_info[chunk] = {begin, end, selected_before, rejected_before};
    for (std::size_t index = begin; index < end; ++index) {
      if (detail::bit_is_set(selected_bits, index)) {
        ++selected_before;
      } else {
        ++rejected_before;
      }
    }
  }

  result.scratch_bytes =
      selected_bits.capacity() * sizeof(std::uint64_t) +
      chunk_info.capacity() * sizeof(Chunk) + transient_scratch_bytes;
  const std::size_t limit = detail::scratch_limit(
      sizeof(Record), count, options.max_scratch_ratio);
  // Fixed container metadata dominates very small batches. The ratio is a
  // budget on record storage, not a 40-byte minimum allocation.
  if (count >= 1024 && result.scratch_bytes > limit) {
    throw std::length_error("stable_partition_batch scratch budget exceeded");
  }

  auto gather_serially = [&] {
    result.selected.reserve(selected_count);
    result.rejected.reserve(rejected_count);
    for (std::size_t index = 0; index < count; ++index) {
      if (detail::bit_is_set(selected_bits, index)) {
        result.selected.emplace_back(std::move(input[index]));
      } else {
        result.rejected.emplace_back(std::move(input[index]));
      }
    }
  };

  const bool gather_in_parallel =
      options.parallel_gather && count >= parallel_threshold &&
      detail::worker_count(options) > 1;

  if (!gather_in_parallel) {
    gather_serially();
  } else {
    // Allocate raw output storage first. No record is moved until every worker
    // has been created, so a thread-launch failure can fall back safely.
    result.selected.reserve(selected_count);
    result.rejected.reserve(rejected_count);

    const std::size_t gather_workers =
        std::min(detail::worker_count(options), chunks);
    std::vector<std::thread> threads;
    threads.reserve(gather_workers);
    detail::StartGate gate;
    bool launch_failed = false;
    const std::size_t chunk_block =
        (chunks + gather_workers - 1) / gather_workers;

    try {
      for (std::size_t worker = 0; worker < gather_workers; ++worker) {
        const std::size_t begin_chunk = worker * chunk_block;
        const std::size_t end_chunk =
            std::min(chunks, begin_chunk + chunk_block);
        if (begin_chunk >= end_chunk) {
          continue;
        }
        threads.emplace_back([&, begin_chunk, end_chunk] {
          if (gate.wait()) {
            return;
          }
          for (std::size_t chunk = begin_chunk; chunk < end_chunk; ++chunk) {
            const Chunk& info = chunk_info[chunk];
            std::size_t selected_pos = info.selected_before;
            std::size_t rejected_pos = info.rejected_before;
            for (std::size_t index = info.begin; index < info.end; ++index) {
              if (detail::bit_is_set(selected_bits, index)) {
                ::new (static_cast<void*>(result.selected.data() +
                                          selected_pos++))
                    Record(std::move(input[index]));
              } else {
                ::new (static_cast<void*>(result.rejected.data() +
                                          rejected_pos++))
                    Record(std::move(input[index]));
              }
            }
          }
        });
      }
    } catch (...) {
      launch_failed = true;
    }
    gate.release(launch_failed);
    for (std::thread& thread : threads) {
      thread.join();
    }

    if (launch_failed) {
      gather_serially();
    } else {
      result.selected.unsafe_set_size(selected_count);
      result.rejected.unsafe_set_size(rejected_count);
    }
  }

  if (failed_index != count) {
    result.failure = Failure{failed_index, failed_exception};
  }
  result.predicate_calls = calls;
  return result;
}

class StablePartitionBatchProcessor {
 public:
  explicit StablePartitionBatchProcessor(Options options = {})
      : options_(std::move(options)) {}

  template <typename Record, typename Predicate>
  BatchPartitionResult<Record> process(std::vector<Record>&& input,
                                       Predicate&& predicate) const {
    return stable_partition_batch<Record>(
        std::move(input), std::forward<Predicate>(predicate), options_);
  }

  [[nodiscard]] const Options& options() const noexcept { return options_; }

 private:
  Options options_;
};

using BatchPartitioner = StablePartitionBatchProcessor;

}  // namespace spb
