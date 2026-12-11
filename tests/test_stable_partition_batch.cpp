#include "stable_partition_batch.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "          \
                << #condition << '\n';                                         \
      ++failures;                                                              \
    }                                                                          \
  } while (false)

struct Record {
  int id = 0;
  int key = 0;
  std::unique_ptr<int> owner;

  Record() = default;
  Record(int id_value, int key_value)
      : id(id_value), key(key_value), owner(std::make_unique<int>(id_value)) {}
  Record(Record&&) noexcept = default;
  Record& operator=(Record&&) noexcept = default;
  Record(const Record&) = delete;
  Record& operator=(const Record&) = delete;
};

template <typename Container>
std::vector<int> ids(const Container& records) {
  std::vector<int> values;
  values.reserve(records.size());
  for (const Record& record : records) {
    values.push_back(record.id);
  }
  return values;
}

std::vector<Record> make_records(int count) {
  std::vector<Record> records;
  records.reserve(static_cast<std::size_t>(count));
  for (int index = 0; index < count; ++index) {
    records.emplace_back(index, index % 3);
  }
  return records;
}

template <typename Selected, typename Rejected>
void check_unique_owners(const Selected& selected, const Rejected& rejected,
                         std::size_t expected) {
  std::unordered_set<int*> owners;
  for (const auto* group : {&selected, &rejected}) {
    for (const Record& record : *group) {
      CHECK(record.owner != nullptr);
      if (record.owner) {
        CHECK(owners.insert(record.owner.get()).second);
      }
    }
  }
  CHECK(owners.size() == expected);
}

void test_empty_and_duplicate_keys() {
  bool called = false;
  auto empty = spb::stable_partition_batch(
      std::vector<Record>{},
      [&](const Record&) {
        called = true;
        return true;
      });
  CHECK(empty.ok());
  CHECK(empty.selected.empty());
  CHECK(empty.rejected.empty());
  CHECK(empty.predicate_calls == 0);
  CHECK(!called);

  std::vector<Record> input;
  const int keys[] = {2, 2, 1, 2, 1, 1, 2, 1, 2};
  for (int index = 0; index < 9; ++index) {
    input.emplace_back(index, keys[index]);
  }
  auto result = spb::stable_partition_batch(
      std::move(input), [](const Record& record) { return record.key == 2; });
  CHECK(ids(result.selected) == std::vector<int>({0, 1, 3, 6, 8}));
  CHECK(ids(result.rejected) == std::vector<int>({2, 4, 5, 7}));
  CHECK(result.size() == 9);
  CHECK(result.ok());
  check_unique_owners(result.selected, result.rejected, 9);
  for (const Record& record : input) {
    CHECK(record.owner == nullptr);
  }
}

void test_empty_record_type() {
  struct Empty {
    Empty() = default;
    Empty(Empty&&) noexcept = default;
    Empty& operator=(Empty&&) noexcept = default;
  };
  std::vector<Empty> input(1000);
  int calls = 0;
  auto result = spb::stable_partition_batch(
      std::move(input), [&](const Empty&) {
        ++calls;
        return false;
      });
  CHECK(result.selected.empty());
  CHECK(result.rejected.size() == 1000);
  CHECK(result.size() == 1000);
  CHECK(calls == 1000);
  CHECK(result.scratch_bytes <= 1000 * sizeof(Empty) * 2);
}

void test_dynamic_predicate_exception_keeps_suffix() {
  auto input = make_records(8);
  int calls = 0;
  auto result = spb::stable_partition_batch(
      std::move(input), [&](const Record&) {
        ++calls;
        if (calls == 5) {
          throw std::runtime_error("predicate boom");
        }
        return (calls % 2) != 0;
      });

  CHECK(result.has_error());
  CHECK(result.failure.has_value());
  CHECK(result.failure->index == 4);
  CHECK(result.failure->exception != nullptr);
  CHECK(result.predicate_calls == 5);
  CHECK(calls == 5);
  CHECK(ids(result.selected) == std::vector<int>({0, 2}));
  CHECK(ids(result.rejected) == std::vector<int>({1, 3, 4, 5, 6, 7}));
  CHECK(result.size() == 8);
  check_unique_owners(result.selected, result.rejected, 8);
  for (const Record& record : input) {
    CHECK(record.owner == nullptr);
  }
  try {
    std::rethrow_exception(result.failure->exception);
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) == "predicate boom");
  }
}

void test_exception_boundaries() {
  auto first_input = make_records(4);
  auto first = spb::stable_partition_batch(
      std::move(first_input), [](const Record&) -> bool {
        throw std::runtime_error("first");
      });
  CHECK(first.failure->index == 0);
  CHECK(first.predicate_calls == 1);
  CHECK(first.selected.empty());
  CHECK(ids(first.rejected) == std::vector<int>({0, 1, 2, 3}));
  check_unique_owners(first.selected, first.rejected, 4);

  auto last_input = make_records(5);
  int calls = 0;
  auto last = spb::stable_partition_batch(
      std::move(last_input), [&](const Record& record) {
        ++calls;
        if (calls == 5) {
          throw 42;
        }
        return record.id % 2 == 0;
      });
  CHECK(last.failure->index == 4);
  CHECK(last.predicate_calls == 5);
  CHECK(ids(last.selected) == std::vector<int>({0, 2}));
  CHECK(ids(last.rejected) == std::vector<int>({1, 3, 4}));
  CHECK(last.size() == 5);
  check_unique_owners(last.selected, last.rejected, 5);
}

void test_non_default_constructible_fallback() {
  struct NoDefault {
    int id;
    explicit NoDefault(int value) : id(value) {}
    NoDefault(NoDefault&&) noexcept = default;
    NoDefault& operator=(NoDefault&&) noexcept = default;
    NoDefault(const NoDefault&) = delete;
    NoDefault& operator=(const NoDefault&) = delete;
  };
  std::vector<NoDefault> input;
  input.reserve(50000);
  for (int index = 0; index < 50000; ++index) {
    input.emplace_back(index);
  }
  spb::Options options;
  options.thread_count = 4;
  options.min_parallel_batch = 1024;
  auto result = spb::stable_partition_batch<NoDefault>(
      std::move(input), [](const NoDefault& value) { return value.id % 5 == 0; },
      options);
  CHECK(result.selected.size() == 10000);
  CHECK(result.rejected.size() == 40000);
  for (std::size_t index = 0; index < result.selected.size(); ++index) {
    CHECK(result.selected[index].id == static_cast<int>(index * 5));
  }
}

void test_parallel_exception_is_reproducible() {
  spb::Options options;
  options.thread_count = 4;
  options.min_parallel_batch = 1024;
  options.gather_chunk_size = 1000;
  options.parallel_predicate = true;
  options.parallel_gather = true;

  constexpr int count = 100001;
  constexpr int throw_at = 77777;
  auto run = [&] {
    auto input = make_records(count);
    return spb::stable_partition_batch(
        std::move(input),
        [](const Record& record) {
          if (record.id == throw_at) {
            throw std::runtime_error("parallel boom");
          }
          return record.id % 2 == 0;
        },
        options);
  };

  auto first = run();
  auto second = run();
  CHECK(first.has_error());
  CHECK(second.has_error());
  CHECK(first.failure->index == throw_at);
  CHECK(second.failure->index == throw_at);
  CHECK(first.size() == count);
  CHECK(second.size() == count);
  CHECK(first.selected.size() == (throw_at + 1) / 2);
  CHECK(first.rejected.size() == count - first.selected.size());
  CHECK(ids(first.selected) == ids(second.selected));
  CHECK(ids(first.rejected) == ids(second.rejected));
  CHECK(first.rejected.front().id == 1);
  CHECK(first.rejected[first.rejected.size() - 1].id == count - 1);
  for (int index = throw_at; index < count; ++index) {
    CHECK(first.rejected[index - first.selected.size()].id == index);
  }
  CHECK(first.scratch_bytes <= sizeof(Record) * count * 12 / 10);
  check_unique_owners(first.selected, first.rejected, count);
}

void test_consecutive_batches_of_different_sizes() {
  spb::Options options;
  options.thread_count = 4;
  options.min_parallel_batch = 1024;
  options.gather_chunk_size = 4096;
  options.parallel_predicate = true;
  options.parallel_gather = true;
  spb::StablePartitionBatchProcessor processor(options);

  const int sizes[] = {0, 1, 17, 1024, 1025, 16384, 16385, 98307, 100003};
  for (int size : sizes) {
    auto input = make_records(size);
    auto result = processor.process(
        std::move(input),
        [](const Record& record) { return record.key != 1; });
    std::vector<int> expected_selected;
    std::vector<int> expected_rejected;
    for (int index = 0; index < size; ++index) {
      if (index % 3 != 1) {
        expected_selected.push_back(index);
      } else {
        expected_rejected.push_back(index);
      }
    }
    CHECK(result.ok());
    CHECK(result.size() == static_cast<std::size_t>(size));
    CHECK(ids(result.selected) == expected_selected);
    CHECK(ids(result.rejected) == expected_rejected);
    if (size >= 1024) {
      CHECK(result.scratch_bytes <=
            sizeof(Record) * static_cast<std::size_t>(size) * 12 / 10);
    }
    check_unique_owners(result.selected, result.rejected,
                        static_cast<std::size_t>(size));
  }
}

void test_scratch_budget_failure_preserves_input() {
  auto input = make_records(10000);
  spb::Options options;
  options.max_scratch_ratio = 0.0;
  bool rejected = false;
  try {
    auto result = spb::stable_partition_batch(
        std::move(input), [](const Record&) { return true; }, options);
    (void)result;
  } catch (const std::length_error&) {
    rejected = true;
  }
  CHECK(rejected);
  CHECK(input.size() == 10000);
  for (const Record& record : input) {
    CHECK(record.owner != nullptr);
  }
}

}  // namespace

int main() {
  test_empty_and_duplicate_keys();
  test_empty_record_type();
  test_dynamic_predicate_exception_keeps_suffix();
  test_exception_boundaries();
  test_non_default_constructible_fallback();
  test_parallel_exception_is_reproducible();
  test_consecutive_batches_of_different_sizes();
  test_scratch_budget_failure_preserves_input();

  if (failures != 0) {
    std::cerr << failures << " test checks failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "all stable partition batch tests passed\n";
  return EXIT_SUCCESS;
}
