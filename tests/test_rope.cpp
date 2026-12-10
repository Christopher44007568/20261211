#include "text_rope/rope.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using rope::Rope;
using rope::Reader;
using rope::Size;
using rope::npos;

int g_failures = 0;
std::mutex g_error_mutex;
std::string g_first_error;

void record_failure(const std::string& message) {
    ++g_failures;
    std::lock_guard<std::mutex> lock(g_error_mutex);
    if (g_first_error.empty()) {
        g_first_error = message;
    }
    std::cerr << "FAIL: " << message << '\n';
}

#define CHECK(condition)                                                         \
    do {                                                                         \
        if (!(condition)) {                                                      \
            record_failure(std::string(__FILE__) + ":" +                          \
                           std::to_string(__LINE__) + " CHECK(" #condition ")"); \
        }                                                                        \
    } while (false)

#define CHECK_EQ(actual, expected)                                                \
    do {                                                                         \
        auto actual_value = (actual);                                            \
        auto expected_value = (expected);                                        \
        if (!(actual_value == expected_value)) {                                \
            std::ostringstream stream;                                          \
            stream << __FILE__ << ":" << __LINE__ << " CHECK_EQ(" #actual       \
                      ", " #expected ") actual=" << actual_value                 \
                   << " expected=" << expected_value;                           \
            record_failure(stream.str());                                       \
        }                                                                        \
    } while (false)

#define CHECK_THROWS(expression, exception_type)                                  \
    do {                                                                         \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expression);                                                 \
        } catch (const exception_type&) {                                       \
            thrown = true;                                                      \
        } catch (...) {                                                         \
            record_failure(std::string(__FILE__) + ":" +                        \
                           std::to_string(__LINE__) + " expected " #exception_type); \
        }                                                                       \
        CHECK(thrown);                                                          \
    } while (false)

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::string pattern_chunk(Size index, Size length, std::uint64_t seed) {
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-.";
    std::string result;
    result.resize(length);
    std::uint64_t state = seed + index * 0x9e3779b97f4a7c15ULL;
    for (Size i = 0; i < length; ++i) {
        if (i % 17 == 0) {
            result[i] = static_cast<char>('A' + (index + i) % 26);
        } else {
            result[i] = alphabet[splitmix64(state) % (sizeof(alphabet) - 1)];
        }
    }
    return result;
}

void check_slice(const Rope& rope, const std::string& expected, Size offset,
                 Size length, const char* context) {
    Rope sliced = rope.slice(offset, length);
    const Size wanted_length =
        std::min(length, expected.size() - std::min(offset, expected.size()));
    CHECK_EQ(sliced.size(), wanted_length);

    std::string actual = sliced.to_string();
    std::string wanted = expected.substr(offset, wanted_length);
    if (actual != wanted) {
        record_failure(std::string(context) + " slice mismatch at offset " +
                       std::to_string(offset) + " length " +
                       std::to_string(length));
    }

    rope::StructureReport report = rope::validate_structure(sliced);
    if (!report.valid) {
        record_failure(std::string(context) + " invalid slice structure: " +
                       report.error);
    }
}

Rope build_rope(const std::vector<std::string>& chunks,
                std::string& expected) {
    Rope rope;
    expected.clear();
    for (Size i = 0; i < chunks.size(); ++i) {
        rope = rope + Rope(chunks[i]);
        expected += chunks[i];
        if (i % 37 == 0) {
            rope::StructureReport report = rope::validate_structure(rope);
            CHECK(report.valid);
        }
    }
    return rope;
}

void test_empty_and_basic() {
    std::cout << "[RUN] empty blocks and basic API\n";
    Rope empty_default;
    Rope empty_string("");
    Rope empty_null(static_cast<const char*>(nullptr));

    CHECK(empty_default.empty());
    CHECK(empty_string.empty());
    CHECK(empty_null.empty());
    CHECK_EQ(empty_default.size(), 0ULL);
    CHECK_EQ(empty_default.to_string(), std::string());
    CHECK_THROWS(empty_default.at(0), std::out_of_range);
    CHECK_THROWS(empty_default.slice(1), std::out_of_range);
    CHECK_THROWS(empty_default.reader().read_char(), std::out_of_range);

    Rope empty_slice_1 = empty_default.slice(0, 0);
    Rope empty_slice_2 = empty_string.slice(0, rope::npos);
    Rope tail_empty = Rope("abc").slice(3, 100);
    Rope zero_length = Rope("abc").slice(1, 0);
    CHECK(empty_slice_1.empty());
    CHECK(empty_slice_2.empty());
    CHECK(tail_empty.empty());
    CHECK(zero_length.empty());
    CHECK_EQ(tail_empty.to_string(), std::string());
    CHECK_EQ(zero_length.to_string(), std::string());

    Reader reader_1 = empty_slice_1.reader();
    Reader reader_2 = empty_slice_2.reader();
    Reader reader_3 = zero_length.reader();
    CHECK_EQ(reader_1.tell(), 0ULL);
    CHECK_EQ(reader_2.tell(), 0ULL);
    CHECK_EQ(reader_3.tell(), 0ULL);
    CHECK(reader_1.eof() && reader_2.eof() && reader_3.eof());
    CHECK_EQ(reader_1.read_all(), std::string());
    CHECK_EQ(reader_2.read_all(), std::string());
    CHECK_EQ(reader_3.read(16), std::string());
    CHECK_THROWS(reader_1.read_char(), std::out_of_range);
    reader_1.seek(0);
    reader_2.seek(0);
    reader_3.seek(0);
    CHECK_EQ(reader_1.tell(), 0ULL);
    CHECK_EQ(reader_2.tell(), 0ULL);
    CHECK_EQ(reader_3.tell(), 0ULL);

    Rope source("abcdefghij");
    Rope left = rope::concat(empty_default, source);
    Rope right = rope::concat(source, empty_string);
    CHECK(left.debug_root() == source.debug_root());
    CHECK(right.debug_root() == source.debug_root());
    CHECK_EQ(left.to_string(), std::string("abcdefghij"));
    CHECK_EQ(right.to_string(), std::string("abcdefghij"));

    std::string mutable_text = "mutable-source";
    Rope copied_text(mutable_text);
    mutable_text[0] = 'X';
    CHECK_EQ(copied_text.to_string(), std::string("mutable-source"));

    Rope moved_text = Rope::from_owned(std::string("moved-source"));
    CHECK_EQ(moved_text.to_string(), std::string("moved-source"));
}

void test_block_boundaries_and_equivalence() {
    std::cout << "[RUN] block boundaries and full equivalence\n";
    const Size lengths[] = {
        0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233,
        377, 610, 987, 1597, 4096, 4097};

    std::vector<std::string> chunks;
    std::vector<Size> boundaries;
    boundaries.push_back(0);
    Size total = 0;
    for (Size i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        chunks.push_back(pattern_chunk(i, lengths[i], 0x123456789abcdef0ULL));
        total += lengths[i];
        boundaries.push_back(total);
    }

    std::string expected;
    Rope rope = build_rope(chunks, expected);
    CHECK_EQ(rope.size(), total);
    CHECK_EQ(rope.to_string(), expected);

    rope::StructureReport report = rope::validate_structure(rope);
    CHECK(report.valid);
    CHECK_EQ(report.node_references, rope.memory_info().reachable_node_references);

    for (Size index = 0; index < total; ++index) {
        CHECK_EQ(rope.at(index), expected[index]);
        CHECK_EQ(rope[index], expected[index]);
    }

    for (Size boundary : boundaries) {
        for (Size delta = 0; delta <= 3; ++delta) {
            Size left_index = boundary >= delta ? boundary - delta : 0;
            if (left_index < total) {
                for (Size repeat = 0; repeat < 16; ++repeat) {
                    CHECK_EQ(rope.at(left_index), expected[left_index]);
                }
            }
            if (boundary + delta < total) {
                Size index = boundary + delta;
                for (Size repeat = 0; repeat < 16; ++repeat) {
                    CHECK_EQ(rope.at(index), expected[index]);
                }
            }
        }

        if (boundary <= total) {
            check_slice(rope, expected, boundary, 0, "boundary-zero");
            check_slice(rope, expected, boundary, 1, "boundary-one");
        }
        if (boundary > 0) {
            check_slice(rope, expected, boundary - 1, 1, "before-boundary");
        }
        if (boundary < total) {
            check_slice(rope, expected, boundary, 1, "at-boundary");
            check_slice(rope, expected, boundary,
                        std::min<Size>(17, total - boundary),
                        "cross-boundary");
        }
    }

    const Size fixed_lengths[] = {1, 2, 3, 7, 16, 17, 31, 32, 33,
                                   63, 64, 65, 127, 128, 129, 255,
                                   256, 257, 1024, 4096};
    for (Size length : fixed_lengths) {
        if (length > total) {
            continue;
        }
        for (Size offset = 0; offset + length <= total;
             offset += std::max<Size>(1, length / 7)) {
            check_slice(rope, expected, offset, length, "fixed-length");
        }
        check_slice(rope, expected, total - length, length, "tail-fixed");
    }

    std::mt19937_64 rng(0xabcdef1234567890ULL);
    for (Size trial = 0; trial < 5000; ++trial) {
        Size offset = rng() % total;
        Size max_length = total - offset;
        Size length = rng() % (max_length + 1);
        if (trial % 11 == 0) {
            length = std::min<Size>(length, 1);
        }
        check_slice(rope, expected, offset, length, "random-range");
    }

    CHECK_THROWS(rope.at(total), std::out_of_range);
    CHECK_THROWS(rope.at(total + 1), std::out_of_range);
    CHECK_THROWS(rope.slice(total + 1), std::out_of_range);
}

void test_randomized_properties_and_multi_rounds() {
    std::cout << "[RUN] randomized properties and multi-round calls\n";
    std::mt19937_64 rng(0x0123456789abcdefULL);

    for (Size trial = 0; trial < 1200; ++trial) {
        std::vector<std::string> chunks;
        Size chunk_count = 1 + rng() % 35;
        for (Size i = 0; i < chunk_count; ++i) {
            Size length = rng() % 48;
            chunks.push_back(pattern_chunk(i, length, rng()));
        }

        std::string expected;
        Rope rope = build_rope(chunks, expected);
        CHECK_EQ(rope.to_string(), expected);
        CHECK(rope::validate_structure(rope).valid);

        for (Size i = 0; i < expected.size(); ++i) {
            if ((i & 7) == 0 || i + 1 == expected.size()) {
                CHECK_EQ(rope.at(i), expected[i]);
            }
        }

        for (Size sample = 0; sample < 12; ++sample) {
            Size offset = rng() % (expected.size() + 1);
            Size length = rng() % (expected.size() - offset + 1);
            check_slice(rope, expected, offset, length, "property-slice");
        }

        Rope working = rope;
        std::string evolving = expected;
        for (Size round = 0; round < 24; ++round) {
            Size added_length = rng() % 37;
            std::string added = pattern_chunk(10000 + round, added_length, rng());
            working = working + Rope(added);
            evolving += added;

            CHECK_EQ(working.size(), evolving.size());
            if (round % 3 == 0) {
                CHECK_EQ(working.to_string(), evolving);
                CHECK(rope::validate_structure(working).valid);
            }

            Size offset = rng() % evolving.size();
            Size length = rng() % (evolving.size() - offset + 1);
            check_slice(working, evolving, offset, length, "multi-round");

            Reader reader = working.reader();
            Size read_pos = 0;
            while (read_pos < evolving.size()) {
                Size want_count = 1 + rng() % 64;
                std::string got = reader.read(want_count);
                std::string want =
                    evolving.substr(read_pos, got.size());
                if (got != want) {
                    record_failure("multi-round reader mismatch");
                    break;
                }
                read_pos += got.size();
            }
            CHECK_EQ(reader.tell(), evolving.size());
        }

        CHECK_EQ(rope.to_string(), expected);
    }
}

void test_long_shared_prefix_and_repeated_leaves() {
    std::cout << "[RUN] long shared prefix and repeated leaf nodes\n";
    const Size prefix_length = 300000;
    std::string prefix;
    prefix.resize(prefix_length);
    for (Size i = 0; i < prefix_length; ++i) {
        prefix[i] = static_cast<char>('A' + (i % 26));
        if (i % 1000 == 0) {
            prefix[i] = static_cast<char>('0' + (i / 1000) % 10);
        }
    }

    Rope prefix_rope = Rope(prefix);
    const rope::Node* prefix_node = prefix_rope.debug_root();
    const std::string tail_text = "TAIL-0060-BOUNDARY";
    Rope document = concat(prefix_rope, Rope(tail_text));
    CHECK(document.debug_root() != prefix_node);

    Rope prefix_view = document.slice(0, prefix_length);
    CHECK(prefix_view.debug_root() == prefix_node);
    CHECK_EQ(prefix_view.to_string(), prefix);

    Rope variant_a = concat(prefix_view, Rope("::A"));
    Rope variant_b = concat(prefix_view, Rope("::B"));
    CHECK_EQ(variant_a.at(prefix_length), ':');
    CHECK_EQ(variant_a.at(prefix_length + 2), 'A');
    CHECK_EQ(variant_b.at(prefix_length + 2), 'B');
    CHECK_EQ(prefix_view.at(prefix_length - 1), prefix[prefix_length - 1]);
    CHECK_EQ(prefix_rope.to_string(), prefix);

    rope::MemoryInfo prefix_memory = prefix_view.memory_info();
    CHECK_EQ(prefix_memory.unique_nodes, 1ULL);
    CHECK_EQ(prefix_memory.unique_leaf_nodes, 1ULL);
    CHECK_EQ(prefix_memory.text_length_bytes, prefix_length);
    CHECK(prefix_memory.allocated_bytes() <
          static_cast<Size>(1.5 * static_cast<double>(prefix_length)));

    const std::string leaf_text = "SHARED-LEAF-NODE-0123456789";
    Rope leaf = Rope(leaf_text);
    const rope::Node* leaf_node = leaf.debug_root();
    Rope repeated = leaf;
    std::string repeated_expected;
    const Size repetition_count = 512;
    const Size total_repetitions = repetition_count + 1;
    repeated_expected = leaf_text;
    repeated_expected.reserve(total_repetitions * leaf_text.size());

    for (Size i = 0; i < repetition_count; ++i) {
        repeated_expected += leaf_text;
        repeated = concat(repeated, leaf);
    }

    CHECK_EQ(repeated.size(), repeated_expected.size());
    CHECK_EQ(repeated.to_string(), repeated_expected);
    CHECK(rope::validate_structure(repeated).valid);

    rope::MemoryInfo repeated_memory = repeated.memory_info();
    CHECK_EQ(repeated_memory.unique_leaf_nodes, 1ULL);
    CHECK_EQ(repeated_memory.leaf_references, total_repetitions);
    CHECK(repeated_memory.reachable_node_references >=
          total_repetitions * 2 - 1);

    for (Size occurrence = 0; occurrence < total_repetitions; ++occurrence) {
        Size start = occurrence * leaf_text.size();
        Rope occurrence_view = repeated.slice(start, leaf_text.size());
        CHECK_EQ(occurrence_view.debug_root() != nullptr, true);
        CHECK_EQ(occurrence_view.to_string(), leaf_text);
        for (Size offset = 0; offset < leaf_text.size(); ++offset) {
            CHECK_EQ(repeated.at(start + offset), leaf_text[offset]);
        }
    }

    Rope block_a = concat(Rope("ABCD"), Rope("EFGH"));
    Rope dag = concat(block_a, block_a);
    CHECK_EQ(dag.to_string(), std::string("ABCDEFGHABCDEFGH"));
    rope::MemoryInfo dag_memory = dag.memory_info();
    CHECK_EQ(dag_memory.unique_nodes, 4ULL);
    CHECK_EQ(dag_memory.reachable_node_references, 7ULL);
    CHECK(rope::validate_structure(dag).valid);

    for (Size i = 0; i < 100; ++i) {
        CHECK_EQ(leaf.at(i % leaf_text.size()),
                 leaf_text[i % leaf_text.size()]);
        CHECK(leaf.debug_root() == leaf_node);
    }
}

void test_reader_isolation_and_interleaving() {
    std::cout << "[RUN] reader state isolation\n";
    std::vector<std::string> chunks;
    for (Size i = 0; i < 19; ++i) {
        chunks.push_back(pattern_chunk(i, 64 + i * 7, 99173ULL));
    }
    std::string expected;
    Rope rope = build_rope(chunks, expected);

    Reader first = rope.reader();
    Reader second = rope.reader();
    Reader third = rope.reader();

    CHECK_EQ(first.read(3), expected.substr(0, 3));
    CHECK_EQ(second.read(5), expected.substr(0, 5));
    CHECK_EQ(first.read(4), expected.substr(3, 4));
    third.seek(100);
    CHECK_EQ(third.read(10), expected.substr(100, 10));
    CHECK_EQ(second.read(2), expected.substr(5, 2));
    CHECK_EQ(first.tell(), 7ULL);
    CHECK_EQ(second.tell(), 7ULL);
    CHECK_EQ(third.tell(), 110ULL);
    CHECK_EQ(first.read_all(), expected.substr(7));
    CHECK(first.eof());

    Reader copied = first;
    CHECK(copied.eof());
    CHECK_EQ(copied.read(10), std::string());
    copied.seek(0);
    CHECK_EQ(copied.read(2), expected.substr(0, 2));
    CHECK(first.eof());
    CHECK_EQ(first.tell(), expected.size());

    second.seek(0);
    CHECK_EQ(second.read_all(), expected);
    CHECK(second.eof());

    Rope empty_view = rope.slice(expected.size() / 2, 0);
    Reader empty_reader_a = empty_view.reader();
    Reader empty_reader_b = empty_view.reader();
    CHECK_EQ(empty_reader_a.read_all(), std::string());
    CHECK_EQ(empty_reader_b.read_all(), std::string());
    empty_reader_a.seek(0);
    CHECK_EQ(empty_reader_a.tell(), 0ULL);
    CHECK_EQ(empty_reader_b.tell(), 0ULL);

    Reader parent_reader = rope.reader();
    CHECK_EQ(parent_reader.read(12), expected.substr(0, 12));
    CHECK_EQ(empty_reader_a.tell(), 0ULL);
}

void concurrent_worker(const Rope& rope, const std::string& expected,
                      unsigned worker_id, Size iterations,
                      std::atomic<Size>& failures,
                      std::mutex& error_mutex, std::string& first_error) {
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL + worker_id *
                                      0xbf58476d1ce4e5b9ULL);
    Reader reader = rope.reader();

    auto fail = [&](const std::string& message) {
        failures.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(error_mutex);
        if (first_error.empty()) {
            first_error = "worker " + std::to_string(worker_id) + ": " +
                          message;
        }
    };

    for (Size iteration = 0; iteration < iterations; ++iteration) {
        const unsigned mode = static_cast<unsigned>(rng() % 4);
        if (mode == 0) {
            Size index = rng() % expected.size();
            char actual = rope.at(index);
            if (actual != expected[index]) {
                fail("index mismatch at " + std::to_string(index));
            }
            for (Size repeat = 0; repeat < 8; ++repeat) {
                if (rope.at(index) != expected[index]) {
                    fail("repeated index mismatch");
                    break;
                }
            }
        } else if (mode == 1) {
            Size offset = rng() % expected.size();
            Size length = rng() % std::min<Size>(2048, expected.size() - offset + 1);
            Rope sliced = rope.slice(offset, length);
            std::string actual = sliced.to_string();
            std::string wanted = expected.substr(offset, actual.size());
            if (actual != wanted) {
                fail("concurrent slice mismatch");
            }
        } else if (mode == 2) {
            Size before = reader.tell();
            Size count = 1 + rng() % 256;
            std::string actual = reader.read(count);
            std::string wanted = expected.substr(before, actual.size());
            if (actual != wanted) {
                fail("concurrent reader state mismatch at " +
                     std::to_string(before));
            }
            if (reader.eof()) {
                reader.seek(0);
            }
        } else {
            Size boundary = rng() % expected.size();
            for (int delta = -2; delta <= 2; ++delta) {
                Size index = static_cast<Size>(
                    static_cast<std::ptrdiff_t>(boundary) + delta);
                if (index < expected.size() && rope.at(index) != expected[index]) {
                    fail("concurrent boundary mismatch");
                }
            }
            Rope empty_slice = rope.slice(boundary, 0);
            if (!empty_slice.empty() || !empty_slice.to_string().empty()) {
                fail("concurrent empty slice is not independent/empty");
            }
        }
    }
}

void test_concurrent_read_only() {
    std::cout << "[RUN] concurrent read-only access\n";
    const unsigned hardware_threads = std::thread::hardware_concurrency();
    const unsigned thread_count =
        std::getenv("ROPE_TEST_THREADS") != nullptr
            ? static_cast<unsigned>(std::atoi(std::getenv("ROPE_TEST_THREADS")))
            : std::max(4U, std::min(16U, hardware_threads));
    const Size iterations =
        std::getenv("ROPE_TEST_ITERATIONS") != nullptr
            ? static_cast<Size>(std::atoll(std::getenv("ROPE_TEST_ITERATIONS")))
            : 1200;

    std::vector<std::string> chunks;
    const Size chunk_count = 256;
    for (Size i = 0; i < chunk_count; ++i) {
        chunks.push_back(pattern_chunk(i, 257 + (i % 31) * 17,
                                       0x51a7e5));
    }
    std::string expected;
    Rope rope = build_rope(chunks, expected);
    CHECK_EQ(rope.to_string(), expected);
    CHECK(rope::validate_structure(rope).valid);

    std::atomic<Size> failures{0};
    std::mutex error_mutex;
    std::string first_error;
    std::vector<std::thread> threads;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned worker = 0; worker < thread_count; ++worker) {
        threads.emplace_back(concurrent_worker, std::cref(rope),
                             std::cref(expected), worker, iterations,
                             std::ref(failures), std::ref(error_mutex),
                             std::ref(first_error));
    }
    for (auto& thread : threads) {
        thread.join();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);

    CHECK_EQ(failures.load(), 0ULL);
    if (failures.load() != 0) {
        record_failure(first_error);
    }
    std::cout << "    threads=" << thread_count
              << " iterations_per_thread=" << iterations
              << " elapsed=" << elapsed.count() << " ms\n";

    CHECK_EQ(rope.to_string(), expected);
    CHECK(rope::validate_structure(rope).valid);
}

} // namespace

int main() {
    const auto start = std::chrono::steady_clock::now();
    test_empty_and_basic();
    test_block_boundaries_and_equivalence();
    test_randomized_properties_and_multi_rounds();
    test_long_shared_prefix_and_repeated_leaves();
    test_reader_isolation_and_interleaving();
    test_concurrent_read_only();

    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    if (g_failures != 0) {
        std::cerr << "\nROPE TESTS FAILED: " << g_failures
                  << " check(s) failed in " << elapsed.count() << " ms\n";
        return 1;
    }
    std::cout << "\nAll rope tests passed in " << elapsed.count()
              << " ms\n";
    return 0;
}
