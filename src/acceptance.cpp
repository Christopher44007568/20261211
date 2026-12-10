#include "swq/stable_weight_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Queue = swq::StableWeightQueue<std::uint64_t, std::int64_t, std::uint64_t>;
using Record = Queue::Record;

struct RefRecord {
    std::uint64_t key;
    std::int64_t weight;
    std::uint64_t payload;
    std::uint64_t sequence;
    bool active = true;
};

struct Reference {
    std::vector<RefRecord> records;
    std::uint64_t next_sequence = 1;

    bool insert(std::uint64_t key, std::int64_t weight, std::uint64_t payload) {
        if (find(key) != nullptr) {
            return false;
        }
        records.push_back({key, weight, payload, next_sequence++, true});
        return true;
    }

    bool update(std::uint64_t key, std::int64_t weight) {
        RefRecord* item = find(key);
        if (item == nullptr) {
            return false;
        }
        item->weight = weight;
        return true;
    }

    RefRecord* find(std::uint64_t key) {
        for (RefRecord& item : records) {
            if (item.active && item.key == key) {
                return &item;
            }
        }
        return nullptr;
    }

    std::vector<RefRecord> ordered() const {
        std::vector<RefRecord> result;
        for (const RefRecord& item : records) {
            if (item.active) {
                result.push_back(item);
            }
        }
        std::sort(result.begin(), result.end(), [](const RefRecord& a, const RefRecord& b) {
            if (a.weight != b.weight) {
                return a.weight > b.weight;
            }
            return a.sequence < b.sequence;
        });
        return result;
    }

    std::vector<RefRecord> pop_batch(std::size_t capacity) {
        std::vector<RefRecord> order = ordered();
        const std::size_t count = std::min(capacity, order.size());
        std::vector<RefRecord> removed;
        removed.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            removed.push_back(order[i]);
            if (RefRecord* live = find(order[i].key)) {
                live->active = false;
            }
        }
        return removed;
    }
};

struct CheckResult {
    std::string name;
    bool passed;
    std::string detail;
};

std::vector<CheckResult> checks;
int failures = 0;

void check(bool condition, const std::string& name, const std::string& detail = "") {
    checks.push_back({name, condition, detail});
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << name;
        if (!detail.empty()) {
            std::cerr << " -- " << detail;
        }
        std::cerr << '\n';
    } else {
        std::cout << "PASS: " << name;
        if (!detail.empty()) {
            std::cout << " -- " << detail;
        }
        std::cout << '\n';
    }
}

bool same_record(const Record& actual, const RefRecord& expected) {
    return actual.key == expected.key && actual.weight == expected.weight &&
           actual.payload == expected.payload && actual.sequence == expected.sequence;
}

void check_records_equal(const std::string& name, const std::vector<Record>& actual,
                         const std::vector<RefRecord>& expected) {
    bool ok = actual.size() == expected.size();
    std::ostringstream detail;
    if (!ok) {
        detail << "size actual=" << actual.size() << " expected=" << expected.size();
    }
    for (std::size_t i = 0; ok && i < expected.size(); ++i) {
        if (i >= actual.size() || !same_record(actual[i], expected[i])) {
            ok = false;
            detail << "mismatch at " << i << ": actual=";
            if (i < actual.size()) {
                detail << "key=" << actual[i].key << ",weight=" << actual[i].weight
                       << ",payload=" << actual[i].payload << ",seq=" << actual[i].sequence;
            } else {
                detail << "<missing>";
            }
            detail << " expected key=" << expected[i].key << ",weight=" << expected[i].weight
                   << ",payload=" << expected[i].payload << ",seq=" << expected[i].sequence;
        }
    }
    check(ok, name, detail.str());
}

void test_empty_and_repeated_calls() {
    Queue q;
    Record buffer[4];
    check(q.size() == 0 && q.empty(), "empty_initial_state");
    check(q.pop_batch(buffer, 4) == 0, "pop_empty_buffer");
    check(q.pop_batch(nullptr, 4) == 0, "pop_null_output");
    check(q.pop_batch(buffer, 0) == 0, "pop_zero_capacity");
    Record peek;
    check(!q.peek(peek), "peek_empty");
    check(!q.update_weight(1, 10), "update_missing_key");
    check(!q.contains(1), "missing_key_not_present");

    check(q.insert(7, 3, 700), "insert_after_empty");
    check(q.pop_batch(buffer, 1) == 1 && buffer[0].key == 7 && buffer[0].weight == 3 &&
              buffer[0].payload == 700,
          "single_pop_content");
    check(q.pop_batch(buffer, 4) == 0, "repeated_pop_after_drain");
    check(q.pop_batch(buffer, 4) == 0, "second_repeated_empty_pop");
    check(q.size() == 0, "queue_empty_after_repeated_pops");
}

void test_equal_weights_fifo_and_updates() {
    Queue q;
    const std::uint64_t keys[] = {10, 20, 30, 40};
    for (std::uint64_t key : keys) {
        check(q.insert(key, 5, key * 100), "insert_equal_weight_" + std::to_string(key));
    }

    Record out[8];
    std::size_t n = q.pop_batch(out, 2);
    check(n == 2 && out[0].key == 10 && out[1].key == 20 &&
              out[0].sequence < out[1].sequence,
          "equal_weight_batch_keeps_insertion_order",
          "got " + std::to_string(out[0].key) + "," + std::to_string(out[1].key));

    // Update the oldest remaining key to the highest weight.
    check(q.update_weight(30, 100), "update_remaining_oldest");
    n = q.pop_batch(out, 4);
    check(n == 2, "remaining_batch_count", "got " + std::to_string(n));
    check(out[0].key == 30 && out[0].weight == 100, "updated_key_uses_new_weight");
    check(out[1].key == 40 && out[1].weight == 5, "remaining_equal_weight_fifo");
    check(q.empty(), "updated_scenario_drained");
}

void test_deterministic_named_scenario() {
    Queue q;
    Reference ref;

    struct Op {
        std::uint64_t key;
        std::int64_t weight;
        std::uint64_t payload;
    };
    const Op inserts[] = {
        {1, 1, 101}, {2, 1, 102}, {3, 2, 103}, {4, 2, 104},
        {5, 0, 105}, {6, -5, 106}, {7, 1, 107}, {8, 2, 108},
    };
    for (const Op& op : inserts) {
        check(q.insert(op.key, op.weight, op.payload) ==
                  ref.insert(op.key, op.weight, op.payload),
              "named_insert_" + std::to_string(op.key));
    }

    check(q.update_weight(2, 9), "named_update_2");
    check(ref.update(2, 9), "reference_update_2");
    check(q.update_weight(8, 9), "named_update_8");
    check(ref.update(8, 9), "reference_update_8");
    check(q.update_weight(3, INT64_MAX), "named_extreme_max");
    check(ref.update(3, INT64_MAX), "reference_extreme_max");
    check(q.update_weight(6, INT64_MIN), "named_extreme_min");
    check(ref.update(6, INT64_MIN), "reference_extreme_min");

    Record actual[16];
    std::vector<RefRecord> expected = ref.pop_batch(16);
    std::size_t n = q.pop_batch(actual, 16);
    std::vector<Record> actual_vector(actual, actual + n);
    check_records_equal("named_full_order", actual_vector, expected);

    check(q.size() == 0, "named_drained");
    check(q.pop_batch(actual, 16) == 0, "named_empty_repeat");
}

void test_duplicate_insert_and_upsert() {
    Queue q;
    check(q.insert(1, 1, 10), "duplicate_first_insert");
    check(!q.insert(1, 99, 990), "strict_duplicate_rejected");
    Record record;
    check(q.peek(record) && record.weight == 1 && record.payload == 10 &&
              record.sequence == 1,
          "rejected_duplicate_preserves_original");

    check(q.upsert(1, 7, 70), "upsert_existing_updates");
    check(q.peek(record) && record.weight == 7 && record.payload == 70 &&
              record.sequence == 1,
          "upsert_preserves_insert_sequence");
    check(q.upsert(2, 3, 30), "upsert_new_inserts");
    Record out[2];
    q.pop_batch(out, 2);
    check(out[0].key == 1 && out[0].weight == 7 && out[1].key == 2 && out[1].weight == 3,
          "upsert_order");
}

void test_large_equal_weight_stable_batches() {
    constexpr std::uint64_t n = 100000;
    Queue q;
    q.reserve(n);
    for (std::uint64_t i = 1; i <= n; ++i) {
        if (!q.insert(i, 0, i ^ 0x9e3779b97f4a7c15ULL)) {
            check(false, "large_equal_insert", "key " + std::to_string(i));
            return;
        }
    }

    Record batch[257];
    std::uint64_t expected_key = 1;
    while (!q.empty()) {
        const std::size_t want = 1 + (expected_key * 37) % 257;
        const std::size_t got = q.pop_batch(batch, want);
        for (std::size_t i = 0; i < got; ++i) {
            if (batch[i].key != expected_key || batch[i].weight != 0 ||
                batch[i].sequence != expected_key) {
                check(false, "large_equal_batch_order",
                      "expected key/seq " + std::to_string(expected_key) +
                          " got key=" + std::to_string(batch[i].key) +
                          " seq=" + std::to_string(batch[i].sequence));
                return;
            }
            ++expected_key;
        }
    }
    check(expected_key == n + 1, "large_equal_weight_fifo_all",
          "returned " + std::to_string(expected_key - 1) + " records");
    check(q.pop_batch(batch, 64) == 0, "large_equal_empty_repeat");
}

void test_random_differential(std::uint64_t seed, std::size_t steps) {
    Queue q;
    Reference ref;
    std::mt19937_64 rng(seed);
    std::vector<std::uint64_t> active_keys;
    active_keys.reserve(1024);
    Record output[32];

    for (std::size_t step = 0; step < steps; ++step) {
        const std::uint32_t choice = static_cast<std::uint32_t>(rng() % 100);

        if (active_keys.empty() || choice < 40) {
            const std::uint64_t key = 1 + rng() % 768;
            const std::int64_t weight = static_cast<std::int64_t>(rng() % 200001) - 100000;
            const std::uint64_t payload = rng();
            const bool queue_ok = q.insert(key, weight, payload);
            const bool reference_ok = ref.insert(key, weight, payload);
            if (queue_ok != reference_ok) {
                check(false, "random_insert_result_seed_" + std::to_string(seed),
                      "step=" + std::to_string(step) + " key=" + std::to_string(key));
                return;
            }
            if (queue_ok) {
                active_keys.push_back(key);
            }
        } else if (choice < 72 && !active_keys.empty()) {
            const std::uint64_t key = active_keys[rng() % active_keys.size()];
            std::int64_t weight;
            const std::uint32_t extreme = static_cast<std::uint32_t>(rng() % 100);
            if (extreme == 0) {
                weight = INT64_MAX;
            } else if (extreme == 1) {
                weight = INT64_MIN;
            } else {
                weight = static_cast<std::int64_t>(rng() % 200001) - 100000;
            }
            const bool queue_ok = q.update_weight(key, weight);
            const bool reference_ok = ref.update(key, weight);
            if (!queue_ok || !reference_ok) {
                check(false, "random_update_result", "step=" + std::to_string(step));
                return;
            }
        } else {
            const std::size_t capacity = static_cast<std::size_t>(rng() % 24);
            const std::size_t got = q.pop_batch(output, capacity);
            std::vector<RefRecord> expected = ref.pop_batch(capacity);
            std::vector<Record> actual(output, output + got);
            const std::string name = "random_pop_seed_" + std::to_string(seed) +
                                     "_step_" + std::to_string(step);
            if (got != expected.size()) {
                check(false, name,
                      "count got=" + std::to_string(got) +
                          " expected=" + std::to_string(expected.size()));
                return;
            }
            for (std::size_t i = 0; i < got; ++i) {
                if (!same_record(actual[i], expected[i])) {
                    check(false, name,
                          "mismatch i=" + std::to_string(i) +
                          " actual key=" + std::to_string(actual[i].key) +
                          " weight=" + std::to_string(actual[i].weight) +
                          " seq=" + std::to_string(actual[i].sequence) +
                          " expected key=" + std::to_string(expected[i].key) +
                          " weight=" + std::to_string(expected[i].weight) +
                          " seq=" + std::to_string(expected[i].sequence));
                    return;
                }
            }

            for (const RefRecord& removed : expected) {
                active_keys.erase(
                    std::remove(active_keys.begin(), active_keys.end(), removed.key),
                    active_keys.end());
            }

            if (step % 25 == 0 || active_keys.empty()) {
                const std::vector<Record> snapshot = q.snapshot();
                const std::vector<RefRecord> expected_snapshot = ref.ordered();
                if (snapshot.size() != expected_snapshot.size()) {
                    check(false, "random_snapshot_size",
                          "step=" + std::to_string(step));
                    return;
                }
                for (std::size_t i = 0; i < snapshot.size(); ++i) {
                    if (!same_record(snapshot[i], expected_snapshot[i])) {
                        check(false, "random_snapshot_order",
                              "seed=" + std::to_string(seed) +
                                  " step=" + std::to_string(step) +
                                  " index=" + std::to_string(i));
                        return;
                    }
                }
            }
        }
    }

    // Drain the final queue through arbitrary batch sizes and compare every
    // returned member with the reference.
    while (!q.empty()) {
        const std::size_t capacity = 1 + rng() % 17;
        const std::size_t got = q.pop_batch(output, capacity);
        std::vector<RefRecord> expected = ref.pop_batch(capacity);
        if (got != expected.size()) {
            check(false, "random_final_drain_count", "seed=" + std::to_string(seed));
            return;
        }
        for (std::size_t i = 0; i < got; ++i) {
            if (!same_record(output[i], expected[i])) {
                check(false, "random_final_drain_order", "seed=" + std::to_string(seed));
                return;
            }
        }
    }
    check(true, "random_differential_seed_" + std::to_string(seed),
          std::to_string(steps) + " interleaved operations matched brute-force reference");
}

std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

void write_report(const std::string& path, std::uint64_t seed, std::size_t steps) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::trunc);
    out << "{\n";
    out << "  \"tool\": \"stable-weight-queue-acceptance\",\n";
    out << "  \"passed\": " << (failures == 0 ? "true" : "false") << ",\n";
    out << "  \"seed\": " << seed << ",\n";
    out << "  \"steps_per_seed\": " << steps << ",\n";
    out << "  \"check_count\": " << checks.size() << ",\n";
    out << "  \"failure_count\": " << failures << ",\n";
    out << "  \"checks\": [\n";
    for (std::size_t i = 0; i < checks.size(); ++i) {
        const CheckResult& check_result = checks[i];
        out << "    {\"name\": \"" << json_escape(check_result.name) << "\", "
            << "\"passed\": " << (check_result.passed ? "true" : "false")
            << ", \"detail\": \"" << json_escape(check_result.detail) << "\"}"
            << (i + 1 == checks.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string report_path;
    std::uint64_t seed = 20261211ULL;
    std::size_t steps = 120000;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            report_path = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--quick") {
            steps = 20000;
        }
    }
    if (const char* env_steps = std::getenv("SWQ_ACCEPTANCE_STEPS")) {
        steps = static_cast<std::size_t>(std::strtoull(env_steps, nullptr, 10));
    }

    const auto started = std::chrono::steady_clock::now();

    test_empty_and_repeated_calls();
    test_equal_weights_fifo_and_updates();
    test_deterministic_named_scenario();
    test_duplicate_insert_and_upsert();
    test_large_equal_weight_stable_batches();
    test_random_differential(seed, steps);
    test_random_differential(seed + 1, steps / 2);
    test_random_differential(seed + 2, steps / 4);

    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);

    std::cout << "\nACCEPTANCE " << (failures == 0 ? "PASSED" : "FAILED") << " ("
              << checks.size() << " checks, " << elapsed.count() << " ms)\n";
    write_report(report_path, seed, steps);
    return failures == 0 ? 0 : 1;
}
