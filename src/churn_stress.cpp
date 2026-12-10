#include "swq/stable_weight_queue.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

using Queue = swq::StableWeightQueue<std::uint64_t, std::int64_t, std::uint64_t>;

static std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int main() {
    constexpr std::size_t kActive = 20'000;
    constexpr std::size_t kCycles = 200'000;
    Queue queue;
    queue.reserve(kActive);
    for (std::uint64_t key = 1; key <= kActive; ++key) {
        queue.insert(key, static_cast<std::int64_t>(mix(key) % 100000) - 50000, key);
    }

    const std::size_t initial_bytes = queue.allocated_bytes();
    std::size_t max_bytes = initial_bytes;
    std::uint64_t next_key = 1'000'000;
    std::uint64_t moved_records = 0;
    Queue::Record batch[64];

    for (std::size_t cycle = 0; cycle < kCycles; ++cycle) {
        const std::size_t want = 1 + mix(cycle ^ 0x1234) % 64;
        const std::size_t removed = queue.pop_batch(batch, want);
        if (removed != want) {
            std::cerr << "short batch at cycle " << cycle << " removed=" << removed << '\n';
            return 1;
        }
        moved_records += removed;
        for (std::size_t i = 0; i < removed; ++i) {
            const std::uint64_t key = next_key++;
            const std::int64_t weight =
                static_cast<std::int64_t>(mix(key ^ cycle) % 100000) - 50000;
            if (!queue.insert(key, weight, key)) {
                std::cerr << "churn insert rejected key=" << key << '\n';
                return 2;
            }
        }
        if (queue.size() != kActive) {
            std::cerr << "active size drifted: " << queue.size() << '\n';
            return 3;
        }
        max_bytes = std::max(max_bytes, queue.allocated_bytes());
        if (cycle % 50'000 == 0) {
            std::cout << "cycle=" << cycle << " size=" << queue.size()
                      << " bytes=" << queue.allocated_bytes() << '\n';
        }
    }

    std::cout << "churn complete cycles=" << kCycles << " removed_and_reinserted="
              << moved_records << " initial_bytes=" << initial_bytes
              << " max_bytes=" << max_bytes << " final_size=" << queue.size() << '\n';
    if (max_bytes != initial_bytes) {
        std::cerr << "memory grew during churn\n";
        return 4;
    }

    std::vector<Queue::Record> drained;
    drained.reserve(kActive);
    while (!queue.empty()) {
        const std::size_t got = queue.pop_batch(batch, 64);
        for (std::size_t i = 0; i < got; ++i) {
            drained.push_back(batch[i]);
        }
    }
    if (drained.size() != kActive) {
        std::cerr << "drain count mismatch\n";
        return 5;
    }
    for (std::size_t i = 1; i < drained.size(); ++i) {
        const auto& a = drained[i - 1];
        const auto& b = drained[i];
        if (a.weight < b.weight || (a.weight == b.weight && a.sequence > b.sequence)) {
            std::cerr << "final drain order invalid at " << i << '\n';
            return 6;
        }
    }
    std::cout << "CHURN CHECK PASS\n";
    return 0;
}
