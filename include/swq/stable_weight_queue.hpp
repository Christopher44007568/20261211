#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace swq {

enum class WeightDirection {
    HigherFirst,
    LowerFirst,
};

enum class TieOrder {
    InsertionSequence,
    Key,
};

// Stable dynamic priority queue.
//
// Ordering is (weight direction, insertion sequence or key).  Each key has one
// stable record slot.  The heap uses parallel arrays at heap positions; each
// heap position stores the stable record ID plus its current ordering fields.
// Swapping heap positions therefore touches contiguous ordering arrays and
// updates only the stable slot's heap-position map.
template <class Key = std::uint64_t,
          class Weight = std::int64_t,
          class Payload = std::uint64_t>
class StableWeightQueue {
public:
    struct Record {
        Key key{};
        Weight weight{};
        Payload payload{};
        std::uint64_t sequence = 0;
    };

    explicit StableWeightQueue(WeightDirection direction = WeightDirection::HigherFirst,
                               TieOrder tie_order = TieOrder::InsertionSequence)
        : direction_(direction), tie_order_(tie_order) {
        hash_.assign(kInitialHashCapacity, kEmptyU32);
    }

    void reserve(std::size_t expected) {
        keys_.reserve(expected);
        payloads_.reserve(expected);
        positions_.reserve(expected);
        heap_ids_.reserve(expected);
        heap_weights_.reserve(expected);
        heap_sequences_.reserve(expected);
        const std::size_t capacity = hash_capacity_for(expected);
        if (capacity > hash_.size()) {
            rehash(capacity);
        }
    }

    std::size_t size() const noexcept {
        return heap_ids_.size();
    }

    bool empty() const noexcept {
        return heap_ids_.empty();
    }

    // Strict insertion.  An active duplicate key is rejected without changing
    // the existing record's weight, payload, sequence, or ordering position.
    bool insert(Key key, Weight weight, Payload payload) {
        if (find_hash_slot(key) != kMissingSlot) {
            return false;
        }
        ensure_hash_capacity_for_insert();

        const std::uint32_t record_id = allocate_record_slot();
        keys_[record_id] = std::move(key);
        payloads_[record_id] = std::move(payload);

        const std::uint64_t sequence = next_sequence_++;
        const std::uint32_t heap_position = static_cast<std::uint32_t>(heap_ids_.size());
        positions_[record_id] = heap_position;

        heap_ids_.push_back(record_id);
        heap_weights_.push_back(std::move(weight));
        heap_sequences_.push_back(sequence);

        insert_hash_raw(keys_[record_id], record_id);
        sift_up(heap_position);
        return true;
    }

    // Insert a new key or update an active key.  Existing keys keep their
    // original insertion sequence.
    bool upsert(Key key, Weight weight, Payload payload) {
        const std::size_t slot = find_hash_slot(key);
        if (slot == kMissingSlot) {
            return insert(std::move(key), std::move(weight), std::move(payload));
        }

        const std::uint32_t record_id = hash_[slot];
        const std::uint32_t heap_position = positions_[record_id];
        heap_weights_[heap_position] = std::move(weight);
        payloads_[record_id] = std::move(payload);
        reposition(heap_position);
        return true;
    }

    bool update_weight(const Key& key, Weight new_weight) {
        const std::size_t slot = find_hash_slot(key);
        if (slot == kMissingSlot) {
            return false;
        }
        const std::uint32_t record_id = hash_[slot];
        const std::uint32_t heap_position = positions_[record_id];
        heap_weights_[heap_position] = std::move(new_weight);
        reposition(heap_position);
        return true;
    }

    bool contains(const Key& key) const {
        return find_hash_slot(key) != kMissingSlot;
    }

    bool weight_of(const Key& key, Weight& out) const {
        const std::size_t slot = find_hash_slot(key);
        if (slot == kMissingSlot) {
            return false;
        }
        const std::uint32_t record_id = hash_[slot];
        out = heap_weights_[positions_[record_id]];
        return true;
    }

    // Remove at most capacity records in canonical order into caller storage.
    std::size_t pop_batch(Record* output, std::size_t capacity) {
        if (output == nullptr || capacity == 0 || empty()) {
            return 0;
        }
        const std::size_t count = std::min(capacity, size());
        for (std::size_t i = 0; i < count; ++i) {
            Record record;
            if (!pop_one(record)) {
                return i;
            }
            output[i] = std::move(record);
        }
        return count;
    }

    bool pop_one(Record& output) {
        if (empty()) {
            return false;
        }

        const std::uint32_t root_id = heap_ids_[0];
        output = record_at_heap_position(0);
        erase_hash(keys_[root_id]);

        const std::uint32_t last_position = static_cast<std::uint32_t>(size() - 1);
        const std::uint32_t last_id = heap_ids_[last_position];
        if (last_position == 0) {
            pop_heap_back();
        } else {
            heap_ids_[0] = last_id;
            heap_weights_[0] = std::move(heap_weights_[last_position]);
            heap_sequences_[0] = heap_sequences_[last_position];
            positions_[last_id] = 0;
            pop_heap_back();
            sift_down(0);
        }

        // Recycle the stable slot.  positions_[slot] is reused as the free
        // list link while the slot is free.
        positions_[root_id] = free_head_;
        free_head_ = root_id;
        return true;
    }

    bool peek(Record& output) const {
        if (empty()) {
            return false;
        }
        output = record_at_heap_position(0);
        return true;
    }

    // Canonically ordered copy for differential tests and observability.
    std::vector<Record> snapshot() const {
        std::vector<Record> result;
        result.reserve(size());
        for (std::size_t i = 0; i < size(); ++i) {
            result.push_back(record_at_heap_position(i));
        }
        std::sort(result.begin(), result.end(),
                  [this](const Record& a, const Record& b) { return higher_records(a, b); });
        return result;
    }

    std::size_t allocated_bytes() const noexcept {
        return keys_.capacity() * sizeof(Key) +
               payloads_.capacity() * sizeof(Payload) +
               positions_.capacity() * sizeof(std::uint32_t) +
               heap_ids_.capacity() * sizeof(std::uint32_t) +
               heap_weights_.capacity() * sizeof(Weight) +
               heap_sequences_.capacity() * sizeof(std::uint64_t) +
               hash_.capacity() * sizeof(std::uint32_t);
    }

    std::size_t hash_capacity() const noexcept {
        return hash_.size();
    }

private:
    static constexpr std::uint32_t kEmptyU32 = 0xffffffffu;
    static constexpr std::size_t kMissingSlot = static_cast<std::size_t>(-1);
    static constexpr std::size_t kInitialHashCapacity = 17;
    static constexpr std::size_t kHeapArity = 4;
    static constexpr std::size_t kHashLoadNumerator = 80;
    static constexpr std::size_t kHashLoadDenominator = 100;

    WeightDirection direction_;
    TieOrder tie_order_;

    std::vector<Key> keys_;
    std::vector<Payload> payloads_;
    std::vector<std::uint32_t> positions_;

    std::vector<std::uint32_t> heap_ids_;
    std::vector<Weight> heap_weights_;
    std::vector<std::uint64_t> heap_sequences_;

    std::vector<std::uint32_t> hash_;
    std::uint32_t free_head_ = kEmptyU32;
    std::uint64_t next_sequence_ = 1;

    static std::uint64_t mix64(std::uint64_t value) noexcept {
        value += 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    std::size_t hash_home(const Key& key) const {
        const std::uint64_t raw = static_cast<std::uint64_t>(std::hash<Key>{}(key));
        return static_cast<std::size_t>(mix64(raw) % hash_.size());
    }

    static bool is_prime(std::uint32_t value) noexcept {
        if (value < 2) {
            return false;
        }
        if (value % 2 == 0) {
            return value == 2;
        }
        for (std::uint32_t divisor = 3; divisor <= value / divisor; divisor += 2) {
            if (value % divisor == 0) {
                return false;
            }
        }
        return true;
    }

    static std::uint32_t next_prime(std::uint32_t value) noexcept {
        while (!is_prime(value)) {
            ++value;
        }
        return value;
    }

    std::size_t hash_capacity_for(std::size_t expected) const {
        const std::uint64_t needed =
            (static_cast<std::uint64_t>(expected) * kHashLoadDenominator +
             kHashLoadNumerator - 1) /
            kHashLoadNumerator;
        const std::uint32_t target = static_cast<std::uint32_t>(std::max<std::uint64_t>(
            kInitialHashCapacity, needed));
        return static_cast<std::size_t>(next_prime(target));
    }

    void rehash(std::size_t new_capacity) {
        std::vector<std::uint32_t> old_table;
        old_table.swap(hash_);
        hash_.assign(new_capacity, kEmptyU32);
        for (std::size_t i = 0; i < heap_ids_.size(); ++i) {
            insert_hash_raw(keys_[heap_ids_[i]], heap_ids_[i]);
        }
    }

    void ensure_hash_capacity_for_insert() {
        const std::size_t new_size = size() + 1;
        const bool over_load =
            new_size * kHashLoadDenominator > hash_.size() * kHashLoadNumerator;
        if (over_load) {
            rehash(hash_capacity_for(new_size));
        }
    }

    std::uint32_t allocate_record_slot() {
        if (free_head_ != kEmptyU32) {
            const std::uint32_t record_id = free_head_;
            free_head_ = positions_[record_id];
            return record_id;
        }

        const std::uint32_t record_id = static_cast<std::uint32_t>(keys_.size());
        keys_.push_back(Key{});
        payloads_.push_back(Payload{});
        positions_.push_back(kEmptyU32);
        return record_id;
    }

    void pop_heap_back() {
        heap_ids_.pop_back();
        heap_weights_.pop_back();
        heap_sequences_.pop_back();
    }

    void insert_hash_raw(const Key& key, std::uint32_t record_id) {
        std::size_t slot = hash_home(key);
        while (hash_[slot] != kEmptyU32) {
            slot = (slot + 1) % hash_.size();
        }
        hash_[slot] = record_id;
    }

    std::size_t find_hash_slot(const Key& key) const {
        const std::size_t capacity = hash_.size();
        std::size_t slot = hash_home(key);
        for (std::size_t probes = 0; probes < capacity; ++probes) {
            const std::uint32_t record_id = hash_[slot];
            if (record_id == kEmptyU32) {
                return kMissingSlot;
            }
            if (keys_[record_id] == key) {
                return slot;
            }
            slot = (slot + 1) % capacity;
        }
        return kMissingSlot;
    }

    // Backward-shift deletion keeps linear-probing chains valid without
    // tombstones and avoids long-term table growth under insert/pop churn.
    void erase_hash(const Key& key) {
        const std::size_t deleted = find_hash_slot(key);
        if (deleted == kMissingSlot) {
            return;
        }

        const std::size_t capacity = hash_.size();
        hash_[deleted] = kEmptyU32;
        std::size_t hole = deleted;
        std::size_t candidate = (deleted + 1) % capacity;

        while (hash_[candidate] != kEmptyU32) {
            const std::uint32_t record_id = hash_[candidate];
            const std::size_t home = hash_home(keys_[record_id]);
            bool can_shift;
            if (candidate >= hole) {
                can_shift = (home <= hole || home > candidate);
            } else {
                can_shift = (home <= hole && home > candidate);
            }

            if (can_shift) {
                hash_[hole] = hash_[candidate];
                hash_[candidate] = kEmptyU32;
                hole = candidate;
            }
            candidate = (candidate + 1) % capacity;
        }
    }

    bool higher_at(std::size_t left, std::size_t right) const {
        const Weight& left_weight = heap_weights_[left];
        const Weight& right_weight = heap_weights_[right];
        if (left_weight != right_weight) {
            return direction_ == WeightDirection::HigherFirst ? left_weight > right_weight
                                                               : left_weight < right_weight;
        }
        if (tie_order_ == TieOrder::InsertionSequence) {
            return heap_sequences_[left] < heap_sequences_[right];
        }
        return keys_[heap_ids_[left]] < keys_[heap_ids_[right]];
    }

    bool higher_records(const Record& a, const Record& b) const {
        if (a.weight != b.weight) {
            return direction_ == WeightDirection::HigherFirst ? a.weight > b.weight
                                                               : a.weight < b.weight;
        }
        if (tie_order_ == TieOrder::InsertionSequence) {
            return a.sequence < b.sequence;
        }
        return a.key < b.key;
    }

    Record record_at_heap_position(std::size_t position) const {
        const std::uint32_t record_id = heap_ids_[position];
        return Record{keys_[record_id], heap_weights_[position], payloads_[record_id],
                      heap_sequences_[position]};
    }

    void swap_heap_positions(std::size_t i, std::size_t j) {
        if (i == j) {
            return;
        }
        std::swap(heap_ids_[i], heap_ids_[j]);
        std::swap(heap_weights_[i], heap_weights_[j]);
        std::swap(heap_sequences_[i], heap_sequences_[j]);
        positions_[heap_ids_[i]] = static_cast<std::uint32_t>(i);
        positions_[heap_ids_[j]] = static_cast<std::uint32_t>(j);
    }

    std::size_t sift_up(std::size_t position) {
        while (position > 0) {
            const std::size_t parent = (position - 1) / kHeapArity;
            if (!higher_at(position, parent)) {
                break;
            }
            swap_heap_positions(position, parent);
            position = parent;
        }
        return position;
    }

    std::size_t sift_down(std::size_t position) {
        const std::size_t count = size();
        while (true) {
            std::size_t best = position;
            const std::size_t first_child = position * kHeapArity + 1;
            for (std::size_t offset = 0; offset < kHeapArity; ++offset) {
                const std::size_t child = first_child + offset;
                if (child >= count) {
                    break;
                }
                if (higher_at(child, best)) {
                    best = child;
                }
            }
            if (best == position) {
                break;
            }
            swap_heap_positions(position, best);
            position = best;
        }
        return position;
    }

    void reposition(std::size_t position) {
        const std::size_t after_up = sift_up(position);
        if (after_up == position) {
            sift_down(position);
        }
    }
};

}  // namespace swq
