// Exact sparse embedding-bag shard kernel.
//
// The kernel performs the same operations as the standard-library Python
// implementation: exact signed 64-bit IDs, SplitMix64 open-addressing lookups,
// one occurrence count per exact ID, coefficient-weighted bag outputs, and
// per-dimension gradient accumulation.  It never replaces an ID by its hash.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint64_t kGolden = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kMultiplier1 = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kMultiplier2 = 0x94d049bb133111ebULL;
constexpr int64_t kMissingId = -1;

uint64_t splitmix64(int64_t value, uint64_t seed) {
    uint64_t x = static_cast<uint64_t>(value) + seed + kGolden;
    x = (x ^ (x >> 30)) * kMultiplier1;
    x = (x ^ (x >> 27)) * kMultiplier2;
    return x ^ (x >> 31);
}

int32_t find_table_row(
    int64_t feature_id,
    const int64_t* table_ids,
    const int32_t* slot_rows,
    int32_t capacity,
    uint64_t seed
) {
    uint64_t slot = splitmix64(feature_id, seed ^ 0x5eed1234ULL)
                  % static_cast<uint64_t>(capacity);
    while (true) {
        int32_t row = slot_rows[static_cast<size_t>(slot)];
        if (row < 0) {
            return -1;
        }
        if (table_ids[row] == feature_id) {
            return row;
        }
        slot = (slot + 1) % static_cast<uint64_t>(capacity);
    }
}

struct LocalEntry {
    int64_t feature_id;
    uint64_t occurrence_count;
    int32_t table_row;
};

struct Update {
    int32_t unique_count;
    int32_t dim;
    int64_t* ids;
    uint64_t* counts;
    int32_t* table_rows;
    double* gradients;
    double* outputs;
};

int32_t find_or_create_local_row(
    int64_t feature_id,
    int32_t table_row,
    int32_t capacity,
    std::vector<int32_t>& local_slots,
    std::vector<LocalEntry>& entries,
    std::vector<double>& gradients,
    int dim
) {
    uint64_t slot = splitmix64(feature_id, 0x51ab5eEDULL)
                  % static_cast<uint64_t>(capacity);
    while (true) {
        int32_t local_row = local_slots[static_cast<size_t>(slot)];
        if (local_row < 0) {
            local_row = static_cast<int32_t>(entries.size());
            local_slots[static_cast<size_t>(slot)] = local_row;
            entries.push_back(LocalEntry{feature_id, 0, table_row});
            gradients.insert(gradients.end(), static_cast<size_t>(dim), 0.0);
            return local_row;
        }
        if (entries[static_cast<size_t>(local_row)].feature_id == feature_id) {
            return local_row;
        }
        slot = (slot + 1) % static_cast<uint64_t>(capacity);
    }
}

}  // namespace

extern "C" {

void seb_free_update(Update* update);

// Process one normalized local shard.  All input arrays remain owned by the
// caller.  The returned Update is owned by the caller and must be released
// with seb_free_update.  A null pointer indicates an invalid argument or an
// unregistered exact ID.
Update* seb_process_shard(
    const int64_t* ids,
    int64_t position_count,
    const uint64_t* offsets,
    int32_t bag_count,
    const double* coefficients,
    const double* grad_output,
    int32_t dim,
    const int64_t* table_ids,
    int32_t table_size,
    const int32_t* table_slots,
    int32_t table_capacity,
    uint64_t table_seed,
    const void* parameters,
    int32_t dtype_code,
    int64_t missing_id
) {
    if (dim <= 0 || bag_count < 0 || position_count < 0 ||
        offsets == nullptr || table_slots == nullptr ||
        table_capacity <= 0 || table_size < 0 ||
        (dtype_code != 0 && dtype_code != 1)) {
        return nullptr;
    }
    if (position_count > 0 &&
        (ids == nullptr || offsets == nullptr || coefficients == nullptr)) {
        return nullptr;
    }
    if (bag_count > 0 && grad_output == nullptr) {
        return nullptr;
    }
    if (table_size > 0 && (table_ids == nullptr || parameters == nullptr)) {
        return nullptr;
    }
    if (offsets[0] != 0 || offsets[static_cast<size_t>(bag_count)] >
        static_cast<uint64_t>(position_count)) {
        return nullptr;
    }

    size_t local_capacity = 1;
    while (local_capacity < static_cast<size_t>(position_count) * 2 + 1) {
        local_capacity <<= 1;
    }
    std::vector<int32_t> local_slots(local_capacity, -1);
    std::vector<LocalEntry> entries;
    entries.reserve(static_cast<size_t>(position_count));
    std::vector<double> gradients;
    gradients.reserve(static_cast<size_t>(position_count) * dim);
    std::vector<double> outputs(static_cast<size_t>(bag_count) * dim, 0.0);

    const float* parameters_float = static_cast<const float*>(parameters);
    const double* parameters_double = static_cast<const double*>(parameters);

    for (int32_t bag = 0; bag < bag_count; ++bag) {
        size_t start = static_cast<size_t>(offsets[static_cast<size_t>(bag)]);
        size_t end = static_cast<size_t>(offsets[static_cast<size_t>(bag + 1)]);
        size_t output_base = static_cast<size_t>(bag) * dim;
        size_t gradient_base = static_cast<size_t>(bag) * dim;

        for (size_t position = start; position < end; ++position) {
            int64_t feature_id = ids[position];
            if (feature_id == missing_id) {
                continue;
            }

            int32_t table_row = find_table_row(
                feature_id, table_ids, table_slots, table_capacity, table_seed
            );
            if (table_row < 0 || table_row >= table_size) {
                return nullptr;
            }

            int32_t local_row = find_or_create_local_row(
                feature_id,
                table_row,
                static_cast<int32_t>(local_capacity),
                local_slots,
                entries,
                gradients,
                dim
            );
            entries[static_cast<size_t>(local_row)].occurrence_count += 1;

            double coefficient = coefficients[position];
            if (coefficient == 0.0) {
                continue;
            }

            size_t parameter_base = static_cast<size_t>(table_row) * dim;
            size_t local_gradient_base = static_cast<size_t>(local_row) * dim;

            for (int32_t dimension = 0; dimension < dim; ++dimension) {
                double parameter_value = dtype_code == 0
                    ? static_cast<double>(
                        parameters_float[parameter_base + dimension])
                    : parameters_double[parameter_base + dimension];
                double upstream = grad_output[gradient_base + dimension];
                outputs[output_base + dimension] +=
                    coefficient * parameter_value;
                gradients[local_gradient_base + dimension] +=
                    coefficient * upstream;
            }
        }
    }

    Update* update = new (std::nothrow) Update();
    if (update == nullptr) {
        return nullptr;
    }
    update->unique_count = static_cast<int32_t>(entries.size());
    update->dim = dim;
    update->ids = static_cast<int64_t*>(
        std::malloc(sizeof(int64_t) * entries.size()));
    update->counts = static_cast<uint64_t*>(
        std::malloc(sizeof(uint64_t) * entries.size()));
    update->table_rows = static_cast<int32_t*>(
        std::malloc(sizeof(int32_t) * entries.size()));
    update->gradients = static_cast<double*>(
        std::malloc(sizeof(double) * gradients.size()));
    update->outputs = static_cast<double*>(
        std::malloc(sizeof(double) * outputs.size()));

    if (update->ids == nullptr || update->counts == nullptr ||
        update->table_rows == nullptr || update->gradients == nullptr ||
        update->outputs == nullptr) {
        seb_free_update(update);
        return nullptr;
    }

    for (size_t row = 0; row < entries.size(); ++row) {
        update->ids[row] = entries[row].feature_id;
        update->counts[row] = entries[row].occurrence_count;
        update->table_rows[row] = entries[row].table_row;
    }
    std::memcpy(
        update->gradients,
        gradients.data(),
        gradients.size() * sizeof(double)
    );
    std::memcpy(
        update->outputs,
        outputs.data(),
        outputs.size() * sizeof(double)
    );
    return update;
}

int seb_merge_updates(
    const int32_t* global_rows,
    const uint64_t* counts,
    const double* gradients,
    int32_t unique_count,
    int32_t dim,
    int32_t table_size,
    uint64_t* global_counts,
    double* global_gradients
) {
    if (global_rows == nullptr || counts == nullptr ||
        unique_count < 0 || dim <= 0 || table_size < 0 ||
        global_counts == nullptr) {
        return -1;
    }
    if (unique_count == 0) {
        return 0;
    }
    for (int32_t row = 0; row < unique_count; ++row) {
        int32_t global_row = global_rows[row];
        if (global_row < 0 || global_row >= table_size) {
            return -2;
        }
        global_counts[global_row] += counts[row];
        if (gradients != nullptr && global_gradients != nullptr) {
            size_t base = static_cast<size_t>(global_row) * dim;
            size_t local_base = static_cast<size_t>(row) * dim;
            for (int32_t dimension = 0; dimension < dim; ++dimension) {
                global_gradients[base + dimension] +=
                    gradients[local_base + dimension];
            }
        }
    }
    return 0;
}

void seb_free_update(Update* update) {
    if (update == nullptr) {
        return;
    }
    std::free(update->ids);
    std::free(update->counts);
    std::free(update->table_rows);
    std::free(update->gradients);
    std::free(update->outputs);
    delete update;
}

}  // extern "C"
