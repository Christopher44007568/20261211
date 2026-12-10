#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#endif

#define STDICT_MAGIC "STBDICT1"
#define STDICT_MAGIC_LEN 8u
#define STDICT_FORMAT_VERSION 1u
#define STDICT_ID_NONE 0u
#define STDICT_TABLE_EMPTY UINT32_MAX
#define STDICT_FLAG_ACTIVE 0x80000000u
#define STDICT_VERSION_MASK 0x7fffffffu

#define STDICT_OK 0
#define STDICT_ERR_INVALID (-1)
#define STDICT_ERR_INTERNAL (-2)
#define STDICT_ERR_UNKNOWN 2
#define STDICT_ERR_CAPACITY (-5)
#define STDICT_ERR_VERSION (-6)

typedef struct StdDict StdDict;

typedef struct StdRecord {
    uint32_t hash;
    uint32_t offset;
    uint32_t length;
    uint32_t lifecycle;
} StdRecord;

typedef struct StdStats {
    uint64_t struct_bytes;
    uint64_t table_bytes;
    uint64_t record_bytes;
    uint64_t pool_capacity_bytes;
    uint64_t allocated_bytes;
    uint64_t pool_used;
    uint32_t table_capacity;
    uint32_t record_count;
    uint32_t record_capacity;
    uint32_t pool_capacity;
    uint32_t format_version;
} StdStats;

typedef struct StdIDList {
    uint32_t *ids;
    size_t count;
    size_t capacity;
    uint64_t checksum;
} StdIDList;

struct StdDict {
    uint32_t *table;
    uint32_t table_capacity;
    uint32_t table_mask;
    StdRecord *records;
    uint32_t record_count;
    uint32_t record_capacity;
    uint8_t *pool;
    uint32_t pool_used;
    uint32_t pool_capacity;
};

static _Thread_local int last_error = STDICT_OK;

int stdict_last_error(void) {
    return last_error;
}

uint32_t stdict_format_version(void) {
    return STDICT_FORMAT_VERSION;
}

static uint32_t round_up_power_of_two(uint32_t value) {
    uint32_t result = 8u;
    while (result < value) {
        result <<= 1;
    }
    return result;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("sse4.2")))
static uint32_t crc32c_hardware(const uint8_t *data, size_t length) {
    uint32_t crc = UINT32_C(0xffffffff);

    while (length >= 8) {
        uint64_t word;
        memcpy(&word, data, sizeof(word));
        crc = (uint32_t)_mm_crc32_u64(crc, word);
        data += 8;
        length -= 8;
    }
    if (length >= 4) {
        uint32_t word;
        memcpy(&word, data, sizeof(word));
        crc = _mm_crc32_u32(crc, word);
        data += 4;
        length -= 4;
    }
    if (length >= 2) {
        uint16_t word;
        memcpy(&word, data, sizeof(word));
        crc = _mm_crc32_u16(crc, word);
        data += 2;
        length -= 2;
    }
    if (length > 0) {
        crc = _mm_crc32_u8(crc, *data);
    }
    return crc ^ UINT32_C(0xffffffff);
}
#endif

static uint32_t crc32c_software(const uint8_t *data, size_t length) {
    static uint32_t table[256];
    static int table_ready = 0;

    if (!table_ready) {
        for (uint32_t index = 0; index < 256; ++index) {
            uint32_t value = index;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value & 1u) ? (UINT32_C(0x82f63b78) ^ (value >> 1)) : (value >> 1);
            }
            table[index] = value;
        }
        table_ready = 1;
    }

    uint32_t crc = UINT32_C(0xffffffff);
    for (size_t index = 0; index < length; ++index) {
        crc = table[(crc ^ data[index]) & 0xffu] ^ (crc >> 8);
    }
    return crc ^ UINT32_C(0xffffffff);
}

/*
 * The table is only a filter. Every match is confirmed with the stored
 * length and byte comparison, so hash collisions cannot create wrong IDs.
 */
static uint32_t hash_bytes(const uint8_t *data, size_t length) {
#if defined(__x86_64__) || defined(_M_X64)
    static int has_sse42 = -1;
    if (has_sse42 < 0) {
        has_sse42 = __builtin_cpu_supports("sse4.2") ? 1 : 0;
    }
    if (has_sse42) {
        return crc32c_hardware(data, length);
    }
#endif
    return crc32c_software(data, length);
}

static int ensure_record_capacity(StdDict *dict) {
    if (dict->record_count < dict->record_capacity) {
        return STDICT_OK;
    }

    uint32_t new_capacity = dict->record_capacity ? dict->record_capacity * 2u : 256u;
    if (new_capacity < dict->record_capacity) {
        return STDICT_ERR_INTERNAL;
    }
    if (new_capacity < dict->record_count + 1u) {
        new_capacity = dict->record_count + 1u;
    }

    StdRecord *new_records = realloc(dict->records, (size_t)new_capacity * sizeof(StdRecord));
    if (new_records == NULL) {
        return STDICT_ERR_INTERNAL;
    }
    dict->records = new_records;
    dict->record_capacity = new_capacity;
    return STDICT_OK;
}

static int ensure_pool_capacity(StdDict *dict, uint32_t needed) {
    if (needed <= dict->pool_capacity) {
        return STDICT_OK;
    }

    uint32_t new_capacity = dict->pool_capacity ? dict->pool_capacity : 4096u;
    while (new_capacity < needed) {
        if (new_capacity > UINT32_MAX / 2u) {
            new_capacity = needed;
            break;
        }
        new_capacity *= 2u;
    }

    uint8_t *new_pool = realloc(dict->pool, new_capacity);
    if (new_pool == NULL) {
        return STDICT_ERR_INTERNAL;
    }
    dict->pool = new_pool;
    dict->pool_capacity = new_capacity;
    return STDICT_OK;
}

static int rebuild_table(StdDict *dict, uint32_t new_capacity) {
    uint32_t *new_table = malloc((size_t)new_capacity * sizeof(uint32_t));
    if (new_table == NULL) {
        return STDICT_ERR_INTERNAL;
    }
    memset(new_table, 0xff, (size_t)new_capacity * sizeof(uint32_t));

    uint32_t *old_table = dict->table;
    uint32_t old_capacity = dict->table_capacity;
    dict->table = new_table;
    dict->table_capacity = new_capacity;
    dict->table_mask = new_capacity - 1u;

    for (uint32_t index = 0; index < dict->record_count; ++index) {
        uint32_t position = dict->records[index].hash & dict->table_mask;
        while (dict->table[position] != STDICT_TABLE_EMPTY) {
            position = (position + 1u) & dict->table_mask;
        }
        dict->table[position] = index;
    }

    free(old_table);
    (void)old_capacity;
    return STDICT_OK;
}

StdDict *stdict_new(uint32_t expected_tokens) {
    StdDict *dict = calloc(1, sizeof(*dict));
    if (dict == NULL) {
        return NULL;
    }

    uint64_t wanted = (uint64_t)expected_tokens * 10u / 7u + 16u;
    uint32_t wanted_capacity = wanted > 0x40000000u ? 0x40000000u : (uint32_t)wanted;
    dict->table_capacity = round_up_power_of_two(wanted_capacity);
    dict->table_mask = dict->table_capacity - 1u;
    dict->table = malloc((size_t)dict->table_capacity * sizeof(uint32_t));
    if (dict->table == NULL) {
        free(dict);
        return NULL;
    }
    memset(dict->table, 0xff, (size_t)dict->table_capacity * sizeof(uint32_t));
    return dict;
}

void stdict_free(StdDict *dict) {
    if (dict == NULL) {
        return;
    }
    free(dict->table);
    free(dict->records);
    free(dict->pool);
    free(dict);
}

uint32_t stdict_record_count(const StdDict *dict) {
    return dict == NULL ? 0u : dict->record_count;
}

static StdRecord *find_record(StdDict *dict, const uint8_t *key, uint32_t length,
                              uint32_t hash, uint32_t *empty_slot) {
    uint32_t position = hash & dict->table_mask;
    while (dict->table[position] != STDICT_TABLE_EMPTY) {
        uint32_t record_index = dict->table[position];
        StdRecord *record = &dict->records[record_index];
        if (record->hash == hash && record->length == length &&
            memcmp(dict->pool + record->offset, key, length) == 0) {
            if (empty_slot != NULL) {
                *empty_slot = position;
            }
            return record;
        }
        position = (position + 1u) & dict->table_mask;
    }

    if (empty_slot != NULL) {
        *empty_slot = position;
    }
    return NULL;
}

int stdict_add(StdDict *dict, const uint8_t *key, size_t length,
               uint32_t *out_id, uint32_t *out_version, int *out_created) {
    static const uint8_t empty_key[1] = {0};
    if (dict == NULL || length > UINT32_MAX) {
        last_error = STDICT_ERR_INVALID;
        return STDICT_ERR_INVALID;
    }
    if (key == NULL) {
        key = empty_key;
    }

    uint32_t key_length = (uint32_t)length;
    uint32_t hash = hash_bytes(key, length);
    StdRecord *existing = find_record(dict, key, key_length, hash, NULL);
    if (existing != NULL) {
        uint32_t version = existing->lifecycle & STDICT_VERSION_MASK;
        if ((existing->lifecycle & STDICT_FLAG_ACTIVE) == 0) {
            if (version >= STDICT_VERSION_MASK) {
                last_error = STDICT_ERR_VERSION;
                return STDICT_ERR_VERSION;
            }
            existing->lifecycle = STDICT_FLAG_ACTIVE | (version + 1u);
        }
        if (out_id != NULL) {
            *out_id = (uint32_t)(existing - dict->records) + 1u;
        }
        if (out_version != NULL) {
            *out_version = existing->lifecycle & STDICT_VERSION_MASK;
        }
        if (out_created != NULL) {
            *out_created = 0;
        }
        last_error = STDICT_OK;
        return STDICT_OK;
    }

    if ((uint64_t)(dict->record_count + 1u) * 10u >
        (uint64_t)dict->table_capacity * 7u) {
        uint32_t new_capacity = round_up_power_of_two(dict->table_capacity * 2u);
        if (rebuild_table(dict, new_capacity) != STDICT_OK) {
            last_error = STDICT_ERR_INTERNAL;
            return STDICT_ERR_INTERNAL;
        }
    }

    int rc = ensure_record_capacity(dict);
    if (rc != STDICT_OK) {
        last_error = rc;
        return rc;
    }

    uint64_t needed_pool = (uint64_t)dict->pool_used + key_length;
    if (needed_pool > UINT32_MAX) {
        last_error = STDICT_ERR_INVALID;
        return STDICT_ERR_INVALID;
    }
    rc = ensure_pool_capacity(dict, (uint32_t)needed_pool);
    if (rc != STDICT_OK) {
        last_error = rc;
        return rc;
    }

    uint32_t record_index = dict->record_count;
    uint32_t offset = dict->pool_used;
    memcpy(dict->pool + offset, key, key_length);
    dict->pool_used += key_length;

    StdRecord *record = &dict->records[record_index];
    record->hash = hash;
    record->offset = offset;
    record->length = key_length;
    record->lifecycle = STDICT_FLAG_ACTIVE | 1u;
    dict->record_count += 1u;

    uint32_t position = hash & dict->table_mask;
    while (dict->table[position] != STDICT_TABLE_EMPTY) {
        position = (position + 1u) & dict->table_mask;
    }
    dict->table[position] = record_index;

    if (out_id != NULL) {
        *out_id = record_index + 1u;
    }
    if (out_version != NULL) {
        *out_version = 1u;
    }
    if (out_created != NULL) {
        *out_created = 1;
    }
    last_error = STDICT_OK;
    return STDICT_OK;
}

int stdict_lookup(StdDict *dict, const uint8_t *key, size_t length, int active_only,
                  uint32_t *out_id, uint32_t *out_version, uint32_t *out_flags) {
    static const uint8_t empty_key[1] = {0};
    if (dict == NULL || length > UINT32_MAX) {
        return STDICT_ERR_INVALID;
    }
    if (key == NULL) {
        key = empty_key;
    }

    uint32_t key_length = (uint32_t)length;
    uint32_t hash = hash_bytes(key, length);
    StdRecord *record = find_record(dict, key, key_length, hash, NULL);
    if (record == NULL) {
        return 1;
    }

    uint32_t flags = record->lifecycle & STDICT_FLAG_ACTIVE;
    if (active_only && flags == 0) {
        return 1;
    }
    if (out_id != NULL) {
        *out_id = (uint32_t)(record - dict->records) + 1u;
    }
    if (out_version != NULL) {
        *out_version = record->lifecycle & STDICT_VERSION_MASK;
    }
    if (out_flags != NULL) {
        *out_flags = flags;
    }
    return STDICT_OK;
}

int stdict_delete(StdDict *dict, const uint8_t *key, size_t length, int *out_changed) {
    static const uint8_t empty_key[1] = {0};
    if (dict == NULL || length > UINT32_MAX) {
        return STDICT_ERR_INVALID;
    }
    if (key == NULL) {
        key = empty_key;
    }

    uint32_t hash = hash_bytes(key, length);
    StdRecord *record = find_record(dict, key, (uint32_t)length, hash, NULL);
    if (record == NULL) {
        if (out_changed != NULL) {
            *out_changed = 0;
        }
        return 1;
    }

    uint32_t version = record->lifecycle & STDICT_VERSION_MASK;
    if ((record->lifecycle & STDICT_FLAG_ACTIVE) != 0) {
        if (version >= STDICT_VERSION_MASK) {
            return STDICT_ERR_VERSION;
        }
        record->lifecycle = version + 1u;
        if (out_changed != NULL) {
            *out_changed = 1;
        }
    } else if (out_changed != NULL) {
        *out_changed = 0;
    }
    return STDICT_OK;
}

int stdict_get_text(StdDict *dict, uint32_t identifier, const uint8_t **out_data,
                    uint32_t *out_length, uint32_t *out_version, uint32_t *out_flags) {
    if (dict == NULL || identifier == STDICT_ID_NONE || identifier > dict->record_count) {
        return STDICT_ERR_INVALID;
    }

    StdRecord *record = &dict->records[identifier - 1u];
    if (out_data != NULL) {
        *out_data = dict->pool + record->offset;
    }
    if (out_length != NULL) {
        *out_length = record->length;
    }
    if (out_version != NULL) {
        *out_version = record->lifecycle & STDICT_VERSION_MASK;
    }
    if (out_flags != NULL) {
        *out_flags = record->lifecycle & STDICT_FLAG_ACTIVE;
    }
    return STDICT_OK;
}

static int sink_reserve(StdIDList *sink, size_t needed, int allow_growth) {
    if (needed <= sink->capacity) {
        return STDICT_OK;
    }
    if (!allow_growth) {
        return STDICT_ERR_CAPACITY;
    }

    size_t new_capacity = sink->capacity ? sink->capacity + sink->capacity / 2u + 16u : 4096u;
    if (new_capacity < needed) {
        new_capacity = needed;
    }
    if (new_capacity > SIZE_MAX / sizeof(uint32_t)) {
        return STDICT_ERR_INTERNAL;
    }

    uint32_t *new_ids = realloc(sink->ids, new_capacity * sizeof(uint32_t));
    if (new_ids == NULL) {
        return STDICT_ERR_INTERNAL;
    }
    sink->ids = new_ids;
    sink->capacity = new_capacity;
    return STDICT_OK;
}

static int resolve_stream_token(StdDict *dict, const uint8_t *token, uint32_t length,
                                int create, uint32_t *identifier) {
    if (create) {
        return stdict_add(dict, token, length, identifier, NULL, NULL);
    }
    int rc = stdict_lookup(dict, token, length, 1, identifier, NULL, NULL);
    if (rc == 1) {
        return STDICT_ERR_UNKNOWN;
    }
    return rc;
}

static int scan_stream(StdDict *dict, const uint8_t *data, size_t length,
                       uint8_t separator, int create, int keep_empty,
                       StdIDList *sink, uint64_t *out_checksum, int allow_growth) {
    if (dict == NULL || data == NULL || sink == NULL) {
        return STDICT_ERR_INVALID;
    }

    size_t start = 0;
    uint64_t checksum = UINT64_C(0xcbf29ce484222325);

    while (start <= length) {
        const uint8_t *separator_position = memchr(data + start, separator, length - start);
        size_t end = separator_position != NULL ? (size_t)(separator_position - data) : length;
        const uint8_t *token = data + start;
        uint32_t token_length = (uint32_t)(end - start);

        if (token_length > 0 && token[token_length - 1] == (uint8_t)'\r') {
            --token_length;
        }

        if (token_length == 0 && !keep_empty) {
            if (separator_position == NULL) {
                break;
            }
            start = end + 1u;
            continue;
        }

        int rc = sink_reserve(sink, sink->count + 1u, allow_growth);
        if (rc != STDICT_OK) {
            return rc;
        }

        uint32_t identifier = STDICT_ID_NONE;
        rc = resolve_stream_token(dict, token, token_length, create, &identifier);
        if (rc != STDICT_OK) {
            return rc;
        }

        sink->ids[sink->count++] = identifier;
        if (out_checksum != NULL) {
            checksum ^= identifier;
            checksum *= UINT64_C(0x100000001b3);
        }

        if (separator_position == NULL) {
            break;
        }
        start = end + 1u;
    }

    if (out_checksum != NULL) {
        *out_checksum = checksum;
    }
    return STDICT_OK;
}

int stdict_encode_stream_into(StdDict *dict, const uint8_t *data, size_t length,
                             uint8_t separator, int create, int keep_empty,
                             uint32_t *output, size_t output_capacity,
                             size_t *out_count, uint64_t *out_checksum) {
    if (dict == NULL || data == NULL || output == NULL) {
        return STDICT_ERR_INVALID;
    }

    StdIDList sink = {output, 0, output_capacity, 0};
    int rc = scan_stream(dict, data, length, separator, create, keep_empty,
                         &sink, out_checksum, 0);
    if (out_count != NULL) {
        *out_count = sink.count;
    }
    return rc;
}

StdIDList *stdict_encode_stream_alloc(StdDict *dict, const uint8_t *data, size_t length,
                                      uint8_t separator, int create, int keep_empty) {
    StdIDList *list = calloc(1, sizeof(*list));
    if (list == NULL) {
        last_error = STDICT_ERR_INTERNAL;
        return NULL;
    }

    int rc = scan_stream(dict, data, length, separator, create, keep_empty,
                         list, NULL, 1);
    if (rc != STDICT_OK) {
        last_error = rc;
        free(list->ids);
        free(list);
        return NULL;
    }
    return list;
}

void stdict_id_list_free(StdIDList *list) {
    if (list == NULL) {
        return;
    }
    free(list->ids);
    free(list);
}

const uint32_t *stdict_id_list_data(const StdIDList *list) {
    return list == NULL ? NULL : list->ids;
}

size_t stdict_id_list_count(const StdIDList *list) {
    return list == NULL ? 0 : list->count;
}

int stdict_count_tokens(const uint8_t *data, size_t length, uint8_t separator,
                       int keep_empty, size_t *out_count) {
    if (data == NULL || out_count == NULL) {
        return STDICT_ERR_INVALID;
    }

    size_t count = 0;
    size_t start = 0;
    while (start <= length) {
        const uint8_t *position = memchr(data + start, separator, length - start);
        size_t end = position != NULL ? (size_t)(position - data) : length;
        uint32_t token_length = (uint32_t)(end - start);
        if (token_length > 0 && data[end - 1] == (uint8_t)'\r') {
            --token_length;
        }
        if (token_length > 0 || keep_empty) {
            ++count;
        }
        if (position == NULL) {
            break;
        }
        start = end + 1u;
    }

    *out_count = count;
    return STDICT_OK;
}

static int write_u32(FILE *file, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)(value & 0xffu),
        (uint8_t)((value >> 8) & 0xffu),
        (uint8_t)((value >> 16) & 0xffu),
        (uint8_t)((value >> 24) & 0xffu),
    };
    return fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes) ? STDICT_OK : STDICT_ERR_INTERNAL;
}

static int read_u32(FILE *file, uint32_t *value) {
    uint8_t bytes[4];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) {
        return STDICT_ERR_INTERNAL;
    }
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return STDICT_OK;
}

int stdict_save(const StdDict *dict, const char *path) {
    if (dict == NULL || path == NULL) {
        return STDICT_ERR_INVALID;
    }

    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return STDICT_ERR_INVALID;
    }

    int rc = STDICT_OK;
    if (fwrite(STDICT_MAGIC, 1, STDICT_MAGIC_LEN, file) != STDICT_MAGIC_LEN) {
        rc = STDICT_ERR_INTERNAL;
    }
    if (rc == STDICT_OK && write_u32(file, STDICT_FORMAT_VERSION) != STDICT_OK) rc = STDICT_ERR_INTERNAL;
    if (rc == STDICT_OK && write_u32(file, dict->record_count) != STDICT_OK) rc = STDICT_ERR_INTERNAL;
    if (rc == STDICT_OK && write_u32(file, dict->pool_used) != STDICT_OK) rc = STDICT_ERR_INTERNAL;
    if (rc == STDICT_OK && write_u32(file, 0) != STDICT_OK) rc = STDICT_ERR_INTERNAL;

    for (uint32_t index = 0; rc == STDICT_OK && index < dict->record_count; ++index) {
        const StdRecord *record = &dict->records[index];
        if (write_u32(file, record->hash) != STDICT_OK ||
            write_u32(file, record->offset) != STDICT_OK ||
            write_u32(file, record->length) != STDICT_OK ||
            write_u32(file, record->lifecycle) != STDICT_OK) {
            rc = STDICT_ERR_INTERNAL;
        }
    }

    if (rc == STDICT_OK && dict->pool_used > 0 &&
        fwrite(dict->pool, 1, dict->pool_used, file) != dict->pool_used) {
        rc = STDICT_ERR_INTERNAL;
    }
    if (rc == STDICT_OK && fflush(file) != 0) {
        rc = STDICT_ERR_INTERNAL;
    }
    if (rc == STDICT_OK && fsync(fileno(file)) != 0) {
        rc = STDICT_ERR_INTERNAL;
    }
    if (fclose(file) != 0 && rc == STDICT_OK) {
        rc = STDICT_ERR_INTERNAL;
    }
    return rc;
}

StdDict *stdict_load(const char *path) {
    if (path == NULL) {
        return NULL;
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }

    char magic[STDICT_MAGIC_LEN];
    uint32_t version = 0;
    uint32_t record_count = 0;
    uint32_t pool_used = 0;
    uint32_t reserved = 0;
    int failed = fread(magic, 1, STDICT_MAGIC_LEN, file) != STDICT_MAGIC_LEN ||
                 memcmp(magic, STDICT_MAGIC, STDICT_MAGIC_LEN) != 0 ||
                 read_u32(file, &version) != STDICT_OK ||
                 read_u32(file, &record_count) != STDICT_OK ||
                 read_u32(file, &pool_used) != STDICT_OK ||
                 read_u32(file, &reserved) != STDICT_OK ||
                 version != STDICT_FORMAT_VERSION || reserved != 0;

    StdDict *dict = NULL;
    if (!failed) {
        dict = stdict_new(record_count);
        if (dict == NULL) {
            failed = 1;
        } else {
            dict->record_count = record_count;
            dict->pool_used = pool_used;
        }
    }

    for (uint32_t index = 0; !failed && index < record_count; ++index) {
        StdRecord record;
        if (read_u32(file, &record.hash) != STDICT_OK ||
            read_u32(file, &record.offset) != STDICT_OK ||
            read_u32(file, &record.length) != STDICT_OK ||
            read_u32(file, &record.lifecycle) != STDICT_OK) {
            failed = 1;
            break;
        }

        uint32_t version_number = record.lifecycle & STDICT_VERSION_MASK;
        uint32_t known_flags = record.lifecycle & ~(STDICT_FLAG_ACTIVE | STDICT_VERSION_MASK);
        if (version_number == 0 || known_flags != 0 ||
            (uint64_t)record.offset + record.length > (uint64_t)pool_used) {
            failed = 1;
            break;
        }

        if (ensure_record_capacity(dict) != STDICT_OK) {
            failed = 1;
            break;
        }
        dict->records[index] = record;
    }

    if (!failed && ensure_pool_capacity(dict, pool_used) != STDICT_OK) {
        failed = 1;
    }
    if (!failed && pool_used > 0 && fread(dict->pool, 1, pool_used, file) != pool_used) {
        failed = 1;
    }
    if (!failed && fgetc(file) != EOF) {
        failed = 1;
    }
    if (fclose(file) != 0) {
        failed = 1;
    }

    if (failed) {
        stdict_free(dict);
        return NULL;
    }

    for (uint32_t index = 0; index < record_count; ++index) {
        uint32_t position = dict->records[index].hash & dict->table_mask;
        while (dict->table[position] != STDICT_TABLE_EMPTY) {
            position = (position + 1u) & dict->table_mask;
        }
        dict->table[position] = index;
    }
    return dict;
}

int stdict_stats(const StdDict *dict, StdStats *stats) {
    if (dict == NULL || stats == NULL) {
        return STDICT_ERR_INVALID;
    }

    memset(stats, 0, sizeof(*stats));
    stats->struct_bytes = sizeof(*dict);
    stats->table_bytes = (uint64_t)dict->table_capacity * sizeof(uint32_t);
    stats->record_bytes = (uint64_t)dict->record_capacity * sizeof(StdRecord);
    stats->pool_capacity_bytes = dict->pool_capacity;
    stats->allocated_bytes = stats->struct_bytes + stats->table_bytes +
                             stats->record_bytes + stats->pool_capacity_bytes;
    stats->pool_used = dict->pool_used;
    stats->table_capacity = dict->table_capacity;
    stats->record_count = dict->record_count;
    stats->record_capacity = dict->record_capacity;
    stats->pool_capacity = dict->pool_capacity;
    stats->format_version = STDICT_FORMAT_VERSION;
    return STDICT_OK;
}
