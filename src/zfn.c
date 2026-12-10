#include "zfn/zfn.h"
#include "zfn_xxh64.h"

#include <stdlib.h>
#include <string.h>

#define ZFN_DUP_RING_CAP 128u
#define ZFN_HEADER_CAP 16u

typedef enum zfn_phase {
    ZFN_PHASE_MAGIC = 0,
    ZFN_PHASE_FRAME_DESCRIPTOR,
    ZFN_PHASE_FRAME_BODY,
    ZFN_PHASE_SKIPPABLE_SIZE,
    ZFN_PHASE_BLOCK_HEADER,
    ZFN_PHASE_BLOCK_PAYLOAD,
    ZFN_PHASE_CHECKSUM,
    ZFN_PHASE_SKIPPABLE_DATA,
    ZFN_PHASE_RECOVER
} zfn_phase;

typedef struct zfn_fingerprint {
    uint64_t length;
    uint64_t digest;
    uint64_t index;
} zfn_fingerprint;

struct zfn_navigator {
    zfn_options options;
    zfn_event_callback on_event;
    void *user_data;

    uint64_t total_bytes;
    uint64_t cursor;
    uint64_t event_sequence;
    uint64_t frame_count;
    uint64_t zstd_frame_count;
    uint64_t skippable_frame_count;
    uint64_t bad_packet_count;
    uint64_t recovered_bad_packet_count;
    uint64_t empty_frame_count;
    uint64_t duplicate_frame_count;
    uint64_t total_block_count;

    int finished;
    zfn_status finish_status;

    zfn_phase phase;
    uint8_t header[ZFN_HEADER_CAP];
    size_t header_length;
    size_t header_needed;
    uint64_t header_start;

    uint8_t block_header[ZFN_BLOCK_HEADER_SIZE];
    size_t block_header_length;

    uint8_t checksum_bytes[4];
    size_t checksum_length;

    uint64_t skip_remaining;
    uint8_t last_block;
    uint8_t last_block_type;
    uint32_t last_block_size;

    uint8_t recovery_history[3];
    uint8_t recovery_history_length;
    uint8_t recent_tail[3];
    uint8_t recent_tail_length;

    int bad_active;
    zfn_frame_info frame;
    zfn_bad_packet_info bad_packet;

    zfn_xxh64 frame_hash;
    zfn_fingerprint duplicate_ring[ZFN_DUP_RING_CAP];
    uint8_t duplicate_ring_count;
    uint8_t duplicate_ring_head;
};

void zfn_options_default(zfn_options *options) {
    if (options == NULL) {
        return;
    }
    memset(options, 0, sizeof(*options));
    options->detect_duplicates = 1;
    options->validate_reserved_header_bits = 1;
}

zfn_navigator *zfn_create(const zfn_options *options) {
    zfn_navigator *navigator = (zfn_navigator *)calloc(1, sizeof(*navigator));
    if (navigator == NULL) {
        return NULL;
    }
    if (options != NULL) {
        navigator->options = *options;
    } else {
        zfn_options_default(&navigator->options);
    }
    navigator->on_event = navigator->options.on_event;
    navigator->user_data = navigator->options.user_data;
    zfn_reset(navigator);
    return navigator;
}

void zfn_destroy(zfn_navigator *navigator) {
    free(navigator);
}

void zfn_reset(zfn_navigator *navigator) {
    zfn_options options;
    if (navigator == NULL) {
        return;
    }
    options = navigator->options;
    memset(navigator, 0, sizeof(*navigator));
    navigator->options = options;
    navigator->on_event = options.on_event;
    navigator->user_data = options.user_data;
    navigator->phase = ZFN_PHASE_MAGIC;
    zfn_xxh64_init(&navigator->frame_hash, 0);
}

const char *zfn_status_name(zfn_status status) {
    switch (status) {
        case ZFN_OK: return "ok";
        case ZFN_ERR_ARGUMENT: return "invalid_argument";
        case ZFN_ERR_STATE: return "navigator_finished";
        case ZFN_ERR_NOMEM: return "out_of_memory";
        case ZFN_ERR_TRUNCATED: return "truncated_stream";
        case ZFN_ERR_BAD_STREAM: return "bad_stream";
        default: return "unknown_status";
    }
}

const char *zfn_error_name(zfn_error_code code) {
    switch (code) {
        case ZFN_ERROR_NONE: return "none";
        case ZFN_ERROR_INVALID_MAGIC: return "invalid_magic";
        case ZFN_ERROR_TRUNCATED_MAGIC: return "truncated_magic";
        case ZFN_ERROR_RESERVED_HEADER_BIT: return "reserved_header_bit_set";
        case ZFN_ERROR_TRUNCATED_FRAME_HEADER: return "truncated_frame_header";
        case ZFN_ERROR_TRUNCATED_BLOCK_HEADER: return "truncated_block_header";
        case ZFN_ERROR_RESERVED_BLOCK_TYPE: return "reserved_block_type";
        case ZFN_ERROR_TRUNCATED_BLOCK_PAYLOAD: return "truncated_block_payload";
        case ZFN_ERROR_TRUNCATED_CHECKSUM: return "truncated_content_checksum";
        case ZFN_ERROR_TRUNCATED_SKIPPABLE_HEADER: return "truncated_skippable_header";
        case ZFN_ERROR_TRUNCATED_SKIPPABLE_DATA: return "truncated_skippable_data";
        default: return "unknown_error";
    }
}

size_t zfn_navigator_size(void) {
    return sizeof(zfn_navigator);
}

void zfn_stats_get(const zfn_navigator *navigator, zfn_stats *stats) {
    if (navigator == NULL || stats == NULL) {
        return;
    }
    memset(stats, 0, sizeof(*stats));
    stats->bytes_fed = navigator->total_bytes;
    stats->event_count = navigator->event_sequence;
    stats->frame_count = navigator->frame_count;
    stats->zstd_frame_count = navigator->zstd_frame_count;
    stats->skippable_frame_count = navigator->skippable_frame_count;
    stats->bad_packet_count = navigator->bad_packet_count;
    stats->recovered_bad_packet_count = navigator->recovered_bad_packet_count;
    stats->empty_frame_count = navigator->empty_frame_count;
    stats->duplicate_frame_count = navigator->duplicate_frame_count;
    stats->block_count = navigator->total_block_count;
}

uint64_t zfn_bytes_fed(const zfn_navigator *navigator) {
    return navigator == NULL ? 0 : navigator->total_bytes;
}

int zfn_has_bad_packet(const zfn_navigator *navigator) {
    return navigator != NULL && navigator->bad_packet_count != 0;
}

static uint32_t load_le24(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

static uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t load_le64_bytes(const uint8_t *p, size_t length) {
    uint64_t value = 0;
    for (size_t i = 0; i < length; ++i) {
        value |= (uint64_t)p[i] << (8u * i);
    }
    return value;
}

static void remember_recent_tail(zfn_navigator *navigator,
                                 const uint8_t *data, size_t length) {
    if (length == 0) {
        return;
    }
    if (length >= sizeof(navigator->recent_tail)) {
        memcpy(navigator->recent_tail,
               data + length - sizeof(navigator->recent_tail),
               sizeof(navigator->recent_tail));
        navigator->recent_tail_length = (uint8_t)sizeof(navigator->recent_tail);
        return;
    }

    uint8_t combined[sizeof(navigator->recent_tail) * 2];
    size_t keep = navigator->recent_tail_length;
    size_t capacity = sizeof(navigator->recent_tail);
    if (keep > capacity - length) {
        keep = capacity - length;
    }
    memcpy(combined,
           navigator->recent_tail + navigator->recent_tail_length - keep,
           keep);
    memcpy(combined + keep, data, length);
    size_t total = keep + length;
    memcpy(navigator->recent_tail, combined, total);
    navigator->recent_tail_length = (uint8_t)total;
}

static void emit_event(zfn_navigator *navigator, zfn_record_kind kind, const void *record) {
    zfn_event event;
    if (navigator->on_event == NULL) {
        return;
    }
    memset(&event, 0, sizeof(event));
    event.sequence = ++navigator->event_sequence;
    event.kind = kind;
    if (kind == ZFN_RECORD_FRAME) {
        event.record.frame = *(const zfn_frame_info *)record;
    } else {
        event.record.bad_packet = *(const zfn_bad_packet_info *)record;
    }
    navigator->on_event(navigator->user_data, &event);
}

static void begin_frame(zfn_navigator *navigator, zfn_frame_kind kind,
                        uint64_t start_offset) {
    memset(&navigator->frame, 0, sizeof(navigator->frame));
    navigator->frame.kind = kind;
    navigator->frame.start_offset = start_offset;
    navigator->header_length = 0;
    navigator->header_needed = 0;
    navigator->block_header_length = 0;
    navigator->checksum_length = 0;
    navigator->skip_remaining = 0;
    navigator->last_block = 0;
    navigator->last_block_type = 0;
    navigator->last_block_size = 0;
}

static void begin_bad_packet(zfn_navigator *navigator, uint64_t start_offset,
                            zfn_error_code code, uint64_t error_offset) {
    memset(&navigator->bad_packet, 0, sizeof(navigator->bad_packet));
    navigator->bad_active = 1;
    navigator->bad_packet.index = ++navigator->bad_packet_count;
    navigator->bad_packet.start_offset = start_offset;
    navigator->bad_packet.error_offset = error_offset;
    navigator->bad_packet.code = code;
    navigator->bad_packet.reason = zfn_error_name(code);
}

static void fail_current_frame(zfn_navigator *navigator, zfn_error_code code,
                               uint64_t error_offset) {
    if (!navigator->bad_active) {
        begin_bad_packet(navigator, navigator->frame.start_offset, code, error_offset);
    } else {
        ++navigator->bad_packet.rejected_candidates;
    }
    memcpy(navigator->recovery_history, navigator->recent_tail,
           navigator->recent_tail_length);
    navigator->recovery_history_length = navigator->recent_tail_length;
    navigator->phase = ZFN_PHASE_RECOVER;
}

static void duplicate_ring_insert(zfn_navigator *navigator, uint64_t length,
                                   uint64_t digest, uint64_t index) {
    uint8_t slot;
    if (navigator->duplicate_ring_count < ZFN_DUP_RING_CAP) {
        slot = navigator->duplicate_ring_count++;
    } else {
        slot = navigator->duplicate_ring_head;
        navigator->duplicate_ring_head =
            (uint8_t)((navigator->duplicate_ring_head + 1u) % ZFN_DUP_RING_CAP);
    }
    navigator->duplicate_ring[slot].length = length;
    navigator->duplicate_ring[slot].digest = digest;
    navigator->duplicate_ring[slot].index = index;
}

static void complete_frame(zfn_navigator *navigator) {
    zfn_frame_info *frame = &navigator->frame;
    uint64_t digest;

    frame->end_offset = navigator->cursor;
    frame->length = frame->end_offset - frame->start_offset;
    frame->index = ++navigator->frame_count;
    if (navigator->bad_active) {
        frame->flags |= ZFN_FRAME_FLAG_RECOVERED;
    }

    if ((frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_SIZE) && frame->content_size == 0) {
        frame->flags |= ZFN_FRAME_FLAG_EMPTY;
    } else if (frame->kind == ZFN_KIND_ZSTD && frame->block_count == 1 &&
               ((navigator->last_block_type == 0 && navigator->last_block_size == 0) ||
                (navigator->last_block_type == 1 && navigator->last_block_size == 0))) {
        frame->flags |= ZFN_FRAME_FLAG_EMPTY;
    }

    digest = zfn_xxh64_digest(&navigator->frame_hash);
    frame->fingerprint = digest;
    frame->duplicate_of_index = 0;
    if (navigator->options.detect_duplicates) {
        for (uint8_t i = 0; i < navigator->duplicate_ring_count; ++i) {
            const zfn_fingerprint *old = &navigator->duplicate_ring[i];
            if (old->length == frame->length && old->digest == digest) {
                frame->flags |= ZFN_FRAME_FLAG_DUPLICATE;
                frame->duplicate_of_index = old->index;
                ++navigator->duplicate_frame_count;
                break;
            }
        }
        duplicate_ring_insert(navigator, frame->length, digest, frame->index);
    }

    if (frame->kind == ZFN_KIND_ZSTD) {
        ++navigator->zstd_frame_count;
    } else {
        ++navigator->skippable_frame_count;
    }
    if (frame->flags & ZFN_FRAME_FLAG_EMPTY) {
        ++navigator->empty_frame_count;
    }

    if (navigator->bad_active) {
        navigator->bad_packet.end_offset = frame->start_offset;
        navigator->bad_packet.next_frame_index = frame->index;
        emit_event(navigator, ZFN_RECORD_BAD_PACKET, &navigator->bad_packet);
        navigator->bad_active = 0;
        ++navigator->recovered_bad_packet_count;
    }

    emit_event(navigator, ZFN_RECORD_FRAME, frame);

    navigator->phase = ZFN_PHASE_MAGIC;
    navigator->header_length = 0;
    navigator->header_needed = 0;
    navigator->block_header_length = 0;
    navigator->checksum_length = 0;
    navigator->skip_remaining = 0;
    memset(&navigator->frame, 0, sizeof(navigator->frame));
}

static void scan_recovery(zfn_navigator *navigator, const uint8_t **pointer,
                          size_t *remaining) {
    const uint8_t *p = *pointer;
    size_t left = *remaining;

    while (left != 0) {
        uint8_t byte = *p++;
        --left;
        ++navigator->cursor;
        remember_recent_tail(navigator, &byte, 1);

        if (navigator->recovery_history_length == 3) {
            uint8_t candidate[4];
            zfn_frame_kind kind;
            uint32_t magic;
            memcpy(candidate, navigator->recovery_history, 3);
            candidate[3] = byte;
            magic = load_le32(candidate);

            if (magic == ZFN_MAGIC_ZSTD) {
                kind = ZFN_KIND_ZSTD;
            } else if ((magic & ZFN_MAGIC_SKIPPABLE_MASK) == ZFN_MAGIC_SKIPPABLE_BASE) {
                kind = ZFN_KIND_SKIPPABLE;
            } else {
                kind = 0;
            }

            if (kind != 0) {
                uint64_t start = navigator->cursor - 4;
                zfn_xxh64_init(&navigator->frame_hash, 0);
                zfn_xxh64_update(&navigator->frame_hash, candidate, sizeof(candidate));
                begin_frame(navigator, kind, start);
                navigator->phase = (kind == ZFN_KIND_ZSTD)
                    ? ZFN_PHASE_FRAME_DESCRIPTOR
                    : ZFN_PHASE_SKIPPABLE_SIZE;
                *pointer = p;
                *remaining = left;
                return;
            }

            memmove(navigator->recovery_history, navigator->recovery_history + 1, 2);
            navigator->recovery_history[2] = byte;
        } else {
            navigator->recovery_history[navigator->recovery_history_length++] = byte;
        }
    }

    *pointer = p;
    *remaining = left;
}

static void after_block_payload(zfn_navigator *navigator) {
    if (navigator->last_block) {
        if ((navigator->frame.flags & ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM) != 0) {
            navigator->checksum_length = 0;
            navigator->phase = ZFN_PHASE_CHECKSUM;
        } else {
            complete_frame(navigator);
        }
    } else {
        navigator->block_header_length = 0;
        navigator->phase = ZFN_PHASE_BLOCK_HEADER;
    }
}

static zfn_status process_chunk(zfn_navigator *navigator, const uint8_t *data,
                                size_t length) {
    const uint8_t *p = data;
    size_t left = length;

    while (left != 0) {
        switch (navigator->phase) {
            case ZFN_PHASE_MAGIC: {
                size_t take;
                uint32_t magic;

                if (navigator->header_length == 0) {
                    navigator->header_start = navigator->cursor;
                    zfn_xxh64_init(&navigator->frame_hash, 0);
                }
                take = left < (4u - navigator->header_length)
                    ? left : (4u - navigator->header_length);
                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->header + navigator->header_length, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->header_length += take;
                if (navigator->header_length < 4) {
                    return ZFN_OK;
                }

                magic = load_le32(navigator->header);
                navigator->header_length = 0;
                if (magic == ZFN_MAGIC_ZSTD) {
                    begin_frame(navigator, ZFN_KIND_ZSTD, navigator->header_start);
                    navigator->phase = ZFN_PHASE_FRAME_DESCRIPTOR;
                } else if ((magic & ZFN_MAGIC_SKIPPABLE_MASK) ==
                           ZFN_MAGIC_SKIPPABLE_BASE) {
                    begin_frame(navigator, ZFN_KIND_SKIPPABLE, navigator->header_start);
                    navigator->phase = ZFN_PHASE_SKIPPABLE_SIZE;
                } else {
                    begin_bad_packet(navigator, navigator->header_start,
                                    ZFN_ERROR_INVALID_MAGIC, navigator->header_start);
                    memcpy(navigator->recovery_history, navigator->header + 1, 3);
                    navigator->recovery_history_length = 3;
                    navigator->phase = ZFN_PHASE_RECOVER;
                }
                break;
            }

            case ZFN_PHASE_FRAME_DESCRIPTOR: {
                uint8_t descriptor;
                static const uint8_t dictionary_size[4] = {0, 1, 2, 4};
                static const uint8_t content_size_single[4] = {1, 2, 4, 8};
                static const uint8_t content_size_multi[4] = {0, 2, 4, 8};
                uint8_t dictionary_bytes;
                uint8_t content_bytes;
                size_t take;

                take = left < 1u ? left : 1u;
                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->header, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->header_length = 1;
                if (take == 0) {
                    return ZFN_OK;
                }

                descriptor = navigator->header[0];
                if (navigator->options.validate_reserved_header_bits &&
                    (descriptor & 0x08u) != 0) {
                    fail_current_frame(navigator, ZFN_ERROR_RESERVED_HEADER_BIT,
                                       navigator->cursor - 1);
                    break;
                }

                navigator->frame.frame_header_descriptor = descriptor;
                navigator->frame.dictionary_id_flag = (uint8_t)(descriptor & 0x03u);
                navigator->frame.content_size_flag = (uint8_t)(descriptor >> 6);
                navigator->frame.content_checksum_flag =
                    (uint8_t)((descriptor >> 2) & 0x01u);
                navigator->frame.single_segment_flag =
                    (uint8_t)((descriptor >> 5) & 0x01u);
                navigator->frame.flags = 0;
                if ((descriptor & 0x04u) != 0) {
                    navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM;
                }
                if ((descriptor & 0x20u) != 0) {
                    navigator->frame.flags |= ZFN_FRAME_FLAG_SINGLE_SEGMENT;
                }

                dictionary_bytes = dictionary_size[descriptor & 0x03u];
                content_bytes = (descriptor & 0x20u)
                    ? content_size_single[descriptor >> 6]
                    : content_size_multi[descriptor >> 6];
                navigator->header_needed = 1u +
                    ((descriptor & 0x20u) == 0 ? 1u : 0u) +
                    dictionary_bytes + content_bytes;
                navigator->phase = ZFN_PHASE_FRAME_BODY;
                break;
            }

            case ZFN_PHASE_FRAME_BODY: {
                uint8_t descriptor = navigator->header[0];
                size_t offset = 1;
                size_t need = navigator->header_needed - navigator->header_length;
                size_t take = left < need ? left : need;
                uint64_t window_size = 0;

                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->header + navigator->header_length, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->header_length += take;
                if (navigator->header_length < navigator->header_needed) {
                    return ZFN_OK;
                }

                if ((descriptor & 0x20u) == 0) {
                    uint8_t window_descriptor = navigator->header[offset++];
                    unsigned exponent = 10u + (window_descriptor >> 3);
                    uint64_t window_base = UINT64_C(1) << exponent;
                    unsigned mantissa = window_descriptor & 0x07u;
                    window_size = window_base + (window_base / 8u) * mantissa;
                    navigator->frame.window_log = (uint8_t)exponent;
                    navigator->frame.window_size = window_size;
                }

                switch (descriptor & 0x03u) {
                    case 1:
                        navigator->frame.dictionary_id = navigator->header[offset];
                        offset += 1;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_DICTIONARY_ID;
                        break;
                    case 2:
                        navigator->frame.dictionary_id = load_le32(
                            navigator->header + offset) & 0xFFFFu;
                        offset += 2;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_DICTIONARY_ID;
                        break;
                    case 3:
                        navigator->frame.dictionary_id = load_le32(
                            navigator->header + offset);
                        offset += 4;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_DICTIONARY_ID;
                        break;
                    default:
                        break;
                }

                switch (descriptor >> 6) {
                    case 0:
                        if ((descriptor & 0x20u) != 0) {
                            navigator->frame.content_size =
                                navigator->header[offset];
                            offset += 1;
                            navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_CONTENT_SIZE;
                            navigator->frame.window_size = navigator->frame.content_size;
                        }
                        break;
                    case 1: {
                        uint64_t size = load_le64_bytes(navigator->header + offset, 2) + 256u;
                        navigator->frame.content_size = size;
                        offset += 2;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_CONTENT_SIZE;
                        if ((descriptor & 0x20u) != 0) {
                            navigator->frame.window_size = size;
                        }
                        break;
                    }
                    case 2:
                        navigator->frame.content_size = load_le32(
                            navigator->header + offset);
                        offset += 4;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_CONTENT_SIZE;
                        if ((descriptor & 0x20u) != 0) {
                            navigator->frame.window_size = navigator->frame.content_size;
                        }
                        break;
                    case 3:
                        navigator->frame.content_size = load_le64_bytes(
                            navigator->header + offset, 8);
                        offset += 8;
                        navigator->frame.flags |= ZFN_FRAME_FLAG_HAS_CONTENT_SIZE;
                        if ((descriptor & 0x20u) != 0) {
                            navigator->frame.window_size = navigator->frame.content_size;
                        }
                        break;
                    default:
                        break;
                }

                navigator->block_header_length = 0;
                navigator->phase = ZFN_PHASE_BLOCK_HEADER;
                break;
            }

            case ZFN_PHASE_SKIPPABLE_SIZE: {
                size_t need = 4u - navigator->header_length;
                size_t take = left < need ? left : need;
                uint32_t frame_size;

                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->header + navigator->header_length, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->header_length += take;
                if (navigator->header_length < 4) {
                    return ZFN_OK;
                }
                frame_size = load_le32(navigator->header);
                navigator->frame.skippable_payload_size = frame_size;
                navigator->skip_remaining = frame_size;
                navigator->header_length = 0;
                if (frame_size == 0) {
                    complete_frame(navigator);
                } else {
                    navigator->phase = ZFN_PHASE_SKIPPABLE_DATA;
                }
                break;
            }

            case ZFN_PHASE_BLOCK_HEADER: {
                size_t need = ZFN_BLOCK_HEADER_SIZE - navigator->block_header_length;
                size_t take = left < need ? left : need;
                uint32_t header_word;
                uint8_t block_type;
                uint32_t block_size;

                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->block_header + navigator->block_header_length, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->block_header_length += take;
                if (navigator->block_header_length < ZFN_BLOCK_HEADER_SIZE) {
                    return ZFN_OK;
                }

                header_word = load_le24(navigator->block_header);
                navigator->last_block = (uint8_t)(header_word & 0x01u);
                block_type = (uint8_t)((header_word >> 1) & 0x03u);
                block_size = header_word >> 3;
                navigator->last_block_type = block_type;
                navigator->last_block_size = block_size;

                navigator->frame.block_count++;
                navigator->total_block_count++;
                if (block_type == 0) {
                    navigator->frame.raw_block_count++;
                } else if (block_type == 1) {
                    navigator->frame.rle_block_count++;
                } else if (block_type == 2) {
                    navigator->frame.compressed_block_count++;
                }

                navigator->block_header_length = 0;
                if (block_type == 3) {
                    fail_current_frame(navigator, ZFN_ERROR_RESERVED_BLOCK_TYPE,
                                       navigator->cursor - ZFN_BLOCK_HEADER_SIZE);
                    break;
                }

                navigator->skip_remaining = (block_type == 1) ? 1u : (uint64_t)block_size;
                if (navigator->skip_remaining == 0) {
                    after_block_payload(navigator);
                } else {
                    navigator->phase = ZFN_PHASE_BLOCK_PAYLOAD;
                }
                break;
            }

            case ZFN_PHASE_BLOCK_PAYLOAD:
            case ZFN_PHASE_SKIPPABLE_DATA: {
                size_t take;

                if (navigator->skip_remaining < left) {
                    take = (size_t)navigator->skip_remaining;
                } else {
                    take = left;
                }

                if (take != 0) {
                    zfn_xxh64_update(&navigator->frame_hash, p, take);
                    p += take;
                    left -= take;
                    navigator->cursor += take;
                    remember_recent_tail(navigator, p - take, take);
                    navigator->skip_remaining -= take;
                    if (navigator->phase == ZFN_PHASE_BLOCK_PAYLOAD) {
                        navigator->frame.encoded_block_payload_bytes += take;
                    }
                }

                if (navigator->skip_remaining != 0) {
                    return ZFN_OK;
                }

                if (navigator->phase == ZFN_PHASE_SKIPPABLE_DATA) {
                    complete_frame(navigator);
                    break;
                }
                after_block_payload(navigator);
                break;
            }

            case ZFN_PHASE_CHECKSUM: {
                size_t need = sizeof(navigator->checksum_bytes) -
                              navigator->checksum_length;
                size_t take = left < need ? left : need;

                zfn_xxh64_update(&navigator->frame_hash, p, take);
                memcpy(navigator->checksum_bytes + navigator->checksum_length, p, take);
                p += take;
                left -= take;
                navigator->cursor += take;
                remember_recent_tail(navigator, p - take, take);
                navigator->checksum_length += take;
                if (navigator->checksum_length < sizeof(navigator->checksum_bytes)) {
                    return ZFN_OK;
                }

                navigator->frame.content_checksum = load_le32(navigator->checksum_bytes);
                navigator->checksum_length = 0;
                complete_frame(navigator);
                break;
            }

            case ZFN_PHASE_RECOVER:
                scan_recovery(navigator, &p, &left);
                break;

            default:
                return ZFN_ERR_STATE;
        }
    }

    return ZFN_OK;
}

zfn_status zfn_feed(zfn_navigator *navigator, const void *data, size_t length) {
    if (navigator == NULL) {
        return ZFN_ERR_ARGUMENT;
    }
    if (data == NULL && length != 0) {
        return ZFN_ERR_ARGUMENT;
    }
    if (navigator->finished) {
        return ZFN_ERR_STATE;
    }
    navigator->total_bytes += length;
    return process_chunk(navigator, (const uint8_t *)data, length);
}

zfn_status zfn_finish(zfn_navigator *navigator) {
    zfn_error_code code = ZFN_ERROR_NONE;

    if (navigator == NULL) {
        return ZFN_ERR_ARGUMENT;
    }
    if (navigator->finished) {
        return navigator->finish_status;
    }

    navigator->finished = 1;
    navigator->finish_status = ZFN_OK;

    switch (navigator->phase) {
        case ZFN_PHASE_MAGIC:
            if (navigator->header_length != 0) {
                if (!navigator->bad_active) {
                    begin_bad_packet(navigator, navigator->header_start,
                                      ZFN_ERROR_TRUNCATED_MAGIC,
                                      navigator->header_start);
                }
                navigator->bad_packet.end_offset = navigator->total_bytes;
                emit_event(navigator, ZFN_RECORD_BAD_PACKET, &navigator->bad_packet);
                navigator->bad_active = 0;
                navigator->finish_status = ZFN_ERR_TRUNCATED;
            }
            break;

        case ZFN_PHASE_RECOVER:
            if (navigator->bad_active) {
                navigator->bad_packet.end_offset = navigator->total_bytes;
                emit_event(navigator, ZFN_RECORD_BAD_PACKET, &navigator->bad_packet);
                navigator->bad_active = 0;
                navigator->finish_status = ZFN_ERR_BAD_STREAM;
            }
            break;

        case ZFN_PHASE_FRAME_DESCRIPTOR:
        case ZFN_PHASE_FRAME_BODY:
            code = ZFN_ERROR_TRUNCATED_FRAME_HEADER;
            break;
        case ZFN_PHASE_SKIPPABLE_SIZE:
            code = ZFN_ERROR_TRUNCATED_SKIPPABLE_HEADER;
            break;
        case ZFN_PHASE_BLOCK_HEADER:
            code = ZFN_ERROR_TRUNCATED_BLOCK_HEADER;
            break;
        case ZFN_PHASE_BLOCK_PAYLOAD:
            code = ZFN_ERROR_TRUNCATED_BLOCK_PAYLOAD;
            break;
        case ZFN_PHASE_CHECKSUM:
            code = ZFN_ERROR_TRUNCATED_CHECKSUM;
            break;
        case ZFN_PHASE_SKIPPABLE_DATA:
            code = ZFN_ERROR_TRUNCATED_SKIPPABLE_DATA;
            break;
        default:
            code = ZFN_ERROR_TRUNCATED_FRAME_HEADER;
            break;
    }

    if (code != ZFN_ERROR_NONE) {
        if (!navigator->bad_active) {
            begin_bad_packet(navigator, navigator->frame.start_offset, code,
                             navigator->cursor);
        }
        navigator->bad_packet.end_offset = navigator->total_bytes;
        emit_event(navigator, ZFN_RECORD_BAD_PACKET, &navigator->bad_packet);
        navigator->bad_active = 0;
        navigator->finish_status = ZFN_ERR_TRUNCATED;
    }

    return navigator->finish_status;
}

zfn_status zfn_scan_buffer(const void *data, size_t length, const zfn_options *options) {
    zfn_navigator *navigator = zfn_create(options);
    zfn_status status;
    if (navigator == NULL) {
        return ZFN_ERR_NOMEM;
    }
    status = zfn_feed(navigator, data, length);
    if (status == ZFN_OK) {
        status = zfn_finish(navigator);
    }
    zfn_destroy(navigator);
    return status;
}
