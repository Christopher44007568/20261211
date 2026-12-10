#include "zfn/zfn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct cli_context {
    int json;
    uint64_t frame_events;
    uint64_t bad_events;
} cli_context;

static const char *kind_name(zfn_frame_kind kind) {
    return kind == ZFN_KIND_SKIPPABLE ? "skippable" : "zstd";
}

static void print_json_frame(const zfn_frame_info *frame, uint64_t sequence) {
    printf("{\"type\":\"frame\",\"sequence\":%llu,\"index\":%llu,\"kind\":\"%s\","
           "\"start_offset\":%llu,\"end_offset\":%llu,\"length\":%llu,"
           "\"flags\":%u,\"empty\":%s,\"duplicate\":%s,\"recovered\":%s,"
           "\"descriptor\":%u,\"dictionary_id_flag\":%u,\"content_size_flag\":%u,"
           "\"content_checksum_flag\":%u,\"single_segment_flag\":%u,"
           "\"window_log\":%u,\"window_size\":%llu,\"content_size\":%llu,"
           "\"has_content_size\":%s,\"dictionary_id\":%u,"
           "\"has_dictionary_id\":%s,\"content_checksum\":%u,"
           "\"has_content_checksum\":%s,\"block_count\":%llu,"
           "\"raw_block_count\":%llu,\"rle_block_count\":%llu,"
           "\"compressed_block_count\":%llu,\"encoded_block_payload_bytes\":%llu,"
           "\"skippable_payload_size\":%llu,\"fingerprint\":\"%016llx\","
           "\"duplicate_of_index\":%llu}\n",
           (unsigned long long)sequence,
           (unsigned long long)frame->index,
           kind_name(frame->kind),
           (unsigned long long)frame->start_offset,
           (unsigned long long)frame->end_offset,
           (unsigned long long)frame->length,
           frame->flags,
           (frame->flags & ZFN_FRAME_FLAG_EMPTY) ? "true" : "false",
           (frame->flags & ZFN_FRAME_FLAG_DUPLICATE) ? "true" : "false",
           (frame->flags & ZFN_FRAME_FLAG_RECOVERED) ? "true" : "false",
           frame->frame_header_descriptor,
           frame->dictionary_id_flag,
           frame->content_size_flag,
           frame->content_checksum_flag,
           frame->single_segment_flag,
           frame->window_log,
           (unsigned long long)frame->window_size,
           (unsigned long long)frame->content_size,
           (frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_SIZE) ? "true" : "false",
           frame->dictionary_id,
           (frame->flags & ZFN_FRAME_FLAG_HAS_DICTIONARY_ID) ? "true" : "false",
           frame->content_checksum,
           (frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM) ? "true" : "false",
           (unsigned long long)frame->block_count,
           (unsigned long long)frame->raw_block_count,
           (unsigned long long)frame->rle_block_count,
           (unsigned long long)frame->compressed_block_count,
           (unsigned long long)frame->encoded_block_payload_bytes,
           (unsigned long long)frame->skippable_payload_size,
           (unsigned long long)frame->fingerprint,
           (unsigned long long)frame->duplicate_of_index);
}

static void print_json_bad_packet(const zfn_bad_packet_info *bad, uint64_t sequence) {
    printf("{\"type\":\"bad_packet\",\"sequence\":%llu,\"index\":%llu,"
           "\"start_offset\":%llu,\"end_offset\":%llu,\"error_offset\":%llu,"
           "\"rejected_candidates\":%llu,\"next_frame_index\":%llu,"
           "\"error_code\":%d,\"reason\":\"%s\"}\n",
           (unsigned long long)sequence,
           (unsigned long long)bad->index,
           (unsigned long long)bad->start_offset,
           (unsigned long long)bad->end_offset,
           (unsigned long long)bad->error_offset,
           (unsigned long long)bad->rejected_candidates,
           (unsigned long long)bad->next_frame_index,
           (int)bad->code, bad->reason);
}

static void print_text_frame(const zfn_frame_info *frame) {
    printf("frame %llu %s [%llu,%llu) len=%llu",
           (unsigned long long)frame->index, kind_name(frame->kind),
           (unsigned long long)frame->start_offset,
           (unsigned long long)frame->end_offset,
           (unsigned long long)frame->length);

    if (frame->kind == ZFN_KIND_ZSTD) {
        printf(" descriptor=0x%02x window=%llu",
               frame->frame_header_descriptor,
               (unsigned long long)frame->window_size);
        if ((frame->flags & ZFN_FRAME_FLAG_HAS_DICTIONARY_ID) != 0) {
            printf(" dictionary_id=%u", frame->dictionary_id);
        }
        if ((frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_SIZE) != 0) {
            printf(" content_size=%llu", (unsigned long long)frame->content_size);
        }
        printf(" blocks=%llu(raw=%llu,rle=%llu,compressed=%llu)",
               (unsigned long long)frame->block_count,
               (unsigned long long)frame->raw_block_count,
               (unsigned long long)frame->rle_block_count,
               (unsigned long long)frame->compressed_block_count);
        if ((frame->flags & ZFN_FRAME_FLAG_HAS_CONTENT_CHECKSUM) != 0) {
            printf(" checksum=0x%08x", frame->content_checksum);
        }
    } else {
        printf(" user_data=%llu", (unsigned long long)frame->skippable_payload_size);
    }

    if ((frame->flags & ZFN_FRAME_FLAG_EMPTY) != 0) printf(" empty");
    if ((frame->flags & ZFN_FRAME_FLAG_DUPLICATE) != 0) {
        printf(" duplicate_of=%llu",
               (unsigned long long)frame->duplicate_of_index);
    }
    if ((frame->flags & ZFN_FRAME_FLAG_RECOVERED) != 0) printf(" recovered");
    printf("\n");
}

static void print_text_bad_packet(const zfn_bad_packet_info *bad) {
    printf("bad_packet %llu [%llu,%llu) error=%s@%llu candidates=%llu next_frame=%llu\n",
           (unsigned long long)bad->index,
           (unsigned long long)bad->start_offset,
           (unsigned long long)bad->end_offset,
           bad->reason,
           (unsigned long long)bad->error_offset,
           (unsigned long long)bad->rejected_candidates,
           (unsigned long long)bad->next_frame_index);
}

static void on_event(void *user_data, const zfn_event *event) {
    cli_context *context = (cli_context *)user_data;
    if (event->kind == ZFN_RECORD_FRAME) {
        ++context->frame_events;
        if (context->json) {
            print_json_frame(&event->record.frame, event->sequence);
        } else {
            print_text_frame(&event->record.frame);
        }
    } else {
        ++context->bad_events;
        if (context->json) {
            print_json_bad_packet(&event->record.bad_packet, event->sequence);
        } else {
            print_text_bad_packet(&event->record.bad_packet);
        }
    }
}

static void print_usage(FILE *stream) {
    fputs("Usage: zfn scan [options] [file]\n"
          "  --json, --jsonl       Emit one JSON object per record plus summary\n"
          "  --text                 Emit human-readable records (default)\n"
          "  --chunk-size BYTES    Feed the reader in fixed chunks (default 65536)\n"
          "  --help                 Show this help\n"
          "Use '-' or omit file to read standard input.\n", stream);
}

int main(int argc, char **argv) {
    const char *path = NULL;
    size_t chunk_size = 65536;
    int json = 0;
    int i;
    int exit_code = 0;
    FILE *input = stdin;
    unsigned char *buffer;
    cli_context context = {0};
    zfn_options options;
    zfn_navigator *navigator;
    zfn_status feed_status;
    zfn_status finish_status;
    zfn_stats stats;
    int owns_file = 0;

    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "scan") == 0 || strcmp(arg, "info") == 0) {
            continue;
        }
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(stdout);
            return 0;
        }
        if (strcmp(arg, "--json") == 0 || strcmp(arg, "--jsonl") == 0) {
            json = 1;
            continue;
        }
        if (strcmp(arg, "--text") == 0) {
            json = 0;
            continue;
        }
        if (strcmp(arg, "--chunk-size") == 0) {
            char *end = NULL;
            unsigned long long value;
            if (i + 1 >= argc) {
                fprintf(stderr, "zfn: --chunk-size requires a value\n");
                return 2;
            }
            value = strtoull(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || value < 1u ||
                value > 64u * 1024u * 1024u) {
                fprintf(stderr, "zfn: invalid --chunk-size\n");
                return 2;
            }
            chunk_size = (size_t)value;
            continue;
        }
        if (strncmp(arg, "--chunk-size=", 13) == 0) {
            char *end = NULL;
            unsigned long long value = strtoull(arg + 13, &end, 10);
            if (*end != '\0' || value < 1u || value > 64u * 1024u * 1024u) {
                fprintf(stderr, "zfn: invalid --chunk-size\n");
                return 2;
            }
            chunk_size = (size_t)value;
            continue;
        }
        if (strcmp(arg, "-") == 0) {
            path = arg;
            continue;
        }
        if (arg[0] == '-') {
            fprintf(stderr, "zfn: unknown option: %s\n", arg);
            print_usage(stderr);
            return 2;
        }
        if (path != NULL) {
            fprintf(stderr, "zfn: multiple input files are not supported\n");
            return 2;
        }
        path = arg;
    }

    if (path != NULL && strcmp(path, "-") != 0) {
        input = fopen(path, "rb");
        if (input == NULL) {
            fprintf(stderr, "zfn: cannot open %s: ", path);
            perror("");
            return 4;
        }
        owns_file = 1;
    }

    context.json = json;

    buffer = (unsigned char *)malloc(chunk_size);
    if (buffer == NULL) {
        fprintf(stderr, "zfn: out of memory for read buffer\n");
        if (owns_file) fclose(input);
        return 2;
    }

    zfn_options_default(&options);
    options.on_event = on_event;
    options.user_data = &context;
    navigator = zfn_create(&options);
    if (navigator == NULL) {
        fprintf(stderr, "zfn: cannot create navigator\n");
        free(buffer);
        if (owns_file) fclose(input);
        return 2;
    }

    for (;;) {
        size_t read_count = fread(buffer, 1, chunk_size, input);
        if (read_count != 0) {
            feed_status = zfn_feed(navigator, buffer, read_count);
            if (feed_status != ZFN_OK) {
                fprintf(stderr, "zfn: feed failed: %s\n",
                        zfn_status_name(feed_status));
                exit_code = 2;
                break;
            }
        }
        if (read_count < chunk_size) {
            if (ferror(input)) {
                fprintf(stderr, "zfn: read failed: ");
                perror("");
                exit_code = 4;
            }
            break;
        }
    }

    finish_status = zfn_finish(navigator);
    zfn_stats_get(navigator, &stats);

    if (json) {
        printf("{\"type\":\"summary\",\"bytes_fed\":%llu,\"frame_count\":%llu,"
               "\"zstd_frame_count\":%llu,\"skippable_frame_count\":%llu,"
               "\"bad_packet_count\":%llu,\"recovered_bad_packet_count\":%llu,"
               "\"empty_frame_count\":%llu,\"duplicate_frame_count\":%llu,"
               "\"block_count\":%llu,\"chunk_size\":%zu,"
               "\"navigator_state_bytes\":%zu,\"finish_status\":%d,"
               "\"finish_status_name\":\"%s\"}\n",
               (unsigned long long)stats.bytes_fed,
               (unsigned long long)stats.frame_count,
               (unsigned long long)stats.zstd_frame_count,
               (unsigned long long)stats.skippable_frame_count,
               (unsigned long long)stats.bad_packet_count,
               (unsigned long long)stats.recovered_bad_packet_count,
               (unsigned long long)stats.empty_frame_count,
               (unsigned long long)stats.duplicate_frame_count,
               (unsigned long long)stats.block_count,
               chunk_size, zfn_navigator_size(), (int)finish_status,
               zfn_status_name(finish_status));
    } else {
        fprintf(stderr,
                "summary bytes=%llu frames=%llu zstd=%llu skippable=%llu "
                "bad=%llu recovered=%llu empty=%llu duplicate=%llu blocks=%llu "
                "state=%zu bytes\n",
                (unsigned long long)stats.bytes_fed,
                (unsigned long long)stats.frame_count,
                (unsigned long long)stats.zstd_frame_count,
                (unsigned long long)stats.skippable_frame_count,
                (unsigned long long)stats.bad_packet_count,
                (unsigned long long)stats.recovered_bad_packet_count,
                (unsigned long long)stats.empty_frame_count,
                (unsigned long long)stats.duplicate_frame_count,
                (unsigned long long)stats.block_count,
                zfn_navigator_size());
    }

    if (exit_code == 0 && (zfn_has_bad_packet(navigator) || finish_status != ZFN_OK)) {
        exit_code = 3;
    }

    zfn_destroy(navigator);
    free(buffer);
    if (owns_file) {
        fclose(input);
    }
    return exit_code;
}
