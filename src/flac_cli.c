#define _GNU_SOURCE

#include "flacmeta/flacmeta.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct json_sink {
    FILE *out;
    int block_count;
    bool detail_open;
    bool vorbis_open;
    bool comments_open;
    bool first_comment;
} json_sink_t;

typedef struct text_sink {
    FILE *out;
    int block_count;
} text_sink_t;

static const char *block_type_name(uint8_t type) {
    switch (type) {
    case 0:
        return "streaminfo";
    case 1:
        return "padding";
    case 2:
        return "application";
    case 3:
        return "seektable";
    case 4:
        return "vorbis_comment";
    case 5:
        return "cue_sheet";
    case 6:
        return "picture";
    case 127:
        return "invalid";
    default:
        return "unknown";
    }
}

static void write_json_quoted(FILE *out, const uint8_t *bytes, size_t length) {
    fputc('"', out);
    for (size_t i = 0; i < length; ++i) {
        unsigned char value = bytes[i];

        switch (value) {
        case '"':
            fputs("\\\"", out);
            continue;
        case '\\':
            fputs("\\\\", out);
            continue;
        case '\b':
            fputs("\\b", out);
            continue;
        case '\f':
            fputs("\\f", out);
            continue;
        case '\n':
            fputs("\\n", out);
            continue;
        case '\r':
            fputs("\\r", out);
            continue;
        case '\t':
            fputs("\\t", out);
            continue;
        default:
            break;
        }

        if (value < 0x20) {
            fprintf(out, "\\u%04x", value);
        } else if (value < 0x80) {
            fputc(value, out);
        } else {
            uint32_t codepoint = 0;
            size_t sequence_length = 0;

            if ((value & 0xE0) == 0xC0 && i + 1 < length &&
                (bytes[i + 1] & 0xC0) == 0x80) {
                codepoint = value & 0x1F;
                sequence_length = 2;
            } else if ((value & 0xF0) == 0xE0 && i + 2 < length &&
                       (bytes[i + 1] & 0xC0) == 0x80 &&
                       (bytes[i + 2] & 0xC0) == 0x80) {
                codepoint = value & 0x0F;
                sequence_length = 3;
            } else if ((value & 0xF8) == 0xF0 && i + 3 < length &&
                       (bytes[i + 1] & 0xC0) == 0x80 &&
                       (bytes[i + 2] & 0xC0) == 0x80 &&
                       (bytes[i + 3] & 0xC0) == 0x80) {
                codepoint = value & 0x07;
                sequence_length = 4;
            } else {
                fputs("\\ufffd", out);
                continue;
            }

            for (size_t j = 1; j < sequence_length; ++j) {
                codepoint = (codepoint << 6) | (bytes[i + j] & 0x3F);
            }
            i += sequence_length - 1;

            if (codepoint <= 0xFFFF) {
                fprintf(out, "\\u%04x", codepoint);
            } else {
                codepoint -= 0x10000;
                fprintf(out, "\\u%04x\\u%04x",
                        0xD800 + (codepoint >> 10),
                        0xDC00 + (codepoint & 0x3FF));
            }
        }
    }
    fputc('"', out);
}

static void write_json_hex(FILE *out, const uint8_t *bytes, size_t length) {
    for (size_t i = 0; i < length; ++i) {
        fprintf(out, "%02x", bytes[i]);
    }
}

static void write_string_fields(FILE *out, const uint8_t *bytes, size_t length,
                               uint64_t offset) {
    fprintf(out, "\"offset\":%llu,\"length\":%zu,\"text\":",
            (unsigned long long)offset, length);
    write_json_quoted(out, bytes == NULL ? (const uint8_t *)"" : bytes, length);
    fputs(",\"hex\":\"", out);
    write_json_hex(out, bytes == NULL ? (const uint8_t *)"" : bytes, length);
    fputc('"', out);
}

static int json_on_magic(void *user_data, uint64_t offset) {
    (void)user_data;
    (void)offset;
    return 0;
}

static int json_on_block_header(void *user_data,
                                const flac_block_info_t *block) {
    json_sink_t *sink = (json_sink_t *)user_data;
    if (sink->block_count > 0) {
        fputc(',', sink->out);
    }

    fprintf(sink->out,
            "{\"index\":%d,\"type\":%u,\"type_name\":\"%s\",\"last\":%s,"
            "\"header_offset\":%llu,\"body_offset\":%llu,\"length\":%u,"
            "\"end_offset\":%llu",
            sink->block_count, block->type, block_type_name(block->type),
            block->last ? "true" : "false",
            (unsigned long long)block->header_offset,
            (unsigned long long)block->body_offset, block->declared_length,
            (unsigned long long)block->end_offset);
    ++sink->block_count;

    if (block->type == 0 || block->type == 4 || block->type == 6) {
        fputs(",\"detail\":{", sink->out);
        sink->detail_open = true;
    }
    if (block->type == 4) {
        fputs("\"vorbis_comment\":{", sink->out);
        sink->vorbis_open = true;
    }
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_streaminfo(void *user_data,
                              const flac_block_info_t *block,
                              const flac_streaminfo_t *info) {
    (void)block;
    json_sink_t *sink = (json_sink_t *)user_data;
    fputs("\"streaminfo\":{", sink->out);
    fprintf(sink->out,
            "\"min_block_size\":%u,\"max_block_size\":%u,"
            "\"min_frame_size\":%u,\"max_frame_size\":%u,"
            "\"sample_rate\":%u,\"channels\":%u,\"bits_per_sample\":%u,"
            "\"total_samples\":%llu,\"md5_hex\":\"",
            info->min_block_size, info->max_block_size,
            info->min_frame_size, info->max_frame_size, info->sample_rate,
            info->channels, info->bits_per_sample,
            (unsigned long long)info->total_samples);
    write_json_hex(sink->out, info->md5, sizeof(info->md5));
    fputs("\"}", sink->out);
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_vorbis_vendor(void *user_data,
                                 const flac_block_info_t *block,
                                 const uint8_t *text, size_t length,
                                 uint64_t offset) {
    (void)block;
    json_sink_t *sink = (json_sink_t *)user_data;
    fputs("\"vendor\":{", sink->out);
    write_string_fields(sink->out, text, length, offset);
    fputs("},\"comments\":[", sink->out);
    sink->comments_open = true;
    sink->first_comment = true;
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_vorbis_comment(void *user_data,
                                  const flac_block_info_t *block,
                                  uint32_t index, const uint8_t *text,
                                  size_t length, uint64_t offset) {
    (void)block;
    json_sink_t *sink = (json_sink_t *)user_data;
    if (!sink->first_comment) {
        fputc(',', sink->out);
    }
    sink->first_comment = false;
    fprintf(sink->out, "{\"index\":%u,", index);
    write_string_fields(sink->out, text, length, offset);
    fputc('}', sink->out);
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_picture(void *user_data,
                           const flac_block_info_t *block,
                           const flac_picture_info_t *picture) {
    (void)block;
    json_sink_t *sink = (json_sink_t *)user_data;
    fputs("\"picture\":{", sink->out);
    fprintf(sink->out,
            "\"picture_type\":%u,\"width\":%u,\"height\":%u,"
            "\"color_depth\":%u,\"colors_used\":%u,\"image_length\":%u,"
            "\"picture_type_offset\":%llu,"
            "\"mime_length_offset\":%llu,"
            "\"description_length_offset\":%llu,\"width_offset\":%llu,"
            "\"height_offset\":%llu,\"color_depth_offset\":%llu,"
            "\"colors_used_offset\":%llu,\"image_length_offset\":%llu,"
            "\"image_data_offset\":%llu,\"mime\":{",
            picture->picture_type, picture->width, picture->height,
            picture->color_depth, picture->colors_used, picture->image_length,
            (unsigned long long)picture->picture_type_offset,
            (unsigned long long)picture->mime_length_offset,
            (unsigned long long)picture->description_length_offset,
            (unsigned long long)picture->width_offset,
            (unsigned long long)picture->height_offset,
            (unsigned long long)picture->color_depth_offset,
            (unsigned long long)picture->colors_used_offset,
            (unsigned long long)picture->image_length_offset,
            (unsigned long long)picture->image_data_offset);
    write_string_fields(sink->out, picture->mime, picture->mime_length,
                        picture->mime_offset);
    fputs("},\"description\":{", sink->out);
    write_string_fields(sink->out, picture->description,
                        picture->description_length,
                        picture->description_offset);
    fputs("}}", sink->out);
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_block_end(void *user_data,
                              const flac_block_info_t *block) {
    (void)block;
    json_sink_t *sink = (json_sink_t *)user_data;
    if (sink->comments_open) {
        fputc(']', sink->out);
        sink->comments_open = false;
    }
    if (sink->vorbis_open) {
        fputc('}', sink->out);
        sink->vorbis_open = false;
    }
    if (sink->detail_open) {
        fputc('}', sink->out);
        sink->detail_open = false;
    }
    fputc('}', sink->out);
    return ferror(sink->out) ? 1 : 0;
}

static int json_on_complete(void *user_data, uint64_t end_offset) {
    json_sink_t *sink = (json_sink_t *)user_data;
    fprintf(sink->out,
            "],\"block_count\":%d,\"metadata_end_offset\":%llu}",
            sink->block_count, (unsigned long long)end_offset);
    return ferror(sink->out) ? 1 : 0;
}

static int text_on_block_header(void *user_data,
                               const flac_block_info_t *block) {
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out,
            "Block %d: type=%u (%s) last=%s offsets=[%llu,%llu) length=%u\n",
            sink->block_count, block->type, block_type_name(block->type),
            block->last ? "yes" : "no",
            (unsigned long long)block->header_offset,
            (unsigned long long)block->end_offset, block->declared_length);
    ++sink->block_count;
    return 0;
}

static int text_on_streaminfo(void *user_data,
                             const flac_block_info_t *block,
                             const flac_streaminfo_t *info) {
    (void)block;
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out,
            "  STREAMINFO block=%u..%u sample_rate=%u channels=%u "
            "bits=%u samples=%llu md5=",
            info->min_block_size, info->max_block_size, info->sample_rate,
            info->channels, info->bits_per_sample,
            (unsigned long long)info->total_samples);
    for (size_t i = 0; i < sizeof(info->md5); ++i) {
        fprintf(sink->out, "%02x", info->md5[i]);
    }
    fputc('\n', sink->out);
    return 0;
}

static int text_on_vorbis_vendor(void *user_data,
                                 const flac_block_info_t *block,
                                 const uint8_t *text, size_t length,
                                 uint64_t offset) {
    (void)block;
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out, "  vendor @%llu (%zu bytes): ",
            (unsigned long long)offset, length);
    fwrite(text == NULL ? (const uint8_t *)"" : text, 1, length, sink->out);
    fputc('\n', sink->out);
    return 0;
}

static int text_on_vorbis_comment(void *user_data,
                                  const flac_block_info_t *block,
                                  uint32_t index, const uint8_t *text,
                                  size_t length, uint64_t offset) {
    (void)block;
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out, "  comment[%u] @%llu (%zu bytes): ", index,
            (unsigned long long)offset, length);
    fwrite(text == NULL ? (const uint8_t *)"" : text, 1, length, sink->out);
    fputc('\n', sink->out);
    return 0;
}

static int text_on_picture(void *user_data,
                           const flac_block_info_t *block,
                           const flac_picture_info_t *picture) {
    (void)block;
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out,
            "  picture type=%u %ux%u depth=%u colors=%u mime=",
            picture->picture_type, picture->width, picture->height,
            picture->color_depth, picture->colors_used);
    fwrite(picture->mime == NULL ? (const uint8_t *)"" : picture->mime, 1,
           picture->mime_length, sink->out);
    fprintf(sink->out, " description=");
    fwrite(picture->description == NULL ? (const uint8_t *)""
                                        : picture->description,
           1, picture->description_length, sink->out);
    fprintf(sink->out, " image_offset=%llu image_length=%u\n",
            (unsigned long long)picture->image_data_offset,
            picture->image_length);
    return 0;
}

static int text_on_block_end(void *user_data,
                             const flac_block_info_t *block) {
    (void)block;
    text_sink_t *sink = (text_sink_t *)user_data;
    fputc('\n', sink->out);
    return 0;
}

static int text_on_complete(void *user_data, uint64_t end_offset) {
    text_sink_t *sink = (text_sink_t *)user_data;
    fprintf(sink->out, "metadata complete at offset %llu, blocks=%d\n",
            (unsigned long long)end_offset, sink->block_count);
    return 0;
}

static void print_error_json(const flac_error_t *error) {
    char *buffer = NULL;
    size_t size = 0;
    FILE *stream = open_memstream(&buffer, &size);
    if (stream == NULL) {
        fprintf(stderr, "flacmeta: %s at offset %llu: %s\n",
                flac_status_name(error->code),
                (unsigned long long)error->offset, error->message);
        return;
    }

    fputs("{\"ok\":false,\"error\":{\"code\":", stream);
    fprintf(stream, "%d", (int)error->code);
    fputs(",\"name\":\"", stream);
    fputs(flac_status_name(error->code), stream);
    fputs("\",\"offset\":", stream);
    fprintf(stream, "%llu", (unsigned long long)error->offset);
    fputs(",\"message\":", stream);
    write_json_quoted(stream, (const uint8_t *)error->message,
                      strlen(error->message));
    fputs("}}", stream);
    fclose(stream);
    fwrite(buffer, 1, size, stdout);
    fputc('\n', stdout);
    free(buffer);
}

static bool parse_size(const char *text, size_t *value) {
    if (text == NULL || value == NULL || *text == '\0') {
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long number = strtoull(text, &end, 10);
    if (errno != 0 || end == text) {
        return false;
    }

    unsigned long long multiplier = 1;
    if (*end != '\0') {
        char suffix = *end++;
        switch (suffix) {
        case 'k':
        case 'K':
            multiplier = 1024ULL;
            break;
        case 'm':
        case 'M':
            multiplier = 1024ULL * 1024ULL;
            break;
        case 'g':
        case 'G':
            multiplier = 1024ULL * 1024ULL * 1024ULL;
            break;
        default:
            return false;
        }
        if (*end != '\0') {
            return false;
        }
    }

    if (number > SIZE_MAX / multiplier) {
        return false;
    }
    *value = (size_t)(number * multiplier);
    return true;
}

static void usage(FILE *out) {
    fputs("Usage:\n", out);
    fputs("  flacmeta check <file> [--format json|text] "
          "[--chunk-size BYTES] [--report PATH] [--full-file]\n", out);
    fputs("  flacmeta bench [--bytes BYTES] [--chunk-size BYTES] "
          "[--rounds N] [--warmup N] [--gate-mbps N] [--report PATH]\n", out);
}

static int cmd_check(int argc, char **argv) {
    const char *path = NULL;
    const char *report_path = NULL;
    size_t chunk_size = 16 * 1024;
    bool json_format = true;
    bool full_file = false;

    for (int i = 2; i < argc; ++i) {
        const char *argument = argv[i];
        if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0) {
            usage(stdout);
            return 0;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (i + 1 >= argc || !parse_size(argv[++i], &chunk_size)) {
                fprintf(stderr, "flacmeta: invalid --chunk-size\n");
                return 2;
            }
        } else if (strncmp(argument, "--chunk-size=", 13) == 0) {
            if (!parse_size(argument + 13, &chunk_size)) {
                fprintf(stderr, "flacmeta: invalid --chunk-size\n");
                return 2;
            }
        } else if (strcmp(argument, "--format") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "flacmeta: missing --format value\n");
                return 2;
            }
            const char *format = argv[++i];
            if (strcmp(format, "json") == 0) {
                json_format = true;
            } else if (strcmp(format, "text") == 0) {
                json_format = false;
            } else {
                fprintf(stderr, "flacmeta: unsupported format %s\n", format);
                return 2;
            }
        } else if (strncmp(argument, "--format=", 9) == 0) {
            const char *format = argument + 9;
            if (strcmp(format, "json") != 0 && strcmp(format, "text") != 0) {
                fprintf(stderr, "flacmeta: unsupported format %s\n", format);
                return 2;
            }
            json_format = strcmp(format, "json") == 0;
        } else if (strcmp(argument, "--report") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "flacmeta: missing --report path\n");
                return 2;
            }
            report_path = argv[++i];
        } else if (strncmp(argument, "--report=", 9) == 0) {
            report_path = argument + 9;
        } else if (strcmp(argument, "--full-file") == 0) {
            full_file = true;
        } else if (strcmp(argument, "-") == 0) {
            if (path == NULL) {
                path = argument;
            } else {
                fprintf(stderr, "flacmeta: multiple input paths\n");
                return 2;
            }
        } else if (argument[0] == '-') {
            fprintf(stderr, "flacmeta: unknown option %s\n", argument);
            usage(stderr);
            return 2;
        } else if (path == NULL) {
            path = argument;
        } else {
            fprintf(stderr, "flacmeta: multiple input paths\n");
            return 2;
        }
    }

    if (path == NULL || chunk_size == 0) {
        usage(stderr);
        return 2;
    }

    FILE *input = strcmp(path, "-") == 0 ? stdin : fopen(path, "rb");
    if (input == NULL) {
        fprintf(stderr, "flacmeta: cannot open %s: %s\n", path,
                strerror(errno));
        return 4;
    }

    uint8_t *read_buffer = malloc(chunk_size);
    if (read_buffer == NULL) {
        fprintf(stderr, "flacmeta: out of memory for read buffer\n");
        if (input != stdin) {
            fclose(input);
        }
        return 15;
    }

    flac_options_t options;
    flac_options_default(&options);
    options.strict_metadata_eof = !full_file;

    json_sink_t json_sink;
    text_sink_t text_sink;
    flac_sink_t sink;
    FILE *json_stream = NULL;
    char *json_buffer = NULL;
    size_t json_size = 0;

    memset(&json_sink, 0, sizeof(json_sink));
    memset(&text_sink, 0, sizeof(text_sink));
    memset(&sink, 0, sizeof(sink));

    if (json_format) {
        json_stream = open_memstream(&json_buffer, &json_size);
        if (json_stream == NULL) {
            fprintf(stderr, "flacmeta: cannot create JSON output stream\n");
            free(read_buffer);
            if (input != stdin) {
                fclose(input);
            }
            return 15;
        }
        json_sink.out = json_stream;
        sink.user_data = &json_sink;
        sink.on_magic = json_on_magic;
        sink.on_block_header = json_on_block_header;
        sink.on_streaminfo = json_on_streaminfo;
        sink.on_vorbis_vendor = json_on_vorbis_vendor;
        sink.on_vorbis_comment = json_on_vorbis_comment;
        sink.on_picture = json_on_picture;
        sink.on_block_end = json_on_block_end;
        sink.on_complete = json_on_complete;
        fputs("{\"ok\":true,\"format\":\"flac-metadata\","
              "\"magic\":\"fLaC\",\"magic_offset\":0,\"blocks\":[",
              json_stream);
    } else {
        text_sink.out = stdout;
        sink.user_data = &text_sink;
        sink.on_block_header = text_on_block_header;
        sink.on_streaminfo = text_on_streaminfo;
        sink.on_vorbis_vendor = text_on_vorbis_vendor;
        sink.on_vorbis_comment = text_on_vorbis_comment;
        sink.on_picture = text_on_picture;
        sink.on_block_end = text_on_block_end;
        sink.on_complete = text_on_complete;
    }

    flac_parser_t *parser = flac_parser_create(&options, &sink);
    if (parser == NULL) {
        fprintf(stderr, "flacmeta: cannot create parser\n");
        if (json_stream != NULL) {
            fclose(json_stream);
        }
        free(json_buffer);
        free(read_buffer);
        if (input != stdin) {
            fclose(input);
        }
        return 15;
    }

    int exit_code = 0;
    while (!feof(input)) {
        size_t read_count = fread(read_buffer, 1, chunk_size, input);
        if (read_count > 0) {
            flac_status_t status =
                flac_parser_feed(parser, read_buffer, read_count);
            if (status != FLAC_OK) {
                const flac_error_t *error = flac_parser_error(parser);
                if (json_format) {
                    print_error_json(error);
                } else {
                    fprintf(stderr, "flacmeta: %s at offset %llu: %s\n",
                            flac_status_name(error->code),
                            (unsigned long long)error->offset,
                            error->message);
                }
                exit_code = 2;
                goto cleanup;
            }
        }
        if (ferror(input)) {
            fprintf(stderr, "flacmeta: read failed for %s: %s\n", path,
                    strerror(errno));
            exit_code = 4;
            goto cleanup;
        }
        if (read_count == 0) {
            break;
        }
        if (full_file && flac_parser_complete(parser)) {
            break;
        }
    }

    flac_status_t status = flac_parser_finish(parser);
    if (status != FLAC_OK) {
        const flac_error_t *error = flac_parser_error(parser);
        if (json_format) {
            print_error_json(error);
        } else {
            fprintf(stderr, "flacmeta: %s at offset %llu: %s\n",
                    flac_status_name(error->code),
                    (unsigned long long)error->offset, error->message);
        }
        exit_code = 2;
        goto cleanup;
    }

    if (json_format) {
        if (fclose(json_stream) != 0) {
            json_stream = NULL;
            fprintf(stderr, "flacmeta: failed to finalize JSON output\n");
            exit_code = 15;
            goto cleanup;
        }
        json_stream = NULL;

        if (report_path != NULL) {
            FILE *report = fopen(report_path, "wb");
            if (report == NULL) {
                fprintf(stderr, "flacmeta: cannot write %s: %s\n",
                        report_path, strerror(errno));
                exit_code = 4;
                goto cleanup;
            }
            fwrite(json_buffer, 1, json_size, report);
            if (fclose(report) != 0) {
                fprintf(stderr, "flacmeta: cannot close %s\n", report_path);
                exit_code = 4;
                goto cleanup;
            }
            fprintf(stderr, "wrote %s (%zu bytes)\n", report_path, json_size);
        } else {
            fwrite(json_buffer, 1, json_size, stdout);
            fputc('\n', stdout);
        }
    } else {
        fflush(stdout);
    }

cleanup:
    if (json_stream != NULL) {
        fclose(json_stream);
    }
    free(json_buffer);
    flac_parser_destroy(parser);
    free(read_buffer);
    if (input != stdin) {
        fclose(input);
    }
    return exit_code;
}

typedef struct byte_buffer {
    uint8_t *data;
    size_t length;
    size_t capacity;
} byte_buffer_t;

static int byte_buffer_reserve(byte_buffer_t *buffer, size_t required) {
    if (required <= buffer->capacity) {
        return 0;
    }
    size_t capacity = buffer->capacity == 0 ? 4096 : buffer->capacity;
    while (capacity < required) {
        if (capacity > SIZE_MAX / 2) {
            capacity = required;
            break;
        }
        capacity *= 2;
    }
    uint8_t *resized = realloc(buffer->data, capacity);
    if (resized == NULL) {
        return -1;
    }
    buffer->data = resized;
    buffer->capacity = capacity;
    return 0;
}

static int byte_buffer_append(byte_buffer_t *buffer, const uint8_t *bytes,
                              size_t length) {
    if (byte_buffer_reserve(buffer, buffer->length + length) != 0) {
        return -1;
    }
    memcpy(buffer->data + buffer->length, bytes, length);
    buffer->length += length;
    return 0;
}

static int byte_buffer_append_zero(byte_buffer_t *buffer, size_t length) {
    if (byte_buffer_reserve(buffer, buffer->length + length) != 0) {
        return -1;
    }
    memset(buffer->data + buffer->length, 0, length);
    buffer->length += length;
    return 0;
}

static void make_streaminfo_body(uint8_t body[34]) {
    memset(body, 0, 34);
    body[0] = 0x10;
    body[1] = 0x00;
    body[2] = 0x10;
    body[3] = 0x00;
    body[4] = 0x00;
    body[5] = 0x12;
    body[6] = 0x34;
    body[7] = 0x00;
    body[8] = 0x56;
    body[9] = 0x78;

    uint64_t packed = ((uint64_t)44100 << 44) |
                      ((uint64_t)(2 - 1) << 41) |
                      ((uint64_t)(16 - 1) << 36) |
                      123456789ULL;
    for (int i = 0; i < 8; ++i) {
        body[10 + i] = (uint8_t)(packed >> (56 - i * 8));
    }
    for (int i = 0; i < 16; ++i) {
        body[18 + i] = (uint8_t)(0xA0 + i);
    }
}

static int append_block(byte_buffer_t *buffer, uint8_t type, bool last,
                        const uint8_t *body, size_t body_length) {
    uint8_t header[4];
    header[0] = (uint8_t)((last ? 0x80 : 0x00) | (type & 0x7F));
    header[1] = (uint8_t)((body_length >> 16) & 0xFF);
    header[2] = (uint8_t)((body_length >> 8) & 0xFF);
    header[3] = (uint8_t)(body_length & 0xFF);
    if (byte_buffer_append(buffer, header, sizeof(header)) != 0) {
        return -1;
    }
    if (body_length != 0 && body != NULL &&
        byte_buffer_append(buffer, body, body_length) != 0) {
        return -1;
    }
    return 0;
}

static int build_benchmark_buffer(byte_buffer_t *buffer, size_t target_bytes) {
    static const uint8_t magic[4] = {'f', 'L', 'a', 'C'};
    uint8_t streaminfo[34];
    make_streaminfo_body(streaminfo);

    if (byte_buffer_append(buffer, magic, sizeof(magic)) != 0 ||
        append_block(buffer, 0, false, streaminfo, sizeof(streaminfo)) != 0) {
        return -1;
    }

    uint32_t block_index = 0;
    while (buffer->length < target_bytes) {
        size_t remaining = target_bytes - buffer->length;
        size_t body_length = remaining > 4 ? remaining - 4 : 0;
        bool last = true;
        if (body_length > 0x00FFFFFFu) {
            body_length = 0x00FFFFFFu;
            last = false;
        }

        uint8_t type = (block_index % 2 == 0) ? 1 : 100;
        if (append_block(buffer, type, last, NULL, body_length) != 0) {
            return -1;
        }
        if (byte_buffer_append_zero(buffer, body_length) != 0) {
            return -1;
        }
        ++block_index;
        if (last) {
            break;
        }
    }
    return 0;
}

static double monotonic_seconds(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec / 1000000000.0;
}

static int run_benchmark_once(const uint8_t *data, size_t length,
                              size_t chunk_size, double *elapsed_seconds) {
    flac_options_t options;
    flac_options_default(&options);
    flac_parser_t *parser = flac_parser_create(&options, NULL);
    if (parser == NULL) {
        return FLAC_ERR_NOMEM;
    }

    size_t position = 0;
    double start = monotonic_seconds();
    while (position < length) {
        size_t take = length - position;
        if (take > chunk_size) {
            take = chunk_size;
        }
        flac_status_t status = flac_parser_feed(parser, data + position, take);
        if (status != FLAC_OK) {
            flac_parser_destroy(parser);
            return status;
        }
        position += take;
    }
    flac_status_t status = flac_parser_finish(parser);
    double finish = monotonic_seconds();
    flac_parser_destroy(parser);
    if (status != FLAC_OK) {
        return status;
    }
    *elapsed_seconds = finish - start;
    return FLAC_OK;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    if (a < b) {
        return -1;
    }
    if (a > b) {
        return 1;
    }
    return 0;
}

static uint64_t read_vm_hwm_kib(void) {
    FILE *status = fopen("/proc/self/status", "r");
    if (status == NULL) {
        return 0;
    }
    char line[256];
    uint64_t value = 0;
    while (fgets(line, sizeof(line), status) != NULL) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            (void)sscanf(line + 6, "%llu", (unsigned long long *)&value);
            break;
        }
    }
    fclose(status);
    return value;
}

static int cmd_bench(int argc, char **argv) {
    size_t target_bytes = 64ULL * 1024 * 1024;
    size_t chunk_size = 64 * 1024;
    unsigned rounds = 5;
    unsigned warmup = 1;
    double gate_mbps = 300.0;
    const char *report_path = NULL;

    for (int i = 2; i < argc; ++i) {
        const char *argument = argv[i];
        if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0) {
            usage(stdout);
            return 0;
        } else if (strcmp(argument, "--bytes") == 0) {
            if (i + 1 >= argc || !parse_size(argv[++i], &target_bytes)) {
                fprintf(stderr, "flacmeta: invalid --bytes\n");
                return 2;
            }
        } else if (strncmp(argument, "--bytes=", 8) == 0) {
            if (!parse_size(argument + 8, &target_bytes)) {
                fprintf(stderr, "flacmeta: invalid --bytes\n");
                return 2;
            }
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (i + 1 >= argc || !parse_size(argv[++i], &chunk_size)) {
                fprintf(stderr, "flacmeta: invalid --chunk-size\n");
                return 2;
            }
        } else if (strncmp(argument, "--chunk-size=", 13) == 0) {
            if (!parse_size(argument + 13, &chunk_size)) {
                fprintf(stderr, "flacmeta: invalid --chunk-size\n");
                return 2;
            }
        } else if (strcmp(argument, "--rounds") == 0) {
            if (i + 1 >= argc) {
                return 2;
            }
            rounds = (unsigned)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argument, "--warmup") == 0) {
            if (i + 1 >= argc) {
                return 2;
            }
            warmup = (unsigned)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argument, "--gate-mbps") == 0) {
            if (i + 1 >= argc) {
                return 2;
            }
            gate_mbps = strtod(argv[++i], NULL);
        } else if (strcmp(argument, "--report") == 0) {
            if (i + 1 >= argc) {
                return 2;
            }
            report_path = argv[++i];
        } else if (strncmp(argument, "--report=", 9) == 0) {
            report_path = argument + 9;
        } else {
            fprintf(stderr, "flacmeta: unknown bench option %s\n", argument);
            usage(stderr);
            return 2;
        }
    }

    if (target_bytes == 0 || chunk_size == 0 || rounds == 0 ||
        gate_mbps <= 0.0) {
        fprintf(stderr, "flacmeta: invalid bench parameters\n");
        return 2;
    }

    byte_buffer_t fixture = {0};
    if (build_benchmark_buffer(&fixture, target_bytes) != 0) {
        fprintf(stderr, "flacmeta: failed to build benchmark fixture\n");
        free(fixture.data);
        return 15;
    }

    for (unsigned i = 0; i < warmup; ++i) {
        double elapsed = 0.0;
        flac_status_t status = run_benchmark_once(
            fixture.data, fixture.length, chunk_size, &elapsed);
        if (status != FLAC_OK) {
            fprintf(stderr, "flacmeta: warmup parse failed: %s\n",
                    flac_status_name(status));
            free(fixture.data);
            return 2;
        }
    }

    double *throughputs = calloc(rounds, sizeof(*throughputs));
    double *sorted = calloc(rounds, sizeof(*sorted));
    if (throughputs == NULL || sorted == NULL) {
        fprintf(stderr, "flacmeta: out of memory for benchmark results\n");
        free(throughputs);
        free(sorted);
        free(fixture.data);
        return 15;
    }

    double total = 0.0;
    double best = 0.0;
    for (unsigned i = 0; i < rounds; ++i) {
        double elapsed = 0.0;
        flac_status_t status = run_benchmark_once(
            fixture.data, fixture.length, chunk_size, &elapsed);
        if (status != FLAC_OK) {
            fprintf(stderr, "flacmeta: benchmark parse failed: %s\n",
                    flac_status_name(status));
            free(throughputs);
            free(sorted);
            free(fixture.data);
            return 2;
        }
        throughputs[i] = (double)fixture.length / (1024.0 * 1024.0) / elapsed;
        sorted[i] = throughputs[i];
        total += throughputs[i];
        if (throughputs[i] > best) {
            best = throughputs[i];
        }
    }
    qsort(sorted, rounds, sizeof(*sorted), compare_double);
    double median = rounds % 2 == 1
                        ? sorted[rounds / 2]
                        : (sorted[rounds / 2 - 1] + sorted[rounds / 2]) / 2.0;
    double mean = total / (double)rounds;
    size_t state_bytes = flac_parser_state_bytes();
    uint64_t rss_kib = read_vm_hwm_kib();
    bool throughput_passed = median >= gate_mbps;
    bool state_passed = state_bytes < FLACMETA_STATE_LIMIT_BYTES;
    bool passed = throughput_passed && state_passed;

    char *report = NULL;
    size_t report_size = 0;
    FILE *stream = open_memstream(&report, &report_size);
    if (stream == NULL) {
        fprintf(stderr, "flacmeta: cannot create benchmark report\n");
        free(throughputs);
        free(sorted);
        free(fixture.data);
        return 15;
    }

    fputs("{\n  \"ok\": ", stream);
    fputs(passed ? "true" : "false", stream);
    fputs(",\n  \"command\": \"bench\",\n", stream);
    fprintf(stream, "  \"input_bytes\": %zu,\n", fixture.length);
    fprintf(stream, "  \"input_mib\": %.6f,\n",
            (double)fixture.length / (1024.0 * 1024.0));
    fprintf(stream, "  \"chunk_size\": %zu,\n", chunk_size);
    fprintf(stream, "  \"rounds\": %u,\n", rounds);
    fprintf(stream, "  \"warmup\": %u,\n", warmup);
    fputs("  \"throughput_mbps_decimal\": {", stream);
    fprintf(stream, "\"median\": %.3f, \"best\": %.3f, \"mean\": %.3f},\n",
            median, best, mean);
    fprintf(stream, "  \"gate_mbps_decimal\": %.3f,\n", gate_mbps);
    fputs("  \"throughput_passed\": ", stream);
    fputs(throughput_passed ? "true" : "false", stream);
    fputs(",\n", stream);
    fprintf(stream, "  \"parser_state_bytes\": %zu,\n", state_bytes);
    fprintf(stream, "  \"state_limit_bytes\": %zu,\n",
            (size_t)FLACMETA_STATE_LIMIT_BYTES);
    fputs("  \"state_passed\": ", stream);
    fputs(state_passed ? "true" : "false", stream);
    fputs(",\n", stream);
    fprintf(stream, "  \"max_rss_kib\": %llu,\n",
            (unsigned long long)rss_kib);
    fputs("  \"per_round_mbps\": [", stream);
    for (unsigned i = 0; i < rounds; ++i) {
        if (i > 0) {
            fputs(", ", stream);
        }
        fprintf(stream, "%.3f", throughputs[i]);
    }
    fputs("],\n  \"passed\": ", stream);
    fputs(passed ? "true" : "false", stream);
    fputs("\n}\n", stream);
    fclose(stream);

    if (report_path != NULL) {
        FILE *output = fopen(report_path, "wb");
        if (output == NULL) {
            fprintf(stderr, "flacmeta: cannot write %s: %s\n", report_path,
                    strerror(errno));
            free(report);
            free(throughputs);
            free(sorted);
            free(fixture.data);
            return 4;
        }
        fwrite(report, 1, report_size, output);
        fclose(output);
        fprintf(stdout,
                "flacmeta bench: %zu bytes, median %.2f MB/s, best %.2f MB/s, "
                "state %zu bytes, gate %.0f MB/s, %s; report %s\n",
                fixture.length, median, best, state_bytes, gate_mbps,
                passed ? "PASS" : "FAIL", report_path);
    } else {
        fwrite(report, 1, report_size, stdout);
    }

    free(report);
    free(throughputs);
    free(sorted);
    free(fixture.data);
    return passed ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 ||
        strcmp(argv[1], "-h") == 0) {
        usage(stdout);
        return argc < 2 ? 2 : 0;
    }
    if (strcmp(argv[1], "check") == 0) {
        return cmd_check(argc, argv);
    }
    if (strcmp(argv[1], "bench") == 0) {
        return cmd_bench(argc, argv);
    }
    fprintf(stderr, "flacmeta: unknown command %s\n", argv[1]);
    usage(stderr);
    return 2;
}
