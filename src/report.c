#include "ubbp_report.h"

#include <stdlib.h>
#include <string.h>

typedef struct ubbp_pair_record {
    uint32_t id;
    uint32_t kind;
    uint64_t open_char;
    uint64_t open_byte;
    uint64_t close_char;
    uint64_t close_byte;
    uint64_t range_end_char;
    uint64_t range_end_byte;
    uint8_t open_direction;
    uint8_t close_direction;
} ubbp_pair_record;

typedef struct ubbp_orphan_record {
    uint32_t id;
    uint32_t kind;
    uint32_t role;
    uint32_t reason;
    uint32_t codepoint;
    uint32_t expected_kind;
    uint64_t char_offset;
    uint64_t byte_offset;
} ubbp_orphan_record;

typedef struct ubbp_control_record {
    uint32_t id;
    uint32_t related_id;
    uint32_t codepoint;
    uint32_t category;
    uint32_t role;
    uint32_t direction;
    uint32_t direction_before;
    uint32_t direction_after;
    uint32_t stack_depth;
    uint64_t char_offset;
    uint64_t byte_offset;
} ubbp_control_record;

typedef struct ubbp_range_record {
    uint32_t id;
    uint32_t direction;
    uint32_t stack_depth;
    uint64_t start_char;
    uint64_t start_byte;
    uint64_t end_char;
    uint64_t end_byte;
} ubbp_range_record;

typedef struct ubbp_resolution_record {
    uint32_t id;
    uint32_t related_id;
    uint32_t codepoint;
    uint32_t direction;
    uint64_t char_offset;
    uint64_t byte_offset;
} ubbp_resolution_record;

typedef struct ubbp_diagnostic_record {
    uint32_t id;
    uint32_t code;
    uint32_t codepoint;
    uint64_t char_offset;
    uint64_t byte_offset;
    char message[96];
} ubbp_diagnostic_record;

struct ubbp_report {
    ubbp_pair_record *pairs;
    size_t pairs_count;
    size_t pairs_capacity;

    ubbp_orphan_record *orphans;
    size_t orphans_count;
    size_t orphans_capacity;

    ubbp_control_record *controls;
    size_t controls_count;
    size_t controls_capacity;

    ubbp_range_record *ranges;
    size_t ranges_count;
    size_t ranges_capacity;

    ubbp_resolution_record *resolutions;
    size_t resolutions_count;
    size_t resolutions_capacity;

    ubbp_diagnostic_record *diagnostics;
    size_t diagnostics_count;
    size_t diagnostics_capacity;

    uint64_t bytes;
    uint64_t code_points;
};

ubbp_report *ubbp_report_new(void) {
    return calloc(1, sizeof(ubbp_report));
}

void ubbp_report_free(ubbp_report *report) {
    if (report == NULL) {
        return;
    }
    free(report->pairs);
    free(report->orphans);
    free(report->controls);
    free(report->ranges);
    free(report->resolutions);
    free(report->diagnostics);
    free(report);
}

void ubbp_report_set_totals(ubbp_report *report, uint64_t bytes, uint64_t code_points) {
    if (report != NULL) {
        report->bytes = bytes;
        report->code_points = code_points;
    }
}

size_t ubbp_report_diagnostic_count(const ubbp_report *report) {
    return report == NULL ? 0 : report->diagnostics_count;
}

size_t ubbp_report_pair_count(const ubbp_report *report) {
    return report == NULL ? 0 : report->pairs_count;
}

static int compare_pair_records(const void *left, const void *right) {
    const ubbp_pair_record *a = (const ubbp_pair_record *)left;
    const ubbp_pair_record *b = (const ubbp_pair_record *)right;
    if (a->open_char < b->open_char) return -1;
    if (a->open_char > b->open_char) return 1;
    if (a->id < b->id) return -1;
    if (a->id > b->id) return 1;
    return 0;
}

void ubbp_report_sort_pairs(ubbp_report *report) {
    if (report != NULL && report->pairs_count > 1) {
        qsort(report->pairs, report->pairs_count, sizeof(*report->pairs),
             compare_pair_records);
    }
}

#define UBBP_APPEND_RECORD(report, field, record)                                                \
    do {                                                                                         \
        if ((report)->field##_count == (report)->field##_capacity) {                             \
            size_t new_capacity = (report)->field##_capacity == 0                                \
                                      ? 16                                                       \
                                      : (report)->field##_capacity * 2;                          \
            void *new_array = realloc((report)->field, new_capacity * sizeof(*(report)->field)); \
            if (new_array == NULL) {                                                             \
                return 1;                                                                        \
            }                                                                                    \
            (report)->field = new_array;                                                         \
            (report)->field##_capacity = new_capacity;                                            \
        }                                                                                        \
        (report)->field[(report)->field##_count++] = (record);                                   \
    } while (0)

int ubbp_report_callback(void *user_data, const ubbp_event *event) {
    ubbp_report *report = (ubbp_report *)user_data;
    if (report == NULL || event == NULL) {
        return 1;
    }

    switch (event->type) {
    case UBBP_EVENT_PAIR: {
        ubbp_pair_record record = {
            .id = event->id,
            .kind = event->kind,
            .open_char = event->char_offset,
            .open_byte = event->byte_offset,
            .close_char = event->close_char_offset,
            .close_byte = event->close_byte_offset,
            .range_end_char = event->end_char_offset,
            .range_end_byte = event->end_byte_offset,
            .open_direction = event->direction,
            .close_direction = event->direction_after,
        };
        UBBP_APPEND_RECORD(report, pairs, record);
        break;
    }
    case UBBP_EVENT_ORPHAN: {
        ubbp_orphan_record record = {
            .id = event->id,
            .kind = event->kind,
            .role = event->role,
            .reason = event->reason,
            .codepoint = event->codepoint,
            .expected_kind = event->related_id,
            .char_offset = event->char_offset,
            .byte_offset = event->byte_offset,
        };
        UBBP_APPEND_RECORD(report, orphans, record);
        break;
    }
    case UBBP_EVENT_CONTROL: {
        ubbp_control_record record = {
            .id = event->id,
            .related_id = event->related_id,
            .codepoint = event->codepoint,
            .category = event->kind,
            .role = event->role,
            .direction = event->direction,
            .direction_before = event->direction_before,
            .direction_after = event->direction_after,
            .stack_depth = event->stack_depth,
            .char_offset = event->char_offset,
            .byte_offset = event->byte_offset,
        };
        UBBP_APPEND_RECORD(report, controls, record);
        break;
    }
    case UBBP_EVENT_DIRECTION_RANGE: {
        ubbp_range_record record = {
            .id = event->id,
            .direction = event->direction,
            .stack_depth = event->stack_depth,
            .start_char = event->char_offset,
            .start_byte = event->byte_offset,
            .end_char = event->end_char_offset,
            .end_byte = event->end_byte_offset,
        };
        UBBP_APPEND_RECORD(report, ranges, record);
        break;
    }
    case UBBP_EVENT_FSI_RESOLUTION: {
        ubbp_resolution_record record = {
            .id = event->id,
            .related_id = event->related_id,
            .codepoint = event->codepoint,
            .direction = event->direction,
            .char_offset = event->char_offset,
            .byte_offset = event->byte_offset,
        };
        UBBP_APPEND_RECORD(report, resolutions, record);
        break;
    }
    case UBBP_EVENT_DIAGNOSTIC: {
        ubbp_diagnostic_record record = {
            .id = event->id,
            .code = event->reason,
            .codepoint = event->codepoint,
            .char_offset = event->char_offset,
            .byte_offset = event->byte_offset,
        };
        if (event->message != NULL) {
            snprintf(record.message, sizeof(record.message), "%s", event->message);
        }
        UBBP_APPEND_RECORD(report, diagnostics, record);
        break;
    }
    }
    return 0;
}

static void write_indent(FILE *stream, int pretty, int depth) {
    if (!pretty) {
        return;
    }
    for (int index = 0; index < depth; index += 1) {
        fputs("  ", stream);
    }
}

static void write_direction_json(FILE *stream, uint32_t direction) {
    fputs("\"", stream);
    fputs(ubbp_direction_name((uint8_t)direction), stream);
    fputc('"', stream);
}

int ubbp_report_write_json(FILE *stream, const ubbp_report *report,
                           size_t parser_state_bytes, const ubbp_error *fatal_error,
                           int pretty) {
    if (stream == NULL || report == NULL) {
        return -1;
    }

    fputs("{", stream);
    if (pretty) fputc('\n', stream);
    write_indent(stream, pretty, 1);
    fputs("\"schema\":\"", stream);
    fputs(UBBP_SCHEMA, stream);
    fputs("\",", stream);
    if (pretty) fputc('\n', stream);

    write_indent(stream, pretty, 1);
    fprintf(stream, "\"version\":\"%s\",", UBBP_VERSION);
    if (pretty) fputc('\n', stream);

    write_indent(stream, pretty, 1);
    fprintf(stream, "\"input\":{\"bytes\":%llu,\"code_points\":%llu},",
            (unsigned long long)report->bytes,
            (unsigned long long)report->code_points);
    if (pretty) fputc('\n', stream);

    size_t orphan_opens = 0;
    size_t orphan_closes = 0;
    size_t control_pushes = 0;
    size_t control_pops = 0;
    for (size_t i = 0; i < report->orphans_count; i += 1) {
        if (report->orphans[i].role == UBBP_ORPHAN_OPEN) orphan_opens += 1;
        if (report->orphans[i].role == UBBP_ORPHAN_CLOSE) orphan_closes += 1;
    }
    for (size_t i = 0; i < report->controls_count; i += 1) {
        if (report->controls[i].role == 1) control_pushes += 1;
        if (report->controls[i].role == 2) control_pops += 1;
    }

    write_indent(stream, pretty, 1);
    fputs("\"counts\":{", stream);
    fprintf(stream, "\"pairs\":%zu,", report->pairs_count);
    fprintf(stream, "\"bracket_opens\":%zu,", report->pairs_count + orphan_opens);
    fprintf(stream, "\"bracket_closes\":%zu,", report->pairs_count + orphan_closes);
    fprintf(stream, "\"orphan_opens\":%zu,", orphan_opens);
    fprintf(stream, "\"orphan_closes\":%zu,", orphan_closes);
    fprintf(stream, "\"controls\":%zu,", report->controls_count);
    fprintf(stream, "\"control_pushes\":%zu,", control_pushes);
    fprintf(stream, "\"control_pops\":%zu,", control_pops);
    fprintf(stream, "\"text_ranges\":%zu,", report->ranges_count);
    fprintf(stream, "\"fsi_resolutions\":%zu,", report->resolutions_count);
    fprintf(stream, "\"diagnostics\":%zu", report->diagnostics_count);
    fputs("},", stream);
    if (pretty) fputc('\n', stream);

    write_indent(stream, pretty, 1);
    fprintf(stream, "\"parser_state_bytes\":%zu,", parser_state_bytes);
    if (pretty) fputc('\n', stream);

    if (fatal_error != NULL && fatal_error->status != UBBP_OK) {
        write_indent(stream, pretty, 1);
        fputs("\"error\":{", stream);
        fprintf(stream, "\"status\":\"%s\",", ubbp_status_name(fatal_error->status));
        fprintf(stream, "\"code\":\"%s\",",
                ubbp_diagnostic_name(fatal_error->diagnostic_code));
        fprintf(stream, "\"offset\":%llu,",
                (unsigned long long)fatal_error->char_offset);
        fprintf(stream, "\"byte_offset\":%llu,",
                (unsigned long long)fatal_error->byte_offset);
        fprintf(stream, "\"codepoint\":%u,", fatal_error->codepoint);
        fprintf(stream, "\"message\":\"%s\"", fatal_error->message);
        fputs("},", stream);
        if (pretty) fputc('\n', stream);
    } else {
        write_indent(stream, pretty, 1);
        fputs("\"error\":null,", stream);
        if (pretty) fputc('\n', stream);
    }

    fputs("\"pairs\":[", stream);
    for (size_t i = 0; i < report->pairs_count; i += 1) {
        const ubbp_pair_record *pair = &report->pairs[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"kind\":%u,\"kind_name\":\"%s\",",
                pair->id, pair->kind, ubbp_bracket_name((uint8_t)pair->kind));
        fputs("\"open\":{\"offset\":", stream);
        fprintf(stream, "%llu,\"byte_offset\":%llu},",
                (unsigned long long)pair->open_char,
                (unsigned long long)pair->open_byte);
        fputs("\"close\":{\"offset\":", stream);
        fprintf(stream, "%llu,\"byte_offset\":%llu},",
                (unsigned long long)pair->close_char,
                (unsigned long long)pair->close_byte);
        fputs("\"range\":{\"start_offset\":", stream);
        fprintf(stream, "%llu,\"end_offset\":%llu,\"start_byte\":%llu,\"end_byte\":%llu},",
                (unsigned long long)pair->open_char,
                (unsigned long long)pair->range_end_char,
                (unsigned long long)pair->open_byte,
                (unsigned long long)pair->range_end_byte);
        fputs("\"directions\":{\"open\":", stream);
        write_direction_json(stream, pair->open_direction);
        fputs(",\"close\":", stream);
        write_direction_json(stream, pair->close_direction);
        fputs("}}", stream);
    }
    if (pretty && report->pairs_count != 0) fputc('\n', stream);
    fputs("],", stream);
    if (pretty) fputc('\n', stream);

    fputs("\"orphans\":[", stream);
    for (size_t i = 0; i < report->orphans_count; i += 1) {
        const ubbp_orphan_record *orphan = &report->orphans[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"kind\":%u,\"kind_name\":\"%s\",",
                orphan->id, orphan->kind, ubbp_bracket_name((uint8_t)orphan->kind));
        fprintf(stream, "\"role\":\"%s\",",
                orphan->role == UBBP_ORPHAN_OPEN ? "open" : "close");
        fprintf(stream, "\"reason\":\"%s\",",
                ubbp_diagnostic_name((uint8_t)orphan->reason));
        fprintf(stream, "\"codepoint\":%u,", orphan->codepoint);
        fprintf(stream, "\"offset\":%llu,\"byte_offset\":%llu,",
                (unsigned long long)orphan->char_offset,
                (unsigned long long)orphan->byte_offset);
        if (orphan->reason == UBBP_DIAG_MISMATCHED_BRACKET) {
            fprintf(stream, "\"expected_kind\":%u,\"expected_kind_name\":\"%s\"",
                    orphan->expected_kind,
                    ubbp_bracket_name((uint8_t)orphan->expected_kind));
        } else {
            fputs("\"expected_kind\":null", stream);
        }
        fputc('}', stream);
    }
    if (pretty && report->orphans_count != 0) fputc('\n', stream);
    fputs("],", stream);
    if (pretty) fputc('\n', stream);

    fputs("\"controls\":[", stream);
    for (size_t i = 0; i < report->controls_count; i += 1) {
        const ubbp_control_record *control = &report->controls[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"related_id\":%u,\"codepoint\":%u,\"name\":\"%s\",",
                control->id, control->related_id, control->codepoint,
                ubbp_control_name(control->codepoint));
        fprintf(stream, "\"category\":%u,\"role\":\"%s\",", control->category,
                control->role == 1 ? "push" : "pop");
        fprintf(stream, "\"offset\":%llu,\"byte_offset\":%llu,",
                (unsigned long long)control->char_offset,
                (unsigned long long)control->byte_offset);
        fputs("\"direction_before\":", stream);
        write_direction_json(stream, control->direction_before);
        fputs(",\"direction_after\":", stream);
        write_direction_json(stream, control->direction_after);
        fprintf(stream, ",\"stack_depth\":%u}", control->stack_depth);
    }
    if (pretty && report->controls_count != 0) fputc('\n', stream);
    fputs("],", stream);
    if (pretty) fputc('\n', stream);

    fputs("\"text_ranges\":[", stream);
    for (size_t i = 0; i < report->ranges_count; i += 1) {
        const ubbp_range_record *range = &report->ranges[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"direction\":", range->id);
        write_direction_json(stream, range->direction);
        fprintf(stream, ",\"start_offset\":%llu,\"end_offset\":%llu,",
                (unsigned long long)range->start_char,
                (unsigned long long)range->end_char);
        fprintf(stream, "\"start_byte\":%llu,\"end_byte\":%llu,",
                (unsigned long long)range->start_byte,
                (unsigned long long)range->end_byte);
        fprintf(stream, "\"scope_depth\":%u}", range->stack_depth);
    }
    if (pretty && report->ranges_count != 0) fputc('\n', stream);
    fputs("],", stream);
    if (pretty) fputc('\n', stream);

    fputs("\"fsi_resolutions\":[", stream);
    for (size_t i = 0; i < report->resolutions_count; i += 1) {
        const ubbp_resolution_record *resolution = &report->resolutions[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"control_id\":%u,\"strong_codepoint\":%u,",
                resolution->id, resolution->related_id, resolution->codepoint);
        fputs("\"direction\":", stream);
        write_direction_json(stream, resolution->direction);
        fprintf(stream, ",\"offset\":%llu,\"byte_offset\":%llu}",
                (unsigned long long)resolution->char_offset,
                (unsigned long long)resolution->byte_offset);
    }
    if (pretty && report->resolutions_count != 0) fputc('\n', stream);
    fputs("],", stream);
    if (pretty) fputc('\n', stream);

    fputs("\"diagnostics\":[", stream);
    for (size_t i = 0; i < report->diagnostics_count; i += 1) {
        const ubbp_diagnostic_record *diagnostic = &report->diagnostics[i];
        if (i != 0) fputc(',', stream);
        if (pretty) fputc('\n', stream);
        write_indent(stream, pretty, 2);
        fputs("{", stream);
        fprintf(stream, "\"id\":%u,\"code\":\"%s\",", diagnostic->id,
                ubbp_diagnostic_name((uint8_t)diagnostic->code));
        fprintf(stream, "\"codepoint\":%u,\"offset\":%llu,\"byte_offset\":%llu,",
                diagnostic->codepoint,
                (unsigned long long)diagnostic->char_offset,
                (unsigned long long)diagnostic->byte_offset);
        fprintf(stream, "\"message\":\"%s\"}", diagnostic->message);
    }
    if (pretty && report->diagnostics_count != 0) fputc('\n', stream);
    fputs("]}", stream);
    if (pretty) fputc('\n', stream);
    return ferror(stream) ? -1 : 0;
}

char *ubbp_report_canonical_json(const ubbp_report *report,
                                 size_t parser_state_bytes,
                                 const ubbp_error *fatal_error) {
    char *buffer = NULL;
    size_t size = 0;
    FILE *stream = open_memstream(&buffer, &size);
    if (stream == NULL) {
        return NULL;
    }
    if (ubbp_report_write_json(stream, report, parser_state_bytes, fatal_error, 0) != 0) {
        fclose(stream);
        free(buffer);
        return NULL;
    }
    if (fclose(stream) != 0) {
        free(buffer);
        return NULL;
    }
    return buffer;
}
