#include "ubbp.h"
#include "ubbp_report.h"
#include "workload.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct test_run {
    ubbp_parser *parser;
    ubbp_report *report;
    char *canonical;
    ubbp_status status;
} test_run;

static uint32_t xorshift32(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

static size_t append_utf8(uint8_t *buffer, size_t length, uint32_t codepoint) {
    if (codepoint < 0x80) {
        buffer[length] = (uint8_t)codepoint;
        return length + 1;
    }
    if (codepoint < 0x800) {
        buffer[length++] = (uint8_t)(0xC0 | (codepoint >> 6));
        buffer[length++] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return length;
    }
    if (codepoint < 0x10000) {
        buffer[length++] = (uint8_t)(0xE0 | (codepoint >> 12));
        buffer[length++] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
        buffer[length++] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return length;
    }
    buffer[length++] = (uint8_t)(0xF0 | (codepoint >> 18));
    buffer[length++] = (uint8_t)(0x80 | ((codepoint >> 12) & 0x3F));
    buffer[length++] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
    buffer[length++] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return length;
}

static test_run run_parse(const uint8_t *data, size_t length, size_t chunk_size,
                          int random_chunks, uint32_t seed) {
    test_run run;
    memset(&run, 0, sizeof(run));
    run.parser = ubbp_parser_new(NULL);
    run.report = ubbp_report_new();
    assert(run.parser != NULL);
    assert(run.report != NULL);

    ubbp_status status = UBBP_OK;
    size_t offset = 0;
    uint32_t random_state = seed == 0 ? 0x12345678u : seed;
    while (offset < length) {
        size_t chunk = length - offset;
        if (random_chunks) {
            size_t limit = 1 + (xorshift32(&random_state) % 48u);
            if (chunk > limit) chunk = limit;
        } else if (chunk_size != 0 && chunk > chunk_size) {
            chunk = chunk_size;
        }
        status = ubbp_feed(run.parser, data + offset, chunk,
                           ubbp_report_callback, run.report);
        if (status != UBBP_OK) break;
        offset += chunk;
    }
    if (status == UBBP_OK) {
        status = ubbp_finish(run.parser, ubbp_report_callback, run.report);
    }
    run.status = status;
    ubbp_report_set_totals(run.report, ubbp_bytes_received(run.parser),
                           ubbp_code_points(run.parser));
    ubbp_report_sort_pairs(run.report);
    run.canonical = ubbp_report_canonical_json(
        run.report, ubbp_state_bytes(run.parser), ubbp_parser_error(run.parser));
    assert(run.canonical != NULL);
    return run;
}

static void run_free(test_run *run) {
    free(run->canonical);
    ubbp_report_free(run->report);
    ubbp_parser_free(run->parser);
    memset(run, 0, sizeof(*run));
}

static void assert_canonical_matches(const char *label, const uint8_t *data,
                                     size_t length) {
    test_run whole = run_parse(data, length, 0, 0, 0);
    for (size_t chunk = 1; chunk <= length && chunk <= 128; chunk += 1) {
        test_run split = run_parse(data, length, chunk, 0, 0);
        if (strcmp(whole.canonical, split.canonical) != 0) {
            fprintf(stderr, "%s: fixed chunk %zu mismatch\n%s\n---\n%s\n",
                    label, chunk, whole.canonical, split.canonical);
            assert(0);
        }
        run_free(&split);
    }
    static const size_t large_chunks[] = {256, 1024, 4096, 65536};
    for (size_t i = 0; i < sizeof(large_chunks) / sizeof(large_chunks[0]); i += 1) {
        test_run split = run_parse(data, length, large_chunks[i], 0, 0);
        if (strcmp(whole.canonical, split.canonical) != 0) {
            fprintf(stderr, "%s: chunk %zu mismatch\n%s\n---\n%s\n",
                    label, large_chunks[i], whole.canonical, split.canonical);
            assert(0);
        }
        run_free(&split);
    }
    for (uint32_t seed = 1; seed <= 20; seed += 1) {
        test_run random_split = run_parse(data, length, 0, 1, seed * 2654435761u);
        if (strcmp(whole.canonical, random_split.canonical) != 0) {
            fprintf(stderr, "%s: random seed %u mismatch\n%s\n---\n%s\n",
                    label, seed, whole.canonical, random_split.canonical);
            assert(0);
        }
        run_free(&random_split);
    }
    run_free(&whole);
}

static void assert_contains(const char *json, const char *fragment) {
    if (strstr(json, fragment) == NULL) {
        fprintf(stderr, "missing fragment:\n%s\nin JSON:\n%s\n", fragment, json);
        assert(0);
    }
}

static void test_basic_endpoints(void) {
    const char *text = "a(b)c";
    test_run run = run_parse((const uint8_t *)text, strlen(text), 0, 0, 0);
    assert(run.status == UBBP_OK);
    assert(ubbp_report_pair_count(run.report) == 1);
    assert_contains(run.canonical,
                     "\"pairs\":[{\"id\":1,\"kind\":1,\"kind_name\":\"ascii_round\","
                     "\"open\":{\"offset\":1,\"byte_offset\":1},"
                     "\"close\":{\"offset\":3,\"byte_offset\":3}");
    assert_canonical_matches("basic", (const uint8_t *)text, strlen(text));
    run_free(&run);
}

static void test_nested_endpoints(void) {
    const char *text = "([{}])";
    test_run run = run_parse((const uint8_t *)text, strlen(text), 1, 0, 0);
    assert(run.status == UBBP_OK);
    assert(ubbp_report_pair_count(run.report) == 3);
    const char *first = strstr(run.canonical, "\"kind\":1");
    assert(first != NULL);
    assert_contains(first, "\"open\":{\"offset\":0,\"byte_offset\":0}");
    assert_contains(first, "\"close\":{\"offset\":5,\"byte_offset\":5}");
    assert_contains(run.canonical,
                     "\"kind\":2,\"kind_name\":\"ascii_square\"");
    assert_contains(run.canonical,
                     "\"kind\":3,\"kind_name\":\"ascii_curly\"");
    assert_canonical_matches("nested", (const uint8_t *)text, strlen(text));
    run_free(&run);
}

static void test_unicode_bracket_table(void) {
    static const struct {
        uint32_t opening;
        uint32_t closing;
        uint32_t kind;
    } pairs[] = {
        {0x0028, 0x0029, 1}, {0x005B, 0x005D, 2}, {0x007B, 0x007D, 3},
        {0xFF08, 0xFF09, 4}, {0xFF3B, 0xFF3D, 5}, {0xFF5B, 0xFF5D, 6},
        {0xFF5F, 0xFF60, 7}, {0x3010, 0x3011, 8}, {0x3014, 0x3015, 9},
        {0x3016, 0x3017, 10}, {0x3018, 0x3019, 11}, {0x301A, 0x301B, 12},
        {0x300C, 0x300D, 13}, {0x300E, 0x300F, 14}, {0xFE41, 0xFE42, 15},
        {0xFE43, 0xFE44, 16}, {0x3008, 0x3009, 17}, {0x300A, 0x300B, 18},
        {0x27E8, 0x27E9, 19}, {0x27EA, 0x27EB, 20}, {0x27E6, 0x27E7, 21},
        {0x27EC, 0x27ED, 22}, {0x27EE, 0x27EF, 23}, {0x2983, 0x2984, 24},
        {0x2985, 0x2986, 25}, {0x2987, 0x2988, 26}, {0x2989, 0x298A, 27},
        {0x29FC, 0x29FD, 28}, {0xFE59, 0xFE5A, 29}, {0xFE5B, 0xFE5C, 30},
        {0xFE5D, 0xFE5E, 31}, {0x00AB, 0x00BB, 32}, {0x2039, 0x203A, 33},
    };

    uint8_t buffer[4096];
    size_t length = 0;
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i += 1) {
        length = append_utf8(buffer, length, pairs[i].opening);
        length = append_utf8(buffer, length, pairs[i].closing);
        if (i + 1 < sizeof(pairs) / sizeof(pairs[0])) {
            buffer[length++] = ' ';
        }
    }

    test_run run = run_parse(buffer, length, 1, 0, 0);
    assert(run.status == UBBP_OK);
    assert(ubbp_report_pair_count(run.report) == sizeof(pairs) / sizeof(pairs[0]));
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i += 1) {
        char fragment[128];
        snprintf(fragment, sizeof(fragment), "\"kind\":%u,\"kind_name\":\"%s\"",
                 pairs[i].kind, ubbp_bracket_name((uint8_t)pairs[i].kind));
        assert_contains(run.canonical, fragment);
    }
    assert_canonical_matches("unicode-brackets", buffer, length);
    run_free(&run);
}

static void test_orphans_and_mismatch(void) {
    const char *text = "(]";
    test_run run = run_parse((const uint8_t *)text, strlen(text), 1, 0, 0);
    assert(run.status == UBBP_OK);
    assert(ubbp_report_pair_count(run.report) == 0);
    assert(ubbp_report_diagnostic_count(run.report) == 2);
    assert_contains(run.canonical, "\"reason\":\"mismatched_bracket\"");
    assert_contains(run.canonical, "\"expected_kind\":1,\"expected_kind_name\":\"ascii_round\"");
    assert_contains(run.canonical, "\"role\":\"open\"");
    assert_contains(run.canonical, "\"reason\":\"unclosed_bracket\"");
    assert_canonical_matches("orphans", (const uint8_t *)text, strlen(text));
    run_free(&run);

    const char *only_close = ")";
    test_run close_run = run_parse((const uint8_t *)only_close, 1, 1, 0, 0);
    assert(ubbp_report_pair_count(close_run.report) == 0);
    assert(ubbp_report_diagnostic_count(close_run.report) == 1);
    assert_contains(close_run.canonical, "unmatched_closing_bracket");
    run_free(&close_run);
}

static void test_bidi_stack_restore(void) {
    const uint8_t text[] = "a\xe2\x80\xae" "abc" "\xe2\x80\xac" "def";
    size_t length = strlen((const char *)text);
    test_run run = run_parse(text, length, 1, 0, 0);
    assert(run.status == UBBP_OK);
    assert_contains(run.canonical, "\"name\":\"RLO\"");
    assert_contains(run.canonical,
                     "\"offset\":1,\"byte_offset\":1,"
                     "\"direction_before\":\"ltr\",\"direction_after\":\"rtl\"");
    assert_contains(run.canonical, "\"name\":\"PDF\"");
    assert_contains(run.canonical,
                     "\"offset\":5,\"byte_offset\":7,"
                     "\"direction_before\":\"rtl\",\"direction_after\":\"ltr\"");
    assert_contains(run.canonical,
                     "\"direction\":\"rtl\",\"start_offset\":2,\"end_offset\":5,"
                     "\"start_byte\":4,\"end_byte\":7");
    assert_contains(run.canonical,
                     "\"direction\":\"ltr\",\"start_offset\":6,\"end_offset\":9,"
                     "\"start_byte\":10,\"end_byte\":13");
    assert_canonical_matches("bidi-restore", text, length);
    run_free(&run);

    const uint8_t orphan_pdf[] = "\xe2\x80\xac";
    test_run orphan = run_parse(orphan_pdf, sizeof(orphan_pdf) - 1, 1, 0, 0);
    assert(ubbp_report_diagnostic_count(orphan.report) == 1);
    assert_contains(orphan.canonical, "unmatched_pdf");
    assert_contains(orphan.canonical,
                     "\"direction_before\":\"ltr\",\"direction_after\":\"ltr\"");
    run_free(&orphan);
}

static void test_fsi_first_strong(void) {
    const uint8_t text[] = "\xe2\x81\xa8\xd7\xa9\xe2\x81\xa9";
    size_t length = sizeof(text) - 1;
    test_run run = run_parse(text, length, 1, 0, 0);
    assert(run.status == UBBP_OK);
    assert_contains(run.canonical,
                     "\"fsi_resolutions\":[{\"id\":1,\"control_id\":1,"
                     "\"strong_codepoint\":1513,\"direction\":\"rtl\"");
    assert_contains(run.canonical,
                     "\"direction\":\"rtl\",\"start_offset\":1,\"end_offset\":2");
    assert_canonical_matches("fsi", text, length);
    run_free(&run);
}

static void test_utf8_truncation_and_invalid(void) {
    const char *text = "\xe4\xb8\xad\xe6\x96\x87";
    size_t full_length = strlen(text);
    for (size_t cut = 0; cut <= full_length; cut += 1) {
        test_run whole = run_parse((const uint8_t *)text, cut, 0, 0, 0);
        test_run byte_split = run_parse((const uint8_t *)text, cut, 1, 0, 0);
        test_run random_split = run_parse((const uint8_t *)text, cut, 0, 1, 99);
        assert(strcmp(whole.canonical, byte_split.canonical) == 0);
        assert(strcmp(whole.canonical, random_split.canonical) == 0);
        if (cut == full_length - 1) {
            assert(whole.status == UBBP_E_TRUNCATED_UTF8);
            const ubbp_error *error = ubbp_parser_error(whole.parser);
            assert(error->byte_offset == 3);
            assert(error->char_offset == 1);
            assert(whole.status == byte_split.status);
            assert(whole.status == random_split.status);
        }
        run_free(&whole);
        run_free(&byte_split);
        run_free(&random_split);
    }

    const uint8_t invalid[] = {0xFF, 'a'};
    test_run bad = run_parse(invalid, sizeof(invalid), 1, 0, 0);
    assert(bad.status == UBBP_E_INVALID_UTF8);
    assert(ubbp_parser_error(bad.parser)->byte_offset == 0);
    run_free(&bad);

    const uint8_t split_invalid[] = {0xC0, 0x41};
    test_run split_bad = run_parse(split_invalid, sizeof(split_invalid), 1, 0, 0);
    assert(split_bad.status == UBBP_E_INVALID_UTF8);
    assert(ubbp_parser_error(split_bad.parser)->byte_offset == 0);
    run_free(&split_bad);
}

static void test_random_property_cases(void) {
    static const uint32_t bracket_codepoints[] = {
        0x0028, 0x0029, 0x005B, 0x005D, 0x007B, 0x007D,
        0xFF08, 0xFF09, 0x3010, 0x3011, 0x300C, 0x300D,
        0x27E8, 0x27E9, 0x00AB, 0x00BB,
    };
    static const uint32_t controls[] = {
        0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
        0x2066, 0x2067, 0x2068, 0x2069,
    };
    static const uint32_t text_characters[] = {
        'a', 'z', '0', ' ', 0x4E2D, 0x6587, 0x0627, 0x05D0,
    };

    uint32_t seed = 0xC0FFEEu;
    for (uint32_t case_index = 0; case_index < 300; case_index += 1) {
        uint8_t buffer[4096];
        size_t length = 0;
        uint32_t code_points = 20 + xorshift32(&seed) % 220;
        for (uint32_t i = 0; i < code_points && length < sizeof(buffer) - 8; i += 1) {
            uint32_t choice = xorshift32(&seed) % 100;
            uint32_t codepoint;
            if (choice < 38) {
                codepoint = bracket_codepoints[xorshift32(&seed) %
                                              sizeof(bracket_codepoints) / 4];
            } else if (choice < 53) {
                codepoint = controls[xorshift32(&seed) % sizeof(controls) / 4];
            } else {
                codepoint = text_characters[xorshift32(&seed) %
                                           sizeof(text_characters) / 4];
            }
            length = append_utf8(buffer, length, codepoint);
        }
        assert_canonical_matches("random-property", buffer, length);
    }
}

static int count_events(void *user_data, const ubbp_event *event) {
    uint64_t *count = (uint64_t *)user_data;
    (void)event;
    *count += 1;
    return 0;
}

static void test_state_and_deep_nesting(void) {
    uint8_t block[UBBP_WORKLOAD_BLOCK_BYTES];
    ubbp_build_workload_block(block, sizeof(block));
    ubbp_parser *parser = ubbp_parser_new(NULL);
    uint64_t events = 0;
    for (uint32_t i = 0; i < 128; i += 1) {
        ubbp_status status = ubbp_feed(parser, block, sizeof(block),
                                        count_events, &events);
        assert(status == UBBP_OK);
    }
    assert(ubbp_finish(parser, count_events, &events) == UBBP_OK);
    assert(ubbp_state_bytes(parser) < 65536u);
    ubbp_parser_free(parser);

    enum { DEPTH = 5000 };
    uint8_t *deep = malloc((size_t)DEPTH * 2 + (size_t)DEPTH * 2 + 1);
    assert(deep != NULL);
    size_t length = 0;
    for (int i = 0; i < DEPTH; i += 1) deep[length++] = '(';
    for (int i = 0; i < DEPTH; i += 1) deep[length++] = ')';
    test_run deep_run = run_parse(deep, length, 1, 0, 0);
    assert(deep_run.status == UBBP_OK);
    assert(ubbp_report_pair_count(deep_run.report) == (size_t)DEPTH);
    run_free(&deep_run);
    free(deep);
}

int main(void) {
    test_basic_endpoints();
    test_nested_endpoints();
    test_unicode_bracket_table();
    test_orphans_and_mismatch();
    test_bidi_stack_restore();
    test_fsi_first_strong();
    test_utf8_truncation_and_invalid();
    test_random_property_cases();
    test_state_and_deep_nesting();
    puts("all ubbp C tests passed");
    return 0;
}
