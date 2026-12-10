#include "ubbp.h"
#include "ubbp_report.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(FILE *stream) {
    fputs("Usage: ubbp parse [options]\n", stream);
    fputs("  --file PATH       Read from PATH instead of stdin (use - for stdin)\n", stream);
    fputs("  --chunk-size N   Feed in N-byte chunks; suffixes K, M, G are accepted (default 65536)\n",
          stream);
    fputs("  --pretty          Print indented JSON\n", stream);
    fputs("  -h, --help       Show this help\n", stream);
}

static int parse_size(const char *text, size_t *value) {
    if (text == NULL || value == NULL || *text == '\0') {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(text, &end, 10);
    if (errno != 0 || end == text) {
        return -1;
    }
    unsigned long long multiplier = 1;
    if (*end != '\0') {
        if (strcmp(end, "K") == 0 || strcmp(end, "k") == 0) {
            multiplier = 1024ULL;
        } else if (strcmp(end, "M") == 0 || strcmp(end, "m") == 0) {
            multiplier = 1024ULL * 1024ULL;
        } else if (strcmp(end, "G") == 0 || strcmp(end, "g") == 0) {
            multiplier = 1024ULL * 1024ULL * 1024ULL;
        } else {
            return -1;
        }
    }
    *value = (size_t)(parsed * multiplier);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    size_t chunk_size = 65536;
    int pretty = 0;
    int first_argument = 1;

    if (argc > 1 && strcmp(argv[1], "parse") == 0) {
        first_argument = 2;
    }

    for (int index = first_argument; index < argc; index += 1) {
        const char *argument = argv[index];
        if (strcmp(argument, "-h") == 0 || strcmp(argument, "--help") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(argument, "--pretty") == 0) {
            pretty = 1;
        } else if (strcmp(argument, "--file") == 0) {
            if (index + 1 >= argc) {
                fprintf(stderr, "ubbp: --file requires a path\n");
                return 1;
            }
            path = argv[++index];
        } else if (strncmp(argument, "--file=", 7) == 0) {
            path = argument + 7;
        } else if (strcmp(argument, "--chunk-size") == 0) {
            if (index + 1 >= argc || parse_size(argv[++index], &chunk_size) != 0) {
                fprintf(stderr, "ubbp: invalid --chunk-size\n");
                return 1;
            }
            if (chunk_size == 0) {
                fprintf(stderr, "ubbp: --chunk-size must be positive\n");
                return 1;
            }
        } else if (strncmp(argument, "--chunk-size=", 13) == 0) {
            if (parse_size(argument + 13, &chunk_size) != 0 || chunk_size == 0) {
                fprintf(stderr, "ubbp: invalid --chunk-size\n");
                return 1;
            }
        } else {
            fprintf(stderr, "ubbp: unknown argument: %s\n", argument);
            print_usage(stderr);
            return 1;
        }
    }

    FILE *input = stdin;
    int close_input = 0;
    if (path != NULL && strcmp(path, "-") != 0) {
        input = fopen(path, "rb");
        if (input == NULL) {
            fprintf(stderr, "ubbp: cannot open %s: %s\n", path, strerror(errno));
            return 1;
        }
        close_input = 1;
    }

    uint8_t *buffer = malloc(chunk_size);
    ubbp_report *report = ubbp_report_new();
    ubbp_parser *parser = ubbp_parser_new(NULL);
    if (buffer == NULL || report == NULL || parser == NULL) {
        fprintf(stderr, "ubbp: out of memory\n");
        free(buffer);
        ubbp_report_free(report);
        ubbp_parser_free(parser);
        if (close_input) fclose(input);
        return 1;
    }

    ubbp_status status = UBBP_OK;
    size_t read_count;
    uint64_t input_byte_count = 0;
    while ((read_count = fread(buffer, 1, chunk_size, input)) > 0) {
        input_byte_count += read_count;
        if (status == UBBP_OK) {
            status = ubbp_feed(parser, buffer, read_count, ubbp_report_callback, report);
        }
    }
    if (ferror(input)) {
        fprintf(stderr, "ubbp: read failed: %s\n", strerror(errno));
        status = UBBP_E_INVALID_ARGUMENT;
    }
    if (status == UBBP_OK) {
        status = ubbp_finish(parser, ubbp_report_callback, report);
    }

    ubbp_report_set_totals(report, input_byte_count,
                           ubbp_code_points(parser));
    ubbp_report_sort_pairs(report);
    int json_status = ubbp_report_write_json(stdout, report,
                                             ubbp_state_bytes(parser),
                                             ubbp_parser_error(parser), pretty);
    if (json_status != 0) {
        fprintf(stderr, "ubbp: failed to write report\n");
        status = UBBP_E_NO_MEMORY;
    }

    int exit_code = 0;
    if (status != UBBP_OK || ubbp_report_diagnostic_count(report) != 0) {
        exit_code = 2;
    }

    free(buffer);
    ubbp_report_free(report);
    ubbp_parser_free(parser);
    if (close_input) {
        fclose(input);
    }
    return exit_code;
}
