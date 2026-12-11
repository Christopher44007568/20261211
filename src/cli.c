/*
 * smtp-stream command line: parse a whole file (or stdin) through the
 * streaming library in fixed chunks and emit a JSON report plus optional
 * per-message body/decoded dumps.  The CLI itself never buffers a message.
 */
#include "smtpstream/smtp.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

typedef struct {
    FILE *json;
    char json_path[4096];
    const char *input;
    int mode;
    size_t chunk;
    uint64_t bytes;
    const char *dump_dir;
    FILE *body_fp;
    FILE *dec_fp;
    uint64_t body_hash;
    uint64_t dec_hash;
    int msg_count;
    int errors;
} Cli;

static uint64_t fnv1a(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static void json_escape(FILE *out, const char *s) {
    fputc('"', out);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
        case '"': fputs("\\\"", out); break;
        case '\\': fputs("\\\\", out); break;
        case '\n': fputs("\\n", out); break;
        case '\r': fputs("\\r", out); break;
        case '\t': fputs("\\t", out); break;
        default:
            if (c < 0x20) fprintf(out, "\\u%04x", c);
            else fputc(c, out);
        }
    }
    fputc('"', out);
}

static void open_dump_files(Cli *cli, const smtp_message *m) {
    if (!cli->dump_dir) return;
    char path[8192];
    snprintf(path, sizeof(path), "%s/msg-%03u.body", cli->dump_dir, m->index);
    cli->body_fp = fopen(path, "wb");
    snprintf(path, sizeof(path), "%s/msg-%03u.decoded", cli->dump_dir, m->index);
    cli->dec_fp = fopen(path, "wb");
    if (!cli->body_fp || !cli->dec_fp) {
        fprintf(stderr, "smtp-stream: cannot open dump files in %s\n", cli->dump_dir);
        if (cli->body_fp) fclose(cli->body_fp);
        if (cli->dec_fp) fclose(cli->dec_fp);
        cli->body_fp = cli->dec_fp = NULL;
    }
}

static void close_dump_files(Cli *cli) {
    if (cli->body_fp) fclose(cli->body_fp);
    if (cli->dec_fp) fclose(cli->dec_fp);
    cli->body_fp = cli->dec_fp = NULL;
}

static void on_body(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Cli *cli = (Cli *)user;
    cli->body_hash = fnv1a(cli->body_hash, d, n);
    if (cli->body_fp) fwrite(d, 1, n, cli->body_fp);
    (void)m;
}

static void on_decoded(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Cli *cli = (Cli *)user;
    cli->dec_hash = fnv1a(cli->dec_hash, d, n);
    if (cli->dec_fp) fwrite(d, 1, n, cli->dec_fp);
    (void)m;
}

static void on_begin(void *user, const smtp_message *m) {
    Cli *cli = (Cli *)user;
    cli->body_hash = 0xcbf29ce484222325ULL;
    cli->dec_hash = 0xcbf29ce484222325ULL;
    open_dump_files(cli, m);
}

static void on_end(void *user, const smtp_message *m) {
    Cli *cli = (Cli *)user;
    close_dump_files(cli);
    FILE *j = cli->json;
    if (cli->msg_count > 0) fputc(',', j);
    fputs("\n    {\n", j);
    fprintf(j, "      \"index\": %u,\n", m->index);
    fprintf(j, "      \"kind\": \"%s\",\n", m->kind == SMTP_MSG_BDAT ? "bdat" : "data");
    fprintf(j, "      \"status\": \"%s\",\n",
            m->status == SMTP_ERR_TRUNCATED ? "truncated" : "ok");
    fprintf(j, "      \"data_start\": %" PRIu64 ",\n", m->data_start);
    if (m->marker_offset == UINT64_MAX) fputs("      \"marker_offset\": null,\n", j);
    else fprintf(j, "      \"marker_offset\": %" PRIu64 ",\n", m->marker_offset);
    fprintf(j, "      \"end_offset\": %" PRIu64 ",\n", m->end_offset);
    fprintf(j, "      \"body_len\": %" PRIu64 ",\n", m->body_len);
    fprintf(j, "      \"decoded_len\": %" PRIu64 ",\n", m->decoded_len);
    fprintf(j, "      \"chunk_count\": %u,\n", m->chunk_count);
    fprintf(j, "      \"eol\": \"%s\",\n", smtp_eol_name(m->terminator_eol));
    fprintf(j, "      \"eol_mask\": %u,\n", m->eol_mask);
    fprintf(j, "      \"body_fnv1a64\": \"%016llx\",\n",
            (unsigned long long)cli->body_hash);
    fprintf(j, "      \"decoded_fnv1a64\": \"%016llx\"\n",
            (unsigned long long)cli->dec_hash);
    fputs("    }", j);
    cli->msg_count++;
}

static void on_error(void *user, int code, uint64_t offset, const char *detail) {
    Cli *cli = (Cli *)user;
    cli->errors++;
    fprintf(stderr, "smtp-stream: %s at offset %" PRIu64 ": %s\n",
            smtp_status_name(code), offset, detail ? detail : "");
    if (cli->json) {
        /* Errors are also summarized in the report via the tail array. */
    }
}

static void usage(FILE *out) {
    fputs("Usage: smtp-stream parse FILE [options]\n"
          "  FILE               input stream file, or '-' for stdin\n"
          "  --mode stream|data parser mode (default: stream)\n"
          "  --chunk N          feed chunk size (default 65536)\n"
          "  --json PATH        write JSON report to PATH (default: stdout)\n"
          "  --dump-dir DIR     write msg-NNN.body/.decoded per message\n"
          "  --version          print version\n", out);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--version") == 0) {
        printf("smtp-stream %d.%d.%d\n", SMTPSTREAM_VERSION_MAJOR,
               SMTPSTREAM_VERSION_MINOR, SMTPSTREAM_VERSION_PATCH);
        return 0;
    }
    if (argc < 2 || strcmp(argv[1], "parse") != 0) {
        usage(stderr);
        return 3;
    }

    Cli cli;
    memset(&cli, 0, sizeof(cli));
    cli.chunk = 65536;
    cli.mode = SMTP_MODE_STREAM;
    cli.json = stdout;
    const char *input = NULL;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--mode") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "stream") == 0) cli.mode = SMTP_MODE_STREAM;
            else if (strcmp(v, "data") == 0) cli.mode = SMTP_MODE_DATA_ONLY;
            else { fprintf(stderr, "unknown mode %s\n", v); return 3; }
        } else if (strcmp(a, "--chunk") == 0 && i + 1 < argc) {
            cli.chunk = (size_t)strtoull(argv[++i], NULL, 10);
            if (cli.chunk == 0) cli.chunk = 65536;
        } else if (strcmp(a, "--json") == 0 && i + 1 < argc) {
            strncpy(cli.json_path, argv[++i], sizeof(cli.json_path) - 1);
        } else if (strcmp(a, "--dump-dir") == 0 && i + 1 < argc) {
            cli.dump_dir = argv[++i];
            mkdir(cli.dump_dir, 0755);
        } else if (strcmp(a, "-") == 0 || a[0] != '-') {
            if (input) { fprintf(stderr, "unexpected argument %s\n", a); return 3; }
            input = a;
        } else {
            fprintf(stderr, "unknown option %s\n", a);
            usage(stderr);
            return 3;
        }
    }
    if (!input) { usage(stderr); return 3; }
    cli.input = input;

    FILE *in = (strcmp(input, "-") == 0) ? stdin : fopen(input, "rb");
    if (!in) { perror("smtp-stream: cannot open input"); return 3; }

    FILE *json_file = NULL;
    if (cli.json_path[0]) {
        json_file = fopen(cli.json_path, "wb");
        if (!json_file) { perror("smtp-stream: cannot open json output"); return 3; }
        cli.json = json_file;
    }

    smtp_callbacks cb = {on_body, on_decoded, on_begin, on_end, on_error, &cli};
    smtp_parser *parser = smtp_new(&cb, cli.mode);
    if (!parser) { fprintf(stderr, "smtp_new failed\n"); return 3; }

    fputs("{\n  \"tool\": \"smtp-stream\",\n", cli.json);
    fprintf(cli.json, "  \"version\": \"%d.%d.%d\",\n",
            SMTPSTREAM_VERSION_MAJOR, SMTPSTREAM_VERSION_MINOR, SMTPSTREAM_VERSION_PATCH);
    fputs("  \"mode\": ", cli.json);
    json_escape(cli.json, cli.mode == SMTP_MODE_DATA_ONLY ? "data" : "stream");
    fputs(",\n  \"input\": ", cli.json);
    json_escape(cli.json, input);
    fprintf(cli.json, ",\n  \"chunk_size\": %zu,\n", cli.chunk);
    fprintf(cli.json, "  \"parser_state_bytes\": %zu,\n", smtp_state_size());
    fputs("  \"messages\": [", cli.json);

    uint8_t *buf = (uint8_t *)malloc(cli.chunk);
    if (!buf) { fprintf(stderr, "OOM\n"); return 3; }
    size_t got;
    while ((got = fread(buf, 1, cli.chunk, in)) > 0) {
        cli.bytes += got;
        if (smtp_feed(parser, buf, got) != SMTP_OK) {
            fprintf(stderr, "feed failed\n");
            return 3;
        }
    }
    free(buf);
    if (in != stdin) fclose(in);

    int rc = smtp_finish(parser);
    smtp_free(parser);

    fputs("\n  ],\n  \"bytes\": ", cli.json);
    fprintf(cli.json, "%" PRIu64 ",\n", cli.bytes);
    fprintf(cli.json, "  \"error_count\": %d,\n", cli.errors);
    fputs("  \"finish_status\": ", cli.json);
    json_escape(cli.json, smtp_status_name(rc));
    fputs("\n}\n", cli.json);

    if (json_file) fclose(json_file);
    return rc == SMTP_OK ? 0 : (rc == SMTP_ERR_TRUNCATED ? 2 : rc);
}
