#include "elfnote.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int count_only;
    uint64_t notes;
    uint64_t desc_bytes;
} dump_ctx;

static void print_hex(const uint8_t *data, size_t len) {
    static const char hexdig[] = "0123456789abcdef";
    char line[4096];
    size_t i, o = 0;
    for (i = 0; i < len; i++) {
        line[o++] = hexdig[data[i] >> 4];
        line[o++] = hexdig[data[i] & 0xf];
        if (o + 2 >= sizeof(line)) {
            fwrite(line, 1, o, stdout);
            o = 0;
        }
    }
    if (o)
        fwrite(line, 1, o, stdout);
}

static int on_begin(void *vctx, uint64_t offset, uint32_t type,
                    uint32_t namesz, uint32_t descsz) {
    dump_ctx *ctx = vctx;
    ctx->notes++;
    ctx->desc_bytes += descsz;
    if (!ctx->count_only)
        printf("note offset=%llu type=%u namesz=%u descsz=%u\n",
               (unsigned long long)offset, type, namesz, descsz);
    return 0;
}

static int emit_field(void *vctx, const uint8_t *data, size_t len,
                      const char *tag) {
    dump_ctx *ctx = vctx;
    if (!ctx->count_only) {
        fputs(tag, stdout);
        print_hex(data, len);
        fputc('\n', stdout);
    }
    return 0;
}

static int on_name(void *ctx, const uint8_t *data, size_t len) {
    return emit_field(ctx, data, len, "name ");
}

static int on_desc(void *ctx, const uint8_t *data, size_t len) {
    return emit_field(ctx, data, len, "desc ");
}

static int on_end(void *vctx) {
    dump_ctx *ctx = vctx;
    if (!ctx->count_only)
        fputs("end\n", stdout);
    return 0;
}

static void on_warning(void *vctx, const char *msg) {
    (void)vctx;
    fprintf(stderr, "warning: %s\n", msg);
}

int main(int argc, char **argv) {
    dump_ctx ctx;
    elfnote_callbacks cb;
    const char *path = NULL;
    FILE *fp;
    int i, rc;

    memset(&ctx, 0, sizeof(ctx));
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--count") == 0)
            ctx.count_only = 1;
        else
            path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: %s [--count] <elf-file>\n", argv[0]);
        return 2;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 2;
    }

    cb.ctx = &ctx;
    cb.on_note_begin = on_begin;
    cb.on_note_name = on_name;
    cb.on_note_desc = on_desc;
    cb.on_note_end = on_end;
    cb.on_warning = on_warning;

    rc = elfnote_parse_file(fp, &cb);
    fclose(fp);
    if (rc != 0) {
        fprintf(stderr, "error: failed to parse %s\n", path);
        return 1;
    }
    if (ctx.count_only)
        printf("notes=%llu desc_bytes=%llu\n",
               (unsigned long long)ctx.notes,
               (unsigned long long)ctx.desc_bytes);
    return 0;
}
