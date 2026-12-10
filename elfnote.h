#ifndef ELFNOTE_H
#define ELFNOTE_H

#include <stdint.h>
#include <stdio.h>

/*
 * Streaming ELF note parser.
 *
 * Parses SHT_NOTE sections and PT_NOTE segments of ELF32/ELF64 files in
 * either byte order without loading the whole file into memory.  Note
 * payloads (name/desc) are delivered to the caller in bounded-size chunks,
 * so temporary memory stays small regardless of note sizes.
 */

typedef struct elfnote_callbacks {
    void *ctx;

    /*
     * Called once per note after its 12-byte header has been fully read.
     * `offset` is the file offset of the note header (namesz field).
     * Return non-zero to abort parsing.
     */
    int (*on_note_begin)(void *ctx, uint64_t offset, uint32_t type,
                         uint32_t namesz, uint32_t descsz);

    /* Chunks of the note name; concatenation yields the full raw name. */
    int (*on_note_name)(void *ctx, const uint8_t *data, size_t len);

    /* Chunks of the note descriptor; concatenation yields the full desc. */
    int (*on_note_desc)(void *ctx, const uint8_t *data, size_t len);

    /* Called after the final desc chunk of the current note. */
    int (*on_note_end)(void *ctx);

    /* Non-fatal diagnostics (truncated tables, size conflicts, ...). */
    void (*on_warning)(void *ctx, const char *message);
} elfnote_callbacks;

/* Returns 0 on success, negative on fatal error (bad ELF, I/O failure). */
int elfnote_parse_file(FILE *fp, const elfnote_callbacks *cb);

#endif
