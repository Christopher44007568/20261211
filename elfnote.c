#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include "elfnote.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#define ELFNOTE_BUF_SIZE 32768

#define EI_CLASS 4
#define EI_DATA 5
#define ELFCLASS32 1
#define ELFCLASS64 2
#define ELFDATA2LSB 1
#define ELFDATA2MSB 2

#define PT_NOTE 4
#define SHT_NOTE 7
#define PN_XNUM 0xffffu
#define SHN_XINDEX 0xffffu

typedef struct {
    FILE *fp;
    int fd;
    int is64;
    int swap; /* file byte order differs from host */
    uint64_t file_size;
    const elfnote_callbacks *cb;
    uint8_t buf[ELFNOTE_BUF_SIZE];
} parser;

typedef struct {
    uint64_t shoff;
    uint64_t phoff;
    uint32_t shentsize;
    uint32_t phentsize;
    uint64_t shnum;
    uint64_t phnum;
} elf_layout;

static void warn(parser *p, const char *msg) {
    if (p->cb->on_warning)
        p->cb->on_warning(p->cb->ctx, msg);
}

static uint16_t rd16(const parser *p, const uint8_t *b) {
    uint16_t v = (uint16_t)(b[0] | (b[1] << 8));
    if (p->swap)
        v = (uint16_t)((v >> 8) | (v << 8));
    return v;
}

static uint32_t rd32(const parser *p, const uint8_t *b) {
    uint32_t v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
                 ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    if (p->swap)
        v = (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) |
            (v << 24);
    return v;
}

static uint64_t rd64(const parser *p, const uint8_t *b) {
    uint64_t lo = rd32(p, b);
    uint64_t hi = rd32(p, b + 4);
    return p->swap ? (lo << 32) | hi : (hi << 32) | lo;
}

/* Read exactly n bytes at file offset off. Returns 0 on success. */
static int read_at(parser *p, uint64_t off, void *dst, size_t n) {
    uint8_t *out = dst;
    while (n > 0) {
        ssize_t got = pread(p->fd, out, n, (off_t)off);
        if (got < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (got == 0)
            return -1;
        out += got;
        off += (uint64_t)got;
        n -= (size_t)got;
    }
    return 0;
}

/*
 * Sequential cursor over a note region: refills the shared buffer in
 * 32 KiB blocks so per-note parsing runs at memory speed.
 */
typedef struct {
    parser *p;
    uint64_t next; /* file offset of the next byte to buffer */
    uint64_t end;  /* end of region (file offset) */
    size_t len;    /* valid bytes in buf */
    size_t pos;    /* consumed bytes in buf */
} cursor;

static size_t cursor_avail(cursor *c) {
    if (c->pos == c->len && c->next < c->end) {
        uint64_t left = c->end - c->next;
        size_t want = left < ELFNOTE_BUF_SIZE ? (size_t)left
                                              : ELFNOTE_BUF_SIZE;
        if (read_at(c->p, c->next, c->p->buf, want) != 0)
            return 0;
        c->next += want;
        c->len = want;
        c->pos = 0;
    }
    return c->len - c->pos;
}

static uint64_t cursor_remaining(const cursor *c) {
    return c->end - (c->next - (c->len - c->pos));
}

static int cursor_read(cursor *c, void *dst, size_t n) {
    uint8_t *out = dst;
    while (n > 0) {
        size_t avail = cursor_avail(c);
        size_t take;
        if (avail == 0)
            return -1;
        take = avail < n ? avail : n;
        memcpy(out, c->p->buf + c->pos, take);
        c->pos += take;
        out += take;
        n -= take;
    }
    return 0;
}

static int cursor_skip(cursor *c, uint64_t n) {
    while (n > 0) {
        size_t avail = cursor_avail(c);
        size_t take;
        if (avail == 0)
            return -1;
        take = avail < n ? avail : (size_t)n;
        c->pos += take;
        n -= take;
    }
    return 0;
}

static int cursor_emit(cursor *c, uint64_t n,
                       int (*emit)(void *, const uint8_t *, size_t)) {
    while (n > 0) {
        size_t avail = cursor_avail(c);
        size_t take;
        if (avail == 0)
            return -1;
        take = avail < n ? avail : (size_t)n;
        if (emit && emit(c->p->cb->ctx, c->p->buf + c->pos, take) != 0)
            return 1;
        c->pos += take;
        n -= take;
    }
    return 0;
}

static uint64_t align4(uint64_t v) { return (v + 3u) & ~(uint64_t)3u; }

/*
 * Parse all notes in the file range [start, start+size).  The range is
 * clamped to the file size by the caller.  Padding is computed relative to
 * the region start, as ELF note writers align name/desc within the
 * containing section or segment; padding bytes are skipped regardless of
 * their content so stray filler cannot desync the walk.
 */
static int parse_note_region(parser *p, uint64_t start, uint64_t size) {
    cursor c;
    uint64_t pos = 0;

    c.p = p;
    c.next = start;
    c.end = start + size;
    c.len = 0;
    c.pos = 0;

    while (cursor_remaining(&c) >= 12) {
        uint8_t hdr[12];
        uint32_t namesz, descsz, type;
        uint64_t name_rel, desc_rel, next_rel, note_off;

        note_off = start + pos;
        if (cursor_read(&c, hdr, sizeof(hdr)) != 0)
            return -1;
        namesz = rd32(p, hdr);
        descsz = rd32(p, hdr + 4);
        type = rd32(p, hdr + 8);

        /* Name follows the header; desc starts at the next 4-byte
         * boundary relative to the region start. */
        name_rel = pos + 12;
        desc_rel = align4(name_rel + namesz);

        if ((uint64_t)namesz > size - name_rel || desc_rel > size) {
            warn(p, "note name extends past end of note region");
            return 0;
        }
        if ((uint64_t)descsz > size - desc_rel) {
            warn(p, "note descriptor extends past end of note region");
            return 0;
        }

        if (p->cb->on_note_begin &&
            p->cb->on_note_begin(p->cb->ctx, note_off, type, namesz,
                                 descsz) != 0)
            return 1;
        {
            int rc = cursor_emit(&c, namesz, p->cb->on_note_name);
            if (rc != 0)
                return rc;
            if (cursor_skip(&c, desc_rel - (name_rel + namesz)) != 0)
                return -1;
            rc = cursor_emit(&c, descsz, p->cb->on_note_desc);
            if (rc != 0)
                return rc;
        }
        if (p->cb->on_note_end && p->cb->on_note_end(p->cb->ctx) != 0)
            return 1;

        next_rel = align4(desc_rel + descsz);
        if (cursor_skip(&c, next_rel - (desc_rel + descsz)) != 0)
            return -1;
        pos = next_rel;
    }
    return 0;
}

/* Read section header `idx` into raw bytes. Returns 1 ok, 0 truncated. */
static int read_shdr(parser *p, const elf_layout *l, uint64_t idx,
                     uint8_t *out) {
    uint64_t off = l->shoff + idx * l->shentsize;
    if (off > p->file_size || l->shentsize > p->file_size - off)
        return 0;
    memset(out, 0, 64);
    return read_at(p, off, out, l->shentsize < 64 ? l->shentsize : 64) == 0;
}

static int parse_elf_header(parser *p, elf_layout *l) {
    uint8_t eh[64];
    uint16_t shnum16, phnum16, shstrndx;

    if (read_at(p, 0, eh, sizeof(eh)) != 0) {
        warn(p, "file too small for an ELF header");
        return -1;
    }
    if (eh[0] != 0x7f || eh[1] != 'E' || eh[2] != 'L' || eh[3] != 'F') {
        warn(p, "not an ELF file");
        return -1;
    }
    if (eh[EI_CLASS] == ELFCLASS64)
        p->is64 = 1;
    else if (eh[EI_CLASS] == ELFCLASS32)
        p->is64 = 0;
    else {
        warn(p, "unknown ELF class");
        return -1;
    }
    {
        uint16_t host = 1;
        int host_le = *(uint8_t *)&host == 1;
        int file_le;
        if (eh[EI_DATA] == ELFDATA2LSB)
            file_le = 1;
        else if (eh[EI_DATA] == ELFDATA2MSB)
            file_le = 0;
        else {
            warn(p, "unknown ELF data encoding");
            return -1;
        }
        p->swap = host_le != file_le;
    }

    if (p->is64) {
        l->phoff = rd64(p, eh + 32);
        l->shoff = rd64(p, eh + 40);
        l->phentsize = rd16(p, eh + 54);
        l->shentsize = rd16(p, eh + 58);
        phnum16 = rd16(p, eh + 56);
        shnum16 = rd16(p, eh + 60);
        shstrndx = rd16(p, eh + 62);
    } else {
        l->phoff = rd32(p, eh + 28);
        l->shoff = rd32(p, eh + 32);
        l->phentsize = rd16(p, eh + 42);
        l->shentsize = rd16(p, eh + 46);
        phnum16 = rd16(p, eh + 44);
        shnum16 = rd16(p, eh + 48);
        shstrndx = rd16(p, eh + 50);
    }
    l->phnum = phnum16;
    l->shnum = shnum16;

    /* Extended numbering: real counts live in section header 0. */
    if ((shnum16 == 0 && l->shoff != 0) || phnum16 == PN_XNUM ||
        shstrndx == SHN_XINDEX) {
        uint8_t sh0[64];
        if (l->shoff != 0 && read_shdr(p, l, 0, sh0)) {
            if (shnum16 == 0)
                l->shnum = p->is64 ? rd64(p, sh0 + 40) : rd32(p, sh0 + 32);
            if (phnum16 == PN_XNUM)
                l->phnum = p->is64 ? rd32(p, sh0 + 44) : rd32(p, sh0 + 28);
        }
    }
    return 0;
}

/* Clamp a [off, off+size) region to the file, warning on conflicts. */
static int clamp_region(parser *p, uint64_t off, uint64_t size,
                        uint64_t *out_size, const char *what) {
    if (off >= p->file_size) {
        if (size != 0)
            warn(p, what);
        return 0;
    }
    if (size > p->file_size - off) {
        warn(p, what);
        size = p->file_size - off;
    }
    *out_size = size;
    return 1;
}

static int walk_segments(parser *p, const elf_layout *l) {
    uint64_t i;
    for (i = 0; i < l->phnum; i++) {
        uint8_t ph[56];
        uint32_t type;
        uint64_t off, filesz, clamped;
        uint64_t addr = l->phoff + i * l->phentsize;

        if (addr > p->file_size || l->phentsize > p->file_size - addr) {
            warn(p, "program header table truncated");
            return 0;
        }
        memset(ph, 0, sizeof(ph));
        if (read_at(p, addr, ph, l->phentsize < 56 ? l->phentsize : 56) != 0)
            return -1;
        if (p->is64) {
            type = rd32(p, ph);
            off = rd64(p, ph + 8);
            filesz = rd64(p, ph + 32);
        } else {
            type = rd32(p, ph);
            off = rd32(p, ph + 4);
            filesz = rd32(p, ph + 16);
        }
        if (type != PT_NOTE || filesz == 0)
            continue;
        if (!clamp_region(p, off, filesz, &clamped,
                          "PT_NOTE segment extends past end of file"))
            continue;
        {
            int rc = parse_note_region(p, off, clamped);
            if (rc != 0)
                return rc;
        }
    }
    return 0;
}

static int walk_sections(parser *p, const elf_layout *l) {
    uint64_t i;
    if (l->shoff == 0)
        return 0;
    for (i = 0; i < l->shnum; i++) {
        uint8_t sh[64];
        uint32_t type;
        uint64_t off, size, clamped;

        if (!read_shdr(p, l, i, sh)) {
            warn(p, "section header table truncated");
            return 0;
        }
        if (p->is64) {
            type = rd32(p, sh + 4);
            off = rd64(p, sh + 24);
            size = rd64(p, sh + 32);
        } else {
            type = rd32(p, sh + 4);
            off = rd32(p, sh + 16);
            size = rd32(p, sh + 20);
        }
        if (type != SHT_NOTE || size == 0)
            continue;
        if (!clamp_region(p, off, size, &clamped,
                          "SHT_NOTE section extends past end of file"))
            continue;
        {
            int rc = parse_note_region(p, off, clamped);
            if (rc != 0)
                return rc;
        }
    }
    return 0;
}

int elfnote_parse_file(FILE *fp, const elfnote_callbacks *cb) {
    parser p;
    elf_layout layout;
    int rc;

    memset(&p, 0, sizeof(p));
    p.fp = fp;
    p.cb = cb;
    p.fd = fileno(fp);
    if (p.fd < 0)
        return -1;
    if (fseeko(fp, 0, SEEK_END) != 0)
        return -1;
    {
        off_t end = ftello(fp);
        if (end < 0)
            return -1;
        p.file_size = (uint64_t)end;
    }

    if (parse_elf_header(&p, &layout) != 0)
        return -1;
    rc = walk_segments(&p, &layout);
    if (rc != 0)
        return rc < 0 ? rc : 0;
    rc = walk_sections(&p, &layout);
    return rc < 0 ? rc : 0;
}
