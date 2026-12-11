/*
 * smtpstream C unit tests: hand-computed golden cases, exhaustive split
 * equivalence for small fixtures, bytewise/fixed-chunk equivalence for
 * larger ones, and multi-connection isolation.  Built normally and with
 * ASan/UBSan by the Makefile.
 */
#include "smtpstream/smtp.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned g_checks = 0;
static unsigned g_failures = 0;

static void check_fail(const char *file, int line, const char *fmt, ...) {
    g_failures++;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL %s:%d: ", file, line);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) check_fail(__FILE__, __LINE__, __VA_ARGS__);              \
    } while (0)

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} DynBuf;

static void db_append(DynBuf *b, const uint8_t *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        while (cap < b->len + n) cap *= 2;
        uint8_t *np = (uint8_t *)realloc(b->data, cap);
        if (!np) { fprintf(stderr, "OOM\n"); exit(2); }
        b->data = np;
        b->cap = cap;
    }
    memcpy(b->data + b->len, p, n);
    b->len += n;
}

typedef struct {
    uint32_t index;
    int kind;
    int status;
    uint64_t data_start, marker_offset, end_offset;
    uint64_t body_len, decoded_len;
    uint32_t chunk_count;
    int terminator_eol;
    unsigned eol_mask;
    DynBuf body, decoded;
} Rec;

typedef struct {
    Rec recs[64];
    size_t nrec;
    struct { int code; uint64_t offset; } errs[64];
    size_t nerr;
    int begin_calls, end_calls;
} Collector;

static void c_body(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Collector *c = (Collector *)user;
    Rec *r = &c->recs[m->index];
    db_append(&r->body, d, n);
}
static void c_decoded(void *user, const smtp_message *m, const uint8_t *d, size_t n) {
    Collector *c = (Collector *)user;
    Rec *r = &c->recs[m->index];
    db_append(&r->decoded, d, n);
}
static void c_begin(void *user, const smtp_message *m) {
    Collector *c = (Collector *)user;
    CHECK(m->index < 64, "too many messages");
    if (m->index >= 64) return;
    Rec *r = &c->recs[m->index];
    memset(r, 0, sizeof(*r));
    r->index = m->index;
    r->marker_offset = UINT64_MAX;
    if (m->index + 1 > c->nrec) c->nrec = m->index + 1;
    c->begin_calls++;
}
static void c_end(void *user, const smtp_message *m) {
    Collector *c = (Collector *)user;
    if (m->index >= 64) return;
    Rec *r = &c->recs[m->index];
    r->kind = m->kind;
    r->status = m->status;
    r->data_start = m->data_start;
    r->marker_offset = m->marker_offset;
    r->end_offset = m->end_offset;
    r->body_len = m->body_len;
    r->decoded_len = m->decoded_len;
    r->chunk_count = m->chunk_count;
    r->terminator_eol = m->terminator_eol;
    r->eol_mask = m->eol_mask;
    c->end_calls++;
}
static void c_error(void *user, int code, uint64_t offset, const char *detail) {
    Collector *c = (Collector *)user;
    (void)detail;
    if (c->nerr < 64) {
        c->errs[c->nerr].code = code;
        c->errs[c->nerr].offset = offset;
        c->nerr++;
    }
}

static const smtp_callbacks CB = {c_body, c_decoded, c_begin, c_end, c_error, NULL};

static void collector_free(Collector *c) {
    for (size_t i = 0; i < c->nrec; i++) {
        free(c->recs[i].body.data);
        free(c->recs[i].decoded.data);
    }
    memset(c, 0, sizeof(*c));
}

/* Feed `data` with explicit chunk lengths (NULL => one chunk) and finish. */
static int run_plan(const uint8_t *data, size_t n, const size_t *chunks,
                    size_t nchunks, int mode, Collector *out) {
    smtp_callbacks cb = CB;
    cb.user = out;
    smtp_parser *p = smtp_new(&cb, mode);
    CHECK(p != NULL, "smtp_new returned NULL");
    if (!p) return SMTP_ERR_USAGE;
    if (!chunks) {
        smtp_feed(p, data, n);
    } else {
        size_t pos = 0;
        for (size_t k = 0; k < nchunks; k++) {
            size_t cn = chunks[k];
            if (pos + cn > n) { CHECK(0, "chunk plan overruns"); break; }
            smtp_feed(p, data + pos, cn);
            pos += cn;
        }
        if (pos != n) smtp_feed(p, data + pos, n - pos);
    }
    int rc = smtp_finish(p);
    smtp_free(p);
    return rc;
}

static int run_one(const char *s, int mode, Collector *out) {
    return run_plan((const uint8_t *)s, strlen(s), NULL, 0, mode, out);
}

static void check_bytes(const char *what, const DynBuf *got, const char *want) {
    size_t wl = strlen(want);
    CHECK(got->len == wl && (wl == 0 || memcmp(got->data, want, wl) == 0),
          "%s mismatch: got len=%zu want len=%zu", what, got->len, wl);
    if (got->len != wl || memcmp(got->data, want, wl) != 0) {
        fprintf(stderr, "  got:  ");
        for (size_t i = 0; i < got->len && i < 120; i++)
            fputc(got->data[i] >= 32 && got->data[i] < 127 ? got->data[i] : '.', stderr);
        fputc('\n', stderr);
        fprintf(stderr, "  want: %s\n", want);
    }
}

static void check_rec_meta(const Rec *r, int kind, int status, uint64_t ds,
                          uint64_t marker, uint64_t end, uint32_t chunks, int eol) {
    CHECK(r->kind == kind, "kind %d != %d", r->kind, kind);
    CHECK(r->status == status, "status %d != %d", r->status, status);
    CHECK(r->data_start == ds, "data_start %llu != %llu",
          (unsigned long long)r->data_start, (unsigned long long)ds);
    CHECK(r->marker_offset == marker, "marker %llu != %llu",
          (unsigned long long)r->marker_offset, (unsigned long long)marker);
    CHECK(r->end_offset == end, "end %llu != %llu",
          (unsigned long long)r->end_offset, (unsigned long long)end);
    CHECK(r->chunk_count == chunks, "chunks %u != %u", r->chunk_count, chunks);
    CHECK(r->terminator_eol == eol, "eol %d != %d", r->terminator_eol, eol);
    CHECK(r->body_len == r->body.len, "body_len field %llu != buf %zu",
          (unsigned long long)r->body_len, r->body.len);
    CHECK(r->decoded_len == r->decoded.len, "decoded_len field mismatch");
}

static void test_golden(void) {
    Collector c; memset(&c, 0, sizeof(c));
    int rc = run_one("DATA\r\nHi\r\n.\r\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G1 rc=%d", rc);
    CHECK(c.nrec == 1, "G1 nrec=%zu", c.nrec);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 6, 10, 13, 1, SMTP_EOL_CRLF);
    check_bytes("G1 body", &c.recs[0].body, "Hi\r\n");
    check_bytes("G1 decoded", &c.recs[0].decoded, "Hi\r\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\n..x\n.\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G2 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 5, 9, 11, 1, SMTP_EOL_LF);
    check_bytes("G2 body", &c.recs[0].body, "..x\n");
    check_bytes("G2 decoded", &c.recs[0].decoded, ".x\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\rA\r.\r", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G3 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 5, 7, 9, 1, SMTP_EOL_CR);
    check_bytes("G3 body", &c.recs[0].body, "A\r");
    check_bytes("G3 decoded", &c.recs[0].decoded, "A\r");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\r\n.\r\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G4 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 6, 6, 9, 1, SMTP_EOL_CRLF);
    CHECK(c.recs[0].body.len == 0, "G4 empty body");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\r\nfirst\r\n.\r\nNOOP\r\nDATA\nsecond\n.\n",
                 SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G5 rc=%d", rc);
    CHECK(c.nrec == 2, "G5 nrec=%zu", c.nrec);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 6, 13, 16, 1, SMTP_EOL_CRLF);
    check_bytes("G5 m1 body", &c.recs[0].body, "first\r\n");
    check_rec_meta(&c.recs[1], SMTP_MSG_DATA, SMTP_OK, 27, 34, 36, 1, SMTP_EOL_LF);
    check_bytes("G5 m2 body", &c.recs[1].body, "second\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("a\r\n.\r\n..b\n.\n", SMTP_MODE_DATA_ONLY, &c);
    CHECK(rc == SMTP_OK, "G6 rc=%d", rc);
    CHECK(c.nrec == 2, "G6 nrec=%zu", c.nrec);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 0, 3, 6, 1, SMTP_EOL_CRLF);
    check_bytes("G6 m1", &c.recs[0].body, "a\r\n");
    check_rec_meta(&c.recs[1], SMTP_MSG_DATA, SMTP_OK, 6, 10, 12, 1, SMTP_EOL_LF);
    check_bytes("G6 m2 body", &c.recs[1].body, "..b\n");
    check_bytes("G6 m2 dec", &c.recs[1].decoded, ".b\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT 5 LAST\r\nabcde", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G7 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_BDAT, SMTP_OK, 13, UINT64_MAX, 18, 1, SMTP_EOL_NONE);
    check_bytes("G7 body", &c.recs[0].body, "abcde");
    check_bytes("G7 dec", &c.recs[0].decoded, "abcde");
    collector_free(&c);

    /* A non-LAST final chunk with no following command is truncated. */
    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT 5\r\nabcde", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_TRUNCATED, "G7b rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_BDAT, SMTP_ERR_TRUNCATED, 8, UINT64_MAX, 13, 1,
                   SMTP_EOL_NONE);
    check_bytes("G7b body", &c.recs[0].body, "abcde");
    CHECK(c.nerr == 1 && c.errs[0].code == SMTP_ERR_TRUNCATED, "G7b error");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT 3\r\nabcBDAT 2 LAST\r\nXY", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G8 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_BDAT, SMTP_OK, 8, UINT64_MAX, 26, 2, SMTP_EOL_NONE);
    check_bytes("G8 body", &c.recs[0].body, "abcXY");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT 0 LAST\r\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G9 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_BDAT, SMTP_OK, 13, UINT64_MAX, 13, 1, SMTP_EOL_NONE);
    CHECK(c.recs[0].body.len == 0, "G9 zero chunk");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\r\nhello\r\n.", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_TRUNCATED, "G10 rc=%d", rc);
    CHECK(c.nrec == 1, "G10 nrec=%zu", c.nrec);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_ERR_TRUNCATED, 6, 13, 14, 1, SMTP_EOL_NONE);
    check_bytes("G10 body", &c.recs[0].body, "hello\r\n");
    CHECK(c.nerr == 1 && c.errs[0].code == SMTP_ERR_TRUNCATED, "G10 error record");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT 10\r\nabc", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_TRUNCATED, "G11 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_BDAT, SMTP_ERR_TRUNCATED, 9, UINT64_MAX, 12, 1,
                   SMTP_EOL_NONE);
    check_bytes("G11 body", &c.recs[0].body, "abc");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT xx\r\nDATA\r\nok\r\n.\r\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_BAD_BDAT, "G12 rc=%d", rc);
    CHECK(c.nerr == 1 && c.errs[0].code == SMTP_ERR_BAD_BDAT && c.errs[0].offset == 0,
          "G12 error=%zu", c.nerr);
    CHECK(c.nrec == 1, "G12 nrec=%zu", c.nrec);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 15, 19, 22, 1, SMTP_EOL_CRLF);
    check_bytes("G12 body", &c.recs[0].body, "ok\r\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\n..\n...\n....\n.\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G13 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 5, 17, 19, 1, SMTP_EOL_LF);
    check_bytes("G13 body", &c.recs[0].body, "..\n...\n....\n");
    check_bytes("G13 decoded", &c.recs[0].decoded, ".\n..\n...\n");
    collector_free(&c);

    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\r\na.b..c\r\n.\r\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "G14 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_OK, 6, 14, 17, 1, SMTP_EOL_CRLF);
    check_bytes("G14 body", &c.recs[0].body, "a.b..c\r\n");
    check_bytes("G14 decoded", &c.recs[0].decoded, "a.b..c\r\n");
    collector_free(&c);

    /* G15: bare BDAT followed by lone-CR EOL at EOF is BAD_BDAT. */
    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT\r", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_BAD_BDAT, "G15 rc=%d", rc);
    CHECK(c.nrec == 0, "G15 nrec=%zu", c.nrec);
    CHECK(c.nerr == 1 && c.errs[0].code == SMTP_ERR_BAD_BDAT && c.errs[0].offset == 0,
          "G15 error nerr=%zu", c.nerr);
    collector_free(&c);

    /* G16: a stuffed dot line early must not leave a stale marker when the
     * message later ends truncated (regression for dot_marker lifecycle). */
    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\n..\nbody", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_TRUNCATED, "G16 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_ERR_TRUNCATED, 5, UINT64_MAX, 12, 1,
                   SMTP_EOL_NONE);
    check_bytes("G16 body", &c.recs[0].body, "..\nbody");
    check_bytes("G16 decoded", &c.recs[0].decoded, ".\nbody");
    collector_free(&c);

    /* G17: prefix ending on a lone body CR records the CR EOL mask. */
    memset(&c, 0, sizeof(c));
    rc = run_one("DATA\r\nabc\r", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_TRUNCATED, "G17 rc=%d", rc);
    check_rec_meta(&c.recs[0], SMTP_MSG_DATA, SMTP_ERR_TRUNCATED, 6, UINT64_MAX, 10, 1,
                   SMTP_EOL_NONE);
    check_bytes("G17 body", &c.recs[0].body, "abc\r");
    CHECK(c.recs[0].eol_mask == (1u << SMTP_EOL_CR), "G17 mask=%u", c.recs[0].eol_mask);
    collector_free(&c);

    /* G18: bare BDAT with LF EOL during feed is BAD_BDAT. */
    memset(&c, 0, sizeof(c));
    rc = run_one("BDAT\n", SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_ERR_BAD_BDAT, "G18 rc=%d", rc);
    CHECK(c.nrec == 0 && c.nerr == 1, "G18 records nrec=%zu nerr=%zu", c.nrec, c.nerr);
    collector_free(&c);
}

static int recs_equal(const Collector *a, const Collector *b) {
    if (a->nrec != b->nrec || a->nerr != b->nerr) return 0;
    if (memcmp(a->errs, b->errs, a->nerr * sizeof(a->errs[0])) != 0) return 0;
    for (size_t i = 0; i < a->nrec; i++) {
        const Rec *x = &a->recs[i], *y = &b->recs[i];
        if (x->kind != y->kind || x->status != y->status ||
            x->data_start != y->data_start || x->marker_offset != y->marker_offset ||
            x->end_offset != y->end_offset || x->body_len != y->body_len ||
            x->decoded_len != y->decoded_len || x->chunk_count != y->chunk_count ||
            x->terminator_eol != y->terminator_eol || x->eol_mask != y->eol_mask)
            return 0;
        if (x->body.len != y->body.len ||
            (x->body.len != 0 && memcmp(x->body.data, y->body.data, x->body.len) != 0))
            return 0;
        if (x->decoded.len != y->decoded.len ||
            (x->decoded.len != 0 &&
             memcmp(x->decoded.data, y->decoded.data, x->decoded.len) != 0))
            return 0;
    }
    return 1;
}

/* Enumerate every cut mask (2^(n-1) plans) for a short fixture. */
static void test_exhaustive_masks(const char *s, int mode) {
    size_t n = strlen(s);
    /* 2^(n-1) plans; exhaustive mask enumeration is only for tiny fixtures.
     * Longer streams get fixed-chunk plans plus the Python random fuzz. */
    if (n > 12) return;
    Collector ref; memset(&ref, 0, sizeof(ref));
    int rrc = run_one(s, mode, &ref);
    CHECK(rrc >= 0, "ref run");
    unsigned plans = 1u << (n - 1);
    for (unsigned mask = 0; mask < plans; mask++) {
        size_t chunks[64];
        size_t nch = 0;
        size_t start = 0;
        for (size_t pos = 1; pos < n; pos++) {
            if (mask & (1u << (pos - 1))) {
                chunks[nch++] = pos - start;
                start = pos;
            }
        }
        chunks[nch++] = n - start;
        Collector got; memset(&got, 0, sizeof(got));
        int rc = run_plan((const uint8_t *)s, n, chunks, nch, mode, &got);
        if (!recs_equal(&ref, &got)) {
            CHECK(0, "mask plan mismatch for %s mask=%u rc=%d", s, mask, rc);
            fprintf(stderr, "  ref nrec=%zu got nrec=%zu\n", ref.nrec, got.nrec);
        }
        collector_free(&got);
    }
    collector_free(&ref);
}

static void test_fixed_chunks(const char *s, int mode) {
    size_t n = strlen(s);
    Collector ref; memset(&ref, 0, sizeof(ref));
    run_one(s, mode, &ref);
    for (size_t k = 1; k <= 32; k++) {
        size_t chunks[256];
        size_t nch = 0, pos = 0;
        while (pos < n) { size_t cn = n - pos < k ? n - pos : k; chunks[nch++] = cn; pos += cn; }
        Collector got; memset(&got, 0, sizeof(got));
        run_plan((const uint8_t *)s, n, chunks, nch, mode, &got);
        CHECK(recs_equal(&ref, &got), "fixed chunk %zu mismatch for %s", k, s);
        collector_free(&got);
    }
    collector_free(&ref);
}

static void test_split_equivalence(void) {
    const char *cases_stream[] = {
        "DATA\r\n.\r\n",
        "DATA\n..x\n.\n",
        "DATA\rA\r.\r",
        "DATA\r\na\r\n.\r\n",
        "DATA\n..\n...\n.\n",
        "BDAT 3\r\nabcBDAT 2 LAST\r\nXY",
        "BDAT 5\r\nabc",
        "DATA\r\nhello\r\n.",
        "DATA\r\n.\r\nNOOP\r\nDATA\nz\n.\n",
        "BDAT 0 LAST\r\n",
        "BDAT\r",
        "BDAT\n",
        "DATA\n..\nbody",
        "DATA\r\nabc\r",
    };
    for (size_t i = 0; i < sizeof(cases_stream) / sizeof(cases_stream[0]); i++) {
        test_exhaustive_masks(cases_stream[i], SMTP_MODE_STREAM);
        test_fixed_chunks(cases_stream[i], SMTP_MODE_STREAM);
    }
    const char *cases_data[] = {"a\r\n.\r\n", "..b\n.\n", "x\r\ny\r.\r"};
    for (size_t i = 0; i < sizeof(cases_data) / sizeof(cases_data[0]); i++) {
        test_exhaustive_masks(cases_data[i], SMTP_MODE_DATA_ONLY);
        test_fixed_chunks(cases_data[i], SMTP_MODE_DATA_ONLY);
    }
}

static void test_long_line(void) {
    enum { N = 200000 };
    uint8_t *buf = (uint8_t *)malloc(16 + N + 8);
    CHECK(buf != NULL, "long alloc");
    size_t off = 0;
    memcpy(buf + off, "DATA\r\n..", 8); off += 8;
    memset(buf + off, 'z', N); off += N;
    memcpy(buf + off, "\r\n.\r\n", 5); off += 5;
    Collector c; memset(&c, 0, sizeof(c));
    int rc = run_plan(buf, off, NULL, 0, SMTP_MODE_STREAM, &c);
    CHECK(rc == SMTP_OK, "long rc=%d", rc);
    CHECK(c.nrec == 1, "long nrec");
    CHECK(c.recs[0].body.len == 2 + N + 2, "long body len=%zu", c.recs[0].body.len);
    CHECK(c.recs[0].decoded.len == 1 + N + 2, "long decoded len=%zu", c.recs[0].decoded.len);
    CHECK(c.recs[0].decoded.data[0] == '.', "long decoded first dot");
    CHECK(c.recs[0].decoded.data[1] == 'z', "long decoded first z");
    CHECK(c.recs[0].body.data[0] == '.' && c.recs[0].body.data[1] == '.', "long wire dots");
    CHECK(c.recs[0].marker_offset == off - 3, "long marker=%llu want=%llu",
          (unsigned long long)c.recs[0].marker_offset, (unsigned long long)(off - 3));
    collector_free(&c);
    free(buf);
}

static void test_state_and_isolation(void) {
    size_t st = smtp_state_size();
    printf("sizeof(smtp_parser) = %zu bytes (limit %zu)\n", st, SMTP_STATE_LIMIT);
    CHECK(st < SMTP_STATE_LIMIT, "parser state %zu >= 64KiB", st);

    /* 1000 independent connections, each a complete message. */
    for (int i = 0; i < 1000; i++) {
        Collector c; memset(&c, 0, sizeof(c));
        int rc = run_one("DATA\r\nx\r\n.\r\n", SMTP_MODE_STREAM, &c);
        CHECK(rc == SMTP_OK && c.nrec == 1, "bulk session %d", i);
        collector_free(&c);
    }

    /* Four connections fed one byte at a time in round-robin; unique tags. */
    enum { K = 4 };
    Collector cols[K];
    smtp_parser *ps[K];
    smtp_callbacks cbs[K];
    const char *tags[K] = {"TAGA-0001", "TAGB-0002", "TAGC-0003", "TAGD-0004"};
    memset(cols, 0, sizeof(cols));
    for (int k = 0; k < K; k++) {
        cbs[k] = CB; cbs[k].user = &cols[k];
        ps[k] = smtp_new(&cbs[k], SMTP_MODE_STREAM);
    }
    char streams[K][128];
    size_t slen[K];
    for (int k = 0; k < K; k++) {
        slen[k] = (size_t)snprintf(streams[k], sizeof(streams[k]),
                                   "DATA\r\n%s\r\n.\r\n", tags[k]);
    }
    size_t maxlen = 0;
    for (int k = 0; k < K; k++) if (slen[k] > maxlen) maxlen = slen[k];
    for (size_t pos = 0; pos < maxlen; pos++) {
        for (int k = 0; k < K; k++) {
            if (pos < slen[k]) smtp_feed(ps[k], streams[k] + pos, 1);
        }
    }
    for (int k = 0; k < K; k++) {
        int rc = smtp_finish(ps[k]);
        CHECK(rc == SMTP_OK, "interleaved finish %d rc=%d", k, rc);
        CHECK(cols[k].nrec == 1, "interleaved nrec %d", k);
        char expected[96];
        snprintf(expected, sizeof(expected), "%s\r\n", tags[k]);
        check_bytes("interleaved tag", &cols[k].recs[0].body, expected);
        smtp_free(ps[k]);
        collector_free(&cols[k]);
    }
}

int main(void) {
    test_golden();
    test_split_equivalence();
    test_long_line();
    test_state_and_isolation();
    printf("smtp test: %u checks, %u failures\n", g_checks, g_failures);
    if (g_failures) { printf("TESTS FAILED\n"); return 1; }
    printf("ALL C TESTS PASSED\n");
    return 0;
}
