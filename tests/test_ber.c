#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "ber_parser.h"

/* ---------- event recorder ------------------------------------------- */

typedef struct {
    char    *log;
    size_t   log_len, log_cap;
    int      v_open;     /* accumulating VALUE bytes */
    uint64_t v_off;
    uint8_t *vbuf;
    size_t   v_len, v_cap;
} rec_t;

static void rec_put(rec_t *r, const char *fmt, ...);

static void rec_grow(rec_t *r, size_t need)
{
    if (r->log_len + need + 1 > r->log_cap) {
        r->log_cap = (r->log_len + need + 1) * 2;
        r->log = realloc(r->log, r->log_cap);
        if (!r->log) { fprintf(stderr, "oom\n"); exit(2); }
    }
}

static void rec_put(rec_t *r, const char *fmt, ...)
{
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    rec_grow(r, (size_t)n);
    va_start(ap, fmt);
    vsnprintf(r->log + r->log_len, r->log_cap - r->log_len, fmt, ap);
    va_end(ap);
    r->log_len += (size_t)n;
}

static void rec_path(rec_t *r, const ber_event *ev)
{
    uint32_t i;
    for (i = 0; i < ev->depth; i++)
        rec_put(r, "/%u.%llu.%u", ev->path[i].cls,
                (unsigned long long)ev->path[i].tag, ev->path[i].constructed);
    if (ev->depth == 0)
        rec_put(r, "/");
}

/* Merge consecutive VALUE events so the log is chunk-boundary independent. */
static void rec_flush_value(rec_t *r)
{
    size_t i;
    if (!r->v_open)
        return;
    rec_put(r, "V %llu ", (unsigned long long)r->v_off);
    for (i = 0; i < r->v_len; i++)
        rec_put(r, "%02x", r->vbuf[i]);
    rec_put(r, "\n");
    r->v_open = 0;
    r->v_len  = 0;
}

static int rec_cb(ber_parser *p, const ber_event *ev, void *user)
{
    rec_t *r = user;
    (void)p;
    if (ev->type != BER_EV_VALUE)
        rec_flush_value(r);
    switch (ev->type) {
    case BER_EV_ENTER:
        rec_put(r, "E %llu h%llu+%llu i%u l%llu ",
                (unsigned long long)ev->offset,
                (unsigned long long)ev->header_offset,
                (unsigned long long)ev->header_size, ev->indefinite,
                (unsigned long long)ev->length);
        rec_path(r, ev);
        rec_put(r, "\n");
        break;
    case BER_EV_LEAF_BEGIN:
        rec_put(r, "B %llu h%llu+%llu l%llu ",
                (unsigned long long)ev->offset,
                (unsigned long long)ev->header_offset,
                (unsigned long long)ev->header_size,
                (unsigned long long)ev->length);
        rec_path(r, ev);
        rec_put(r, "\n");
        break;
    case BER_EV_VALUE:
        if (!r->v_open) {
            r->v_open = 1;
            r->v_off  = ev->offset;
        }
        if (r->v_len + ev->data_len > r->v_cap) {
            r->v_cap = (r->v_len + ev->data_len) * 2;
            r->vbuf  = realloc(r->vbuf, r->v_cap);
            if (!r->vbuf) { fprintf(stderr, "oom\n"); exit(2); }
        }
        memcpy(r->vbuf + r->v_len, ev->data, ev->data_len);
        r->v_len += ev->data_len;
        break;
    case BER_EV_LEAF_END:
        rec_put(r, "L %llu ", (unsigned long long)ev->offset);
        rec_path(r, ev);
        rec_put(r, "\n");
        break;
    case BER_EV_EXIT:
        rec_put(r, "X %llu i%u ", (unsigned long long)ev->offset,
                ev->indefinite);
        rec_path(r, ev);
        rec_put(r, "\n");
        break;
    case BER_EV_ERROR:
        rec_put(r, "! %d %llu ", ev->error, (unsigned long long)ev->offset);
        rec_path(r, ev);
        rec_put(r, "\n");
        break;
    }
    return 0;
}

typedef struct {
    char *log;
    int   feed_rc;
    int   fin_rc;
} run_t;

static char *empty_log(void)
{
    char *s = malloc(1);
    if (!s) { fprintf(stderr, "oom\n"); exit(2); }
    s[0] = '\0';
    return s;
}

/* Parse `len` bytes split into `n` chunks; return the recorded log. */
static run_t run_chunks(const uint8_t *data, size_t len,
                        const size_t *chunks, size_t n, uint32_t flags)
{
    (void)len;
    ber_parser p;
    rec_t r;
    run_t out;
    size_t i, off = 0;

    memset(&r, 0, sizeof(r));
    ber_parser_init(&p, rec_cb, &r, flags);
    out.feed_rc = 0;
    for (i = 0; i < n; i++) {
        out.feed_rc = ber_parser_feed(&p, data + off, chunks[i]);
        off += chunks[i];
        if (out.feed_rc)
            break;
    }
    /* If a terminal error occurred mid-stream, remaining chunks are
     * irrelevant: the parser latched the failure. */
    out.fin_rc = ber_parser_finish(&p);
    rec_flush_value(&r);
    out.log = r.log ? r.log : empty_log();
    free(r.vbuf);
    return out;
}

static run_t run_whole(const uint8_t *data, size_t len, uint32_t flags)
{
    return run_chunks(data, len, &len, 1, flags);
}

static run_t run_bytewise(const uint8_t *data, size_t len, uint32_t flags)
{
    size_t one = 1;
    run_t out;
    ber_parser p;
    rec_t r;
    size_t i;

    memset(&r, 0, sizeof(r));
    ber_parser_init(&p, rec_cb, &r, flags);
    out.feed_rc = 0;
    for (i = 0; i < len; i++) {
        out.feed_rc = ber_parser_feed(&p, data + i, one);
        if (out.feed_rc)
            break;
    }
    out.fin_rc = ber_parser_finish(&p);
    rec_flush_value(&r);
    out.log = r.log ? r.log : empty_log();
    free(r.vbuf);
    return out;
}

/* ---------- RNG ------------------------------------------------------- */

static uint64_t rng_state;
static void rng_seed(uint64_t s) { rng_state = s ? s : 0x9E3779B97F4A7C15ull; }
static uint64_t rng_next(void)
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static size_t rng_below(size_t n) { return (size_t)(rng_next() % n); }

/* Random split of len bytes into chunks of 1..maxchunk. */
static size_t *random_chunks(size_t len, size_t maxchunk, size_t *out_n)
{
    size_t *c = malloc(sizeof(size_t) * (len + 1));
    size_t n = 0, off = 0;
    while (off < len) {
        size_t k = 1 + rng_below(maxchunk);
        if (k > len - off)
            k = len - off;
        c[n++] = k;
        off += k;
    }
    *out_n = n;
    return c;
}

/* ---------- test framework -------------------------------------------- */

static int failures;
static int checks;

#define CHECK(cond, ...) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fputc('\n', stderr); \
    } \
} while (0)

/* Verify whole-buffer, byte-wise and random chunkings agree exactly. */
static void check_invariant(const uint8_t *data, size_t len, uint32_t flags)
{
    run_t whole = run_whole(data, len, flags);
    run_t byte  = run_bytewise(data, len, flags);
    int iter;

    CHECK(strcmp(whole.log, byte.log) == 0,
          "bytewise log differs from whole-buffer log");
    CHECK(whole.feed_rc == byte.feed_rc && whole.fin_rc == byte.fin_rc,
          "bytewise rc differs: %d/%d vs %d/%d",
          whole.feed_rc, whole.fin_rc, byte.feed_rc, byte.fin_rc);
    if (strcmp(whole.log, byte.log) != 0) {
        fprintf(stderr, "--- whole ---\n%s--- byte ---\n%s---\n",
                whole.log, byte.log);
    }
    for (iter = 0; iter < 4; iter++) {
        size_t n, maxc = (iter & 1) ? 977 : 7;
        size_t *chunks = random_chunks(len, maxc, &n);
        run_t rnd = run_chunks(data, len, chunks, n, flags);
        CHECK(strcmp(whole.log, rnd.log) == 0,
              "random-chunk log differs (iter %d)", iter);
        CHECK(whole.feed_rc == rnd.feed_rc && whole.fin_rc == rnd.fin_rc,
              "random-chunk rc differs (iter %d)", iter);
        if (strcmp(whole.log, rnd.log) != 0) {
            fprintf(stderr, "--- whole ---\n%s--- rnd ---\n%s---\n",
                    whole.log, rnd.log);
        }
        free(rnd.log);
        free(chunks);
    }
    free(whole.log);
    free(byte.log);
}

/* ---------- unit cases ------------------------------------------------ */

static void expect_log(const char *name, const uint8_t *data, size_t len,
                       uint32_t flags, int fin_rc, const char *expected)
{
    run_t r = run_whole(data, len, flags);
    checks++;
    if (strcmp(r.log, expected) != 0 || r.fin_rc != fin_rc) {
        failures++;
        fprintf(stderr, "FAIL %s: fin_rc=%d (want %d)\n--- got ---\n%s"
                "--- want ---\n%s---\n", name, r.fin_rc, fin_rc, r.log,
                expected);
    }
    free(r.log);
    check_invariant(data, len, flags);
}

static void test_simple_primitive(void)
{
    const uint8_t d[] = {0x02, 0x01, 0x05}; /* INTEGER 5 */
    expect_log("integer", d, sizeof d, 0, BER_OK,
               "B 0 h0+2 l1 /0.2.0\n"
               "V 2 05\n"
               "L 3 /0.2.0\n");
}

static void test_nested_definite(void)
{
    /* SEQUENCE { INTEGER 5, BOOLEAN TRUE } */
    const uint8_t d[] = {0x30, 0x06, 0x02, 0x01, 0x05, 0x01, 0x01, 0xFF};
    expect_log("nested", d, sizeof d, 0, BER_OK,
               "E 0 h0+2 i0 l6 /0.16.1\n"
               "B 2 h2+2 l1 /0.16.1/0.2.0\n"
               "V 4 05\n"
               "L 5 /0.16.1/0.2.0\n"
               "B 5 h5+2 l1 /0.16.1/0.1.0\n"
               "V 7 ff\n"
               "L 8 /0.16.1/0.1.0\n"
               "X 8 i0 /0.16.1\n");
}

static void test_deeply_nested_paths(void)
{
    /* SEQUENCE { SEQUENCE { OCTET STRING "ab" } } */
    const uint8_t d[] = {0x30, 0x06, 0x30, 0x04, 0x04, 0x02, 'a', 'b'};
    expect_log("paths", d, sizeof d, 0, BER_OK,
               "E 0 h0+2 i0 l6 /0.16.1\n"
               "E 2 h2+2 i0 l4 /0.16.1/0.16.1\n"
               "B 4 h4+2 l2 /0.16.1/0.16.1/0.4.0\n"
               "V 6 6162\n"
               "L 8 /0.16.1/0.16.1/0.4.0\n"
               "X 8 i0 /0.16.1/0.16.1\n"
               "X 8 i0 /0.16.1\n");
}

static void test_indefinite(void)
{
    /* SEQUENCE indefinite { INTEGER 1 } EOC */
    const uint8_t d[] = {0x30, 0x80, 0x02, 0x01, 0x01, 0x00, 0x00};
    expect_log("indefinite", d, sizeof d, 0, BER_OK,
               "E 0 h0+2 i1 l0 /0.16.1\n"
               "B 2 h2+2 l1 /0.16.1/0.2.0\n"
               "V 4 01\n"
               "L 5 /0.16.1/0.2.0\n"
               "X 7 i1 /0.16.1\n");
}

static void test_cer_constructed_string(void)
{
    /* CER OCTET STRING: constructed indefinite, two primitive chunks. */
    const uint8_t d[] = {0x24, 0x80, 0x04, 0x02, 0x01, 0x02,
                         0x04, 0x02, 0x03, 0x04, 0x00, 0x00};
    expect_log("cer-string", d, sizeof d, 0, BER_OK,
               "E 0 h0+2 i1 l0 /0.4.1\n"
               "B 2 h2+2 l2 /0.4.1/0.4.0\n"
               "V 4 0102\n"
               "L 6 /0.4.1/0.4.0\n"
               "B 6 h6+2 l2 /0.4.1/0.4.0\n"
               "V 8 0304\n"
               "L 10 /0.4.1/0.4.0\n"
               "X 12 i1 /0.4.1\n");
}

static void test_unknown_and_high_tags(void)
{
    /* [APPLICATION 99] primitive "x", then private constructed tag 300
     * (high-tag-number form) indefinite with context [5] inside. */
    const uint8_t d[] = {
        0x5F, 0x63, 0x01, 0x78,                   /* app 99, len 1, 'x' */
        0xFF, 0x82, 0x2C, 0x80,                   /* private cons 300, indef */
        0x85, 0x00,                               /* [5] empty */
        0x00, 0x00                                /* EOC */
    };
    expect_log("unknown-tags", d, sizeof d, 0, BER_OK,
               "B 0 h0+3 l1 /1.99.0\n"
               "V 3 78\n"
               "L 4 /1.99.0\n"
               "E 4 h4+4 i1 l0 /3.300.1\n"
               "B 8 h8+2 l0 /3.300.1/2.5.0\n"
               "L 10 /3.300.1/2.5.0\n"
               "X 12 i1 /3.300.1\n");
}

static void test_long_form_length(void)
{
    /* OCTET STRING, 256-byte value, 2-octet long-form length. */
    uint8_t d[4 + 256];
    size_t i;
    run_t r;
    d[0] = 0x04; d[1] = 0x82; d[2] = 0x01; d[3] = 0x00;
    for (i = 0; i < 256; i++)
        d[4 + i] = (uint8_t)i;
    r = run_whole(d, sizeof d, 0);
    CHECK(r.fin_rc == BER_OK, "long-form: rc=%d", r.fin_rc);
    CHECK(strstr(r.log, "B 0 h0+4 l256 /0.4.0\nV 4 000102") == r.log,
          "long-form: bad log start");
    CHECK(strstr(r.log, "fcfdfeff\nL 260 /0.4.0\n") != NULL,
          "long-form: bad log end");
    free(r.log);
    check_invariant(d, sizeof d, 0);
}

static void test_two_top_level_objects(void)
{
    const uint8_t d[] = {0x02, 0x01, 0x01, 0x02, 0x01, 0x02};
    expect_log("two-objects", d, sizeof d, 0, BER_OK,
               "B 0 h0+2 l1 /0.2.0\n"
               "V 2 01\n"
               "L 3 /0.2.0\n"
               "B 3 h3+2 l1 /0.2.0\n"
               "V 5 02\n"
               "L 6 /0.2.0\n");
}

/* ---------- error cases ----------------------------------------------- */

static void test_error_cases(void)
{
    /* EOC with nothing open. */
    const uint8_t eoc_lone[] = {0x00, 0x00};
    expect_log("lone-eoc", eoc_lone, sizeof eoc_lone, 0,
               BER_ERR_UNEXPECTED_EOC, "! 4 0 /\n");

    /* EOC inside a definite-length container. */
    const uint8_t eoc_def[] = {0x30, 0x02, 0x00, 0x00};
    expect_log("eoc-in-definite", eoc_def, sizeof eoc_def, 0,
               BER_ERR_UNEXPECTED_EOC,
               "E 0 h0+2 i0 l2 /0.16.1\n! 4 2 /0.16.1\n");

    /* Indefinite length on a primitive. */
    const uint8_t indef_prim[] = {0x02, 0x80, 0x00, 0x00};
    expect_log("indef-primitive", indef_prim, sizeof indef_prim, 0,
               BER_ERR_INDEF_PRIMITIVE, "! 6 0 /\n");

    /* Reserved length octet 0xFF. */
    const uint8_t res_len[] = {0x04, 0xFF};
    expect_log("reserved-length", res_len, sizeof res_len, 0,
               BER_ERR_RESERVED_LENGTH, "! 7 1 /\n");

    /* More than 8 length octets. */
    const uint8_t len_of[] = {0x04, 0x89};
    expect_log("length-overflow", len_of, sizeof len_of, 0,
               BER_ERR_LENGTH_OVERFLOW, "! 8 1 /\n");

    /* Tag number beyond 63 bits: 10 continuation octets. */
    const uint8_t tag_of[] = {0x1F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                              0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0x00};
    expect_log("tag-overflow", tag_of, sizeof tag_of, 0,
               BER_ERR_TAG_OVERFLOW, "! 9 10 /\n");

    /* Child TLV larger than the enclosing definite container. */
    const uint8_t over[] = {0x30, 0x02, 0x02, 0x01, 0x05};
    expect_log("content-overflow", over, sizeof over, 0,
               BER_ERR_CONTENT_OVERFLOW,
               "E 0 h0+2 i0 l2 /0.16.1\n"
               "B 2 h2+2 l1 /0.16.1/0.2.0\n"
               "V 4 05\n"
               "L 5 /0.16.1/0.2.0\n"
               "! 10 5 /0.16.1\n");

    /* Malformed EOC: universal tag 0 with a nonzero length. */
    const uint8_t bad_eoc[] = {0x00, 0x01, 0x00};
    expect_log("bad-eoc", bad_eoc, sizeof bad_eoc, 0,
               BER_ERR_EOC_FORMAT, "! 5 0 /\n");
}

static void test_truncation(void)
{
    /* Indefinite container never closed: must report missing EOC at the
     * exact end offset, never silently "close" it. */
    const uint8_t d[] = {0x30, 0x80, 0x02, 0x01, 0x01};
    expect_log("missing-eoc", d, sizeof d, 0, BER_ERR_MISSING_EOC,
               "E 0 h0+2 i1 l0 /0.16.1\n"
               "B 2 h2+2 l1 /0.16.1/0.2.0\n"
               "V 4 01\n"
               "L 5 /0.16.1/0.2.0\n"
               "! 3 5 /0.16.1\n");

    /* Definite content cut short. */
    expect_log("truncated-content", d + 2, 2, 0, BER_ERR_TRUNCATED,
               "B 0 h0+2 l1 /0.2.0\n! 2 2 /0.2.0\n");

    /* Header cut inside the length octets. */
    {
        const uint8_t h[] = {0x04, 0x82, 0x01};
        expect_log("truncated-length", h, sizeof h, 0, BER_ERR_TRUNCATED,
                   "! 2 3 /\n");
    }
    /* Header cut inside a high-tag number. */
    {
        const uint8_t h[] = {0x1F, 0x81};
        expect_log("truncated-tag", h, sizeof h, 0, BER_ERR_TRUNCATED,
                   "! 2 2 /\n");
    }
    /* Empty input is a valid empty stream. */
    expect_log("empty", d, 0, 0, BER_OK, "");
}

static void test_huge_length(void)
{
    /* 2^64-1 declared content bytes: header parses, no out-of-bounds
     * read, finish reports truncation at the real end of input. */
    const uint8_t d[] = {0x04, 0x88, 0xFF, 0xFF, 0xFF, 0xFF,
                         0xFF, 0xFF, 0xFF, 0xFF};
    expect_log("huge-length", d, sizeof d, 0, BER_ERR_TRUNCATED,
               "B 0 h0+10 l18446744073709551615 /0.4.0\n! 2 10 /0.4.0\n");

    /* Same, but with 100 content bytes actually delivered first. */
    {
        uint8_t buf[110];
        run_t r;
        memcpy(buf, d, sizeof d);
        memset(buf + 10, 0xAB, 100);
        r = run_whole(buf, sizeof buf, 0);
        CHECK(r.fin_rc == BER_ERR_TRUNCATED, "huge+content rc=%d", r.fin_rc);
        CHECK(strstr(r.log, "l18446744073709551615") != NULL,
              "huge+content: length parsed");
        CHECK(strstr(r.log, "! 2 110 /0.4.0\n") != NULL,
              "huge+content: error offset at true end");
        free(r.log);
        check_invariant(buf, sizeof buf, 0);
    }
}

static void test_cer_mode(void)
{
    /* Long-form length for a value < 128: legal BER, illegal CER. */
    const uint8_t d[] = {0x04, 0x81, 0x05, 1, 2, 3, 4, 5};
    run_t ber = run_whole(d, sizeof d, 0);
    run_t cer = run_whole(d, sizeof d, BER_OPT_CER);
    CHECK(ber.fin_rc == BER_OK, "cer-rule: BER mode rc=%d", ber.fin_rc);
    CHECK(cer.fin_rc == BER_ERR_CER, "cer-rule: CER mode rc=%d", cer.fin_rc);
    CHECK(strstr(cer.log, "! 12 2 /\n") != NULL, "cer-rule: offset");
    free(ber.log);
    free(cer.log);

    /* Non-minimal long form (leading zero octet). */
    {
        const uint8_t z[] = {0x04, 0x82, 0x00, 0x80};
        run_t r = run_whole(z, sizeof z, BER_OPT_CER);
        CHECK(r.fin_rc == BER_ERR_CER, "cer-leading-zero rc=%d", r.fin_rc);
        free(r.log);
    }
    check_invariant(d, sizeof d, BER_OPT_CER);
}

/* ---------- depth ------------------------------------------------------ */

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
} buf_t;

static void buf_put(buf_t *b, const void *data, size_t n)
{
    if (b->len + n > b->cap) {
        b->cap = (b->len + n) * 2;
        b->buf = realloc(b->buf, b->cap);
        if (!b->buf) { fprintf(stderr, "oom\n"); exit(2); }
    }
    memcpy(b->buf + b->len, data, n);
    b->len += n;
}

static void buf_byte(buf_t *b, uint8_t v) { buf_put(b, &v, 1); }

/* Append a BER length field for `len`. */
static void buf_length(buf_t *b, uint64_t len)
{
    if (len < 0x80) {
        buf_byte(b, (uint8_t)len);
    } else {
        uint8_t tmp[8];
        int n = 0, i;
        uint64_t v = len;
        while (v) { tmp[n++] = (uint8_t)v; v >>= 8; }
        buf_byte(b, (uint8_t)(0x80 | n));
        for (i = n - 1; i >= 0; i--)
            buf_byte(b, tmp[i]);
    }
}

/* Deep indefinite nesting: beyond BER_MAX_DEPTH the parser reports a
 * recoverable BER_ERR_DEPTH and keeps tracking structure silently; the
 * object after the deep subtree must parse normally. */
static void test_depth_indefinite(void)
{
    const int deep = BER_MAX_DEPTH + 76; /* 76 levels into the skip stack */
    buf_t b = {0};
    int i;
    run_t r;
    char expect_line[64];
    int depth_errors = 0, trailing_leaf = 0;
    const char *scan;

    for (i = 0; i < deep; i++)
        buf_put(&b, "\xA0\x80", 2);       /* [0] constructed, indefinite */
    buf_put(&b, "\x02\x01\x05", 3);       /* INTEGER 5 (inside skip zone) */
    for (i = 0; i < deep; i++)
        buf_put(&b, "\x00\x00", 2);       /* close all */
    buf_put(&b, "\x02\x01\x07", 3);       /* trailing top-level INTEGER 7 */

    r = run_whole(b.buf, b.len, 0);
    CHECK(r.fin_rc == BER_OK, "depth-indef: rc=%d", r.fin_rc);

    /* Exactly one recoverable depth error, at the (MAX_DEPTH+1)-th header. */
    scan = r.log;
    while ((scan = strstr(scan, "! 11 ")) != NULL) {
        depth_errors++;
        scan += 5;
    }
    CHECK(depth_errors == 1, "depth-indef: %d depth errors", depth_errors);

    /* Depth error offset: 2 * BER_MAX_DEPTH. */
    snprintf(expect_line, sizeof expect_line, "! 11 %u ", 2 * BER_MAX_DEPTH);
    CHECK(strstr(r.log, expect_line) != NULL, "depth-indef: error offset");

    /* The trailing object parses with a clean, empty path. */
    trailing_leaf = strstr(r.log, "V ") != NULL &&
                    strstr(r.log, "07\nL ") != NULL;
    CHECK(trailing_leaf, "depth-indef: trailing object intact");
    CHECK(strstr(r.log, "L 3 /0.2.0\n") == NULL,
          "depth-indef: trailing path must be absolute, not relative");
    {
        /* Trailing INTEGER header starts after deep TLV: */
        uint64_t want_off = (uint64_t)deep * 2 + 3 + (uint64_t)deep * 2;
        snprintf(expect_line, sizeof expect_line, "B %llu h%llu+2 l1 /0.2.0\n",
                 (unsigned long long)want_off, (unsigned long long)want_off);
        CHECK(strstr(r.log, expect_line) != NULL,
              "depth-indef: trailing object offset");
    }
    free(r.log);

    check_invariant(b.buf, b.len, 0);
    free(b.buf);
}

/* Same idea with definite lengths: billing through the skip stack must
 * stay exact so the enclosing containers close at the right byte. */
static void test_depth_definite(void)
{
    const int deep = BER_MAX_DEPTH + 40;
    buf_t b = {0};
    buf_t cur = {0};
    int i;
    run_t r;

    buf_put(&cur, "\x02\x01\x05", 3);
    for (i = 0; i < deep; i++) {
        buf_t next = {0};
        buf_byte(&next, 0xA0);            /* [0] constructed */
        buf_length(&next, cur.len);
        buf_put(&next, cur.buf, cur.len);
        free(cur.buf);
        cur = next;
    }
    buf_put(&b, cur.buf, cur.len);
    free(cur.buf);
    buf_put(&b, "\x02\x01\x07", 3);       /* trailing object */

    r = run_whole(b.buf, b.len, 0);
    CHECK(r.fin_rc == BER_OK, "depth-def: rc=%d", r.fin_rc);
    CHECK(strstr(r.log, "! 11 ") != NULL, "depth-def: depth error reported");
    {
        char expect_line[64];
        snprintf(expect_line, sizeof expect_line, "B %llu ",
                 (unsigned long long)(b.len - 3));
        CHECK(strstr(r.log, expect_line) != NULL,
              "depth-def: trailing object at exact offset");
    }
    free(r.log);

    check_invariant(b.buf, b.len, 0);
    free(b.buf);
}

/* Nesting beyond main + skip stacks: terminal depth error, no corruption. */
static void test_depth_terminal(void)
{
    const int deep = BER_MAX_DEPTH + BER_MAX_SKIP + 10;
    buf_t b = {0};
    int i;
    run_t r;

    for (i = 0; i < deep; i++)
        buf_put(&b, "\xA0\x80", 2);
    r = run_whole(b.buf, b.len, 0);
    CHECK(r.feed_rc == BER_ERR_DEPTH, "depth-terminal: rc=%d", r.feed_rc);
    free(r.log);
    free(b.buf);
}

/* ---------- truncation matrix ------------------------------------------ */

/* Every prefix of a valid stream must fail (or succeed) deterministically
 * with identical events and error offsets under any chunking. */
static void test_truncation_matrix(void)
{
    const uint8_t d[] = {
        0x30, 0x80,                         /* SEQUENCE indefinite */
          0x02, 0x01, 0x05,                 /*   INTEGER 5 */
          0x24, 0x80,                       /*   OCTET STRING cons indef */
            0x04, 0x03, 0x01, 0x02, 0x03,   /*     chunk */
            0x00, 0x00,                     /*     EOC */
          0x30, 0x03, 0x01, 0x01, 0xFF,     /*   SEQUENCE { BOOLEAN } */
        0x00, 0x00,                         /* EOC */
        0x04, 0x82, 0x00, 0x80,             /* OCTET STRING, 128 bytes */
    };
    uint8_t full[sizeof d + 128];
    size_t full_len = sizeof d;
    size_t cut, i;

    memcpy(full, d, sizeof d);
    for (i = 0; i < 128; i++)
        full[sizeof d + i] = (uint8_t)(i * 7 + 1);
    full_len += 128;

    /* Sanity: the complete stream parses cleanly. */
    {
        run_t r = run_whole(full, full_len, 0);
        CHECK(r.fin_rc == BER_OK, "matrix: full stream rc=%d", r.fin_rc);
        free(r.log);
    }
    for (cut = 0; cut < full_len; cut++)
        check_invariant(full, cut, 0);
}

/* ---------- random fuzz ------------------------------------------------- */

static void gen_tlv(buf_t *b, int depth);

static void gen_header(buf_t *b, uint8_t cls, int constructed, uint64_t tag)
{
    uint8_t first = (uint8_t)((cls << 6) | (constructed ? 0x20 : 0));
    if (tag < 31) {
        buf_byte(b, first | (uint8_t)tag);
    } else {
        uint8_t tmp[9];
        int n = 0, i;
        uint64_t v = tag;
        buf_byte(b, first | 0x1F);
        do { tmp[n++] = (uint8_t)(v & 0x7F); v >>= 7; } while (v);
        for (i = n - 1; i >= 0; i--)
            buf_byte(b, (uint8_t)(tmp[i] | (i ? 0x80 : 0)));
    }
}

static void gen_tlv(buf_t *b, int depth)
{
    uint8_t cls = (uint8_t)rng_below(4);
    uint64_t tag;
    int constructed;

    /* Avoid universal tag 0 (reserved for EOC). */
    do {
        tag = rng_below(10) == 0 ? 31 + rng_below(400) : rng_below(31);
    } while (cls == 0 && tag == 0);

    constructed = depth < 6 && rng_below(10) < 4;
    if (constructed) {
        int indefinite = rng_below(2);
        size_t kids = 1 + rng_below(3), k;
        gen_header(b, cls, 1, tag);
        if (indefinite) {
            buf_byte(b, 0x80);
            for (k = 0; k < kids; k++)
                gen_tlv(b, depth + 1);
            buf_put(b, "\x00\x00", 2);
        } else {
            buf_t body = {0};
            for (k = 0; k < kids; k++)
                gen_tlv(&body, depth + 1);
            buf_length(b, body.len);
            buf_put(b, body.buf, body.len);
            free(body.buf);
        }
    } else {
        size_t len = rng_below(200);
        size_t i;
        gen_header(b, cls, 0, tag);
        if (len < 128 && rng_below(4) > 0) {
            buf_byte(b, (uint8_t)len);
        } else {
            buf_length(b, len); /* exercise long forms too */
        }
        for (i = 0; i < len; i++)
            buf_byte(b, (uint8_t)rng_next());
    }
}

static void test_fuzz(void)
{
    int iter;
    for (iter = 0; iter < 400; iter++) {
        buf_t b = {0};
        size_t top = 1 + rng_below(3), t;
        rng_seed(0x1234 + (uint64_t)iter);
        for (t = 0; t < top; t++)
            gen_tlv(&b, 0);
        check_invariant(b.buf, b.len, 0);
        check_invariant(b.buf, b.len, BER_OPT_CER);
        free(b.buf);
    }
    /* Pure garbage: error paths must also be chunk-invariant. */
    for (iter = 0; iter < 400; iter++) {
        uint8_t g[64];
        size_t n = rng_below(sizeof g), i;
        rng_seed(0xBEEF + (uint64_t)iter);
        for (i = 0; i < n; i++)
            g[i] = (uint8_t)rng_next();
        check_invariant(g, n, 0);
    }
}

int main(void)
{
    if (sizeof(ber_parser) >= 64 * 1024) {
        fprintf(stderr, "FAIL: parser struct %zu bytes >= 64 KB\n",
                sizeof(ber_parser));
        return 1;
    }
    printf("parser struct: %zu bytes (limit 65536)\n", sizeof(ber_parser));

    rng_seed(1);
    test_simple_primitive();
    test_nested_definite();
    test_deeply_nested_paths();
    test_indefinite();
    test_cer_constructed_string();
    test_unknown_and_high_tags();
    test_long_form_length();
    test_two_top_level_objects();
    test_error_cases();
    test_truncation();
    test_huge_length();
    test_cer_mode();
    test_depth_indefinite();
    test_depth_definite();
    test_depth_terminal();
    test_truncation_matrix();
    test_fuzz();

    printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
