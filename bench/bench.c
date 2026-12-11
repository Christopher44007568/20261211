#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ber_parser.h"

static uint64_t total_events;
static uint64_t total_value_bytes;

static int bench_cb(ber_parser *p, const ber_event *ev, void *user)
{
    (void)p; (void)user;
    total_events++;
    if (ev->type == BER_EV_VALUE)
        total_value_bytes += ev->data_len;
    return 0;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Build a stream of SEQUENCEs each holding 10 small INTEGERs. */
static uint8_t *build_small_objects(size_t target, size_t *out_len)
{
    uint8_t *buf = malloc(target + 64);
    size_t n = 0;
    while (n < target) {
        size_t i;
        buf[n++] = 0x30;
        buf[n++] = 30; /* 10 x (02 01 xx) */
        for (i = 0; i < 10; i++) {
            buf[n++] = 0x02;
            buf[n++] = 0x01;
            buf[n++] = (uint8_t)i;
        }
    }
    *out_len = n;
    return buf;
}

/* Build a stream of large OCTET STRINGs (bulk content path). */
static uint8_t *build_big_values(size_t target, size_t *out_len)
{
    const size_t val = 1u << 20; /* 1 MiB each */
    size_t count = target / val + 1;
    uint8_t *buf = malloc(count * (val + 16));
    size_t n = 0, c, i;
    for (c = 0; c < count; c++) {
        buf[n++] = 0x04;
        buf[n++] = 0x83;
        buf[n++] = (uint8_t)(val >> 16);
        buf[n++] = (uint8_t)(val >> 8);
        buf[n++] = (uint8_t)val;
        for (i = 0; i < val; i++)
            buf[n++] = (uint8_t)i;
    }
    *out_len = n;
    return buf;
}

static double run(ber_parser *p, const uint8_t *buf, size_t len,
                  size_t chunk)
{
    double t0 = now_sec();
    size_t off = 0;
    int rc = 0;
    while (off < len && !rc) {
        size_t n = len - off < chunk ? len - off : chunk;
        rc = ber_parser_feed(p, buf + off, n);
        off += n;
    }
    if (!rc)
        rc = ber_parser_finish(p);
    if (rc) {
        fprintf(stderr, "parse error: %s\n", ber_strerror(rc));
        exit(1);
    }
    return now_sec() - t0;
}

static void report(const char *name, const uint8_t *buf, size_t len,
                   size_t chunk)
{
    ber_parser p;
    double dt, mbps;
    ber_parser_init(&p, bench_cb, NULL, 0);
    total_events = 0;
    total_value_bytes = 0;
    dt = run(&p, buf, len, chunk);
    mbps = (double)len / (1024.0 * 1024.0) / dt;
    printf("%-34s %8.1f MB/s  (%zu MB in %.2fs, %llu events)\n",
           name, mbps, len >> 20, dt, (unsigned long long)total_events);
    if (mbps < 150.0) {
        printf("  ^ below 150 MB/s target\n");
        exit(1);
    }
}

int main(void)
{
    const size_t target = 256u << 20;
    size_t small_len, big_len;
    uint8_t *small = build_small_objects(target, &small_len);
    uint8_t *big   = build_big_values(target, &big_len);

    printf("parser struct: %zu bytes\n", sizeof(ber_parser));

    report("small objects, 1 MiB chunks", small, small_len, 1u << 20);
    report("small objects, 4 KiB chunks", small, small_len, 4u << 10);
    report("big values, 1 MiB chunks", big, big_len, 1u << 20);
    report("big values, 4 KiB chunks", big, big_len, 4u << 10);
    report("small objects, byte-by-byte", small, small_len >> 3, 1);

    free(small);
    free(big);
    return 0;
}
