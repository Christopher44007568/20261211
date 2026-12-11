#ifndef BER_PARSER_H
#define BER_PARSER_H

/*
 * Streaming ASN.1 BER/CER event parser.
 *
 * Push-based: feed arbitrary byte chunks (down to 1 byte at a time) and
 * receive structural events through a callback. The event stream (paths,
 * raw values, error offsets) is identical for any chunking of the same
 * input. The parser state is a fixed-size struct: no heap allocation,
 * well under 64 KB per stream.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Limits (compile-time, baked into struct size). */
#define BER_MAX_DEPTH  1024u /* nesting levels with full path reporting */
#define BER_MAX_SKIP   256u  /* extra levels tracked structurally beyond that */
#define BER_MAX_HEADER 24u   /* tag (1+9) + length (1+8) octets, rounded up */

/* Parser option flags for ber_parser_init(). */
#define BER_OPT_CER 0x1u /* enforce CER length-minimality rules (X.690 10) */

/* Tag classes. */
enum {
    BER_CLASS_UNIVERSAL   = 0,
    BER_CLASS_APPLICATION = 1,
    BER_CLASS_CONTEXT     = 2,
    BER_CLASS_PRIVATE     = 3
};

/* Event types delivered to the callback. */
typedef enum {
    BER_EV_ENTER      = 1, /* constructed header complete; path includes it */
    BER_EV_LEAF_BEGIN = 2, /* primitive header complete; path includes leaf */
    BER_EV_VALUE      = 3, /* chunk of primitive content bytes */
    BER_EV_LEAF_END   = 4, /* primitive content complete */
    BER_EV_EXIT       = 5, /* container closed; path still includes it */
    BER_EV_ERROR      = 6  /* error; see ber_event.error */
} ber_event_type;

/* Error codes (ber_event.error / return values). */
enum {
    BER_OK = 0,
    BER_ERR_ABORTED,          /* callback requested abort */
    BER_ERR_TRUNCATED,        /* EOF inside header or definite content */
    BER_ERR_MISSING_EOC,      /* EOF with unterminated indefinite container */
    BER_ERR_UNEXPECTED_EOC,   /* EOC with no open indefinite container */
    BER_ERR_EOC_FORMAT,       /* universal tag 0 primitive, bad length form */
    BER_ERR_INDEF_PRIMITIVE,  /* indefinite length on primitive encoding */
    BER_ERR_RESERVED_LENGTH,  /* 0xFF length octet */
    BER_ERR_LENGTH_OVERFLOW,  /* >8 length octets */
    BER_ERR_TAG_OVERFLOW,     /* tag number exceeds 63 bits */
    BER_ERR_CONTENT_OVERFLOW, /* child TLV exceeds parent's declared length */
    BER_ERR_DEPTH,            /* nesting limit (recoverable; terminal if skip
                                 stack is also exhausted) */
    BER_ERR_CER               /* CER minimality violation */
};

/* One path component. Event paths run root -> innermost. */
typedef struct {
    uint8_t  cls;         /* BER_CLASS_* */
    uint8_t  constructed; /* always 1 for containers on the stack */
    uint64_t tag;
} ber_path_entry;

/*
 * Valid fields per event type (others are undefined; read only what the
 * event type provides):
 *   all:            type, offset, depth, path
 *   BER_EV_ERROR:   error
 *   BER_EV_VALUE:   data, data_len
 *   BER_EV_ENTER,
 *   BER_EV_LEAF_BEGIN: tag_class, constructed, indefinite, tag, length,
 *                      header_offset, header_size
 *   BER_EV_EXIT:    tag_class, constructed, indefinite, tag
 */
typedef struct {
    ber_event_type type;
    int            error;
    uint64_t       offset;   /* absolute stream offset of this event */
    const uint8_t *data;     /* BER_EV_VALUE: content bytes (not copied) */
    size_t         data_len; /* BER_EV_VALUE: chunk size */
    uint32_t       depth;    /* number of valid entries in path */
    const ber_path_entry *path; /* path[depth-1] is the innermost element */
    uint8_t  tag_class;
    uint8_t  constructed;
    uint8_t  indefinite;   /* indefinite-length form */
    uint64_t tag;
    uint64_t length;       /* declared content length (valid if !indefinite) */
    uint64_t header_offset;/* absolute offset of first header octet */
    uint64_t header_size;  /* tag + length octets */
} ber_event;

typedef struct ber_parser ber_parser;

/* Return non-zero to abort parsing (feed returns BER_ERR_ABORTED). */
typedef int (*ber_callback)(ber_parser *p, const ber_event *ev, void *user);

struct ber_parser {
    ber_callback cb;
    void        *user;
    uint32_t     flags;
    uint32_t     state;          /* ST_* in ber_parser.c */
    int          failed;         /* terminal error code, 0 while healthy */

    uint64_t     offset;         /* absolute offset of next byte to consume */

    /* Incremental header assembly. */
    uint8_t      hdr_buf[BER_MAX_HEADER];
    uint32_t     hdr_len;
    uint64_t     hdr_offset;     /* absolute offset of first header octet */
    uint8_t      h_cls;
    uint8_t      h_constructed;
    uint8_t      h_indefinite;
    uint8_t      h_len_long;     /* long-form length in use */
    uint64_t     h_tag;
    uint64_t     h_length;
    uint32_t     h_tag_octets;   /* high-tag-number octets seen */
    uint32_t     h_len_left;     /* long-form length octets remaining */

    /* Active primitive leaf (definite length only). */
    uint64_t     content_remaining;
    uint64_t     leaf_total;     /* header + content, billed to parent */
    uint8_t      leaf_cls;
    uint64_t     leaf_tag;

    /* Container stacks. */
    uint32_t     depth;          /* entries with full path info */
    uint32_t     sdepth;         /* overflow (skip-mode) entries */
    uint64_t     st_remaining[BER_MAX_DEPTH]; /* content bytes left, or BER_INDEF */
    uint64_t     st_total[BER_MAX_DEPTH];     /* own TLV size for parent billing */
    ber_path_entry path[BER_MAX_DEPTH + 1];   /* +1: active leaf slot */
    uint64_t     sk_remaining[BER_MAX_SKIP];
    uint64_t     sk_total[BER_MAX_SKIP];
    uint8_t      st_indef[BER_MAX_DEPTH];
    uint8_t      sk_indef[BER_MAX_SKIP];
};

/* Sentinel for st_remaining / sk_remaining of indefinite containers. */
#define BER_INDEF UINT64_MAX

/* Initialize a parser (struct may live on the stack; no allocation). */
void ber_parser_init(ber_parser *p, ber_callback cb, void *user, uint32_t flags);

/* Feed a chunk. Returns 0 on success, or a BER_ERR_* code on terminal
 * error (an BER_EV_ERROR event is delivered first). After a terminal
 * error all further feeds return the same code. */
int ber_parser_feed(ber_parser *p, const uint8_t *data, size_t len);

/* Signal end of stream. Returns BER_OK, BER_ERR_TRUNCATED or
 * BER_ERR_MISSING_EOC (an BER_EV_ERROR event is delivered first). */
int ber_parser_finish(ber_parser *p);

/* Human-readable error name. */
const char *ber_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* BER_PARSER_H */
