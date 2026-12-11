#include "ber_parser.h"

#include <string.h>

/* Parser states. */
enum {
    ST_TAG = 0,      /* expecting first identifier octet */
    ST_TAG_HIGH,     /* inside high-tag-number form */
    ST_LEN_FIRST,    /* expecting first length octet */
    ST_LEN_LONG,     /* inside long-form length */
    ST_CONTENT       /* inside definite-length primitive content */
};

const char *ber_strerror(int err)
{
    switch (err) {
    case BER_OK:                  return "ok";
    case BER_ERR_ABORTED:         return "aborted by callback";
    case BER_ERR_TRUNCATED:       return "truncated input";
    case BER_ERR_MISSING_EOC:     return "missing end-of-contents";
    case BER_ERR_UNEXPECTED_EOC:  return "unexpected end-of-contents";
    case BER_ERR_EOC_FORMAT:      return "malformed end-of-contents";
    case BER_ERR_INDEF_PRIMITIVE: return "indefinite length on primitive";
    case BER_ERR_RESERVED_LENGTH: return "reserved length octet 0xFF";
    case BER_ERR_LENGTH_OVERFLOW: return "too many length octets";
    case BER_ERR_TAG_OVERFLOW:    return "tag number too large";
    case BER_ERR_CONTENT_OVERFLOW:return "content exceeds container length";
    case BER_ERR_DEPTH:           return "nesting too deep";
    case BER_ERR_CER:             return "CER minimality violation";
    default:                      return "unknown error";
    }
}

void ber_parser_init(ber_parser *p, ber_callback cb, void *user, uint32_t flags)
{
    memset(p, 0, sizeof(*p));
    p->cb    = cb;
    p->user  = user;
    p->flags = flags;
    p->state = ST_TAG;
}

/* Deliver an event; convert callback abort into BER_ERR_ABORTED. */
static int emit(ber_parser *p, ber_event *ev)
{
    if (p->cb && p->cb(p, ev, p->user)) {
        p->failed = BER_ERR_ABORTED;
        return BER_ERR_ABORTED;
    }
    return 0;
}

/* Deliver a terminal error event and latch the failure. */
static int faild(ber_parser *p, int err, uint64_t offset, uint32_t depth)
{
    ber_event ev;
    ev.type   = BER_EV_ERROR;
    ev.error  = err;
    ev.offset = offset;
    ev.depth  = depth;
    ev.path   = p->path;
    if (p->cb)
        p->cb(p, &ev, p->user);
    p->failed = err;
    return err;
}

static int fail(ber_parser *p, int err, uint64_t offset)
{
    return faild(p, err, offset, p->depth);
}

static void fill_header_event(ber_parser *p, ber_event *ev, ber_event_type t)
{
    ev->type          = t;
    ev->offset        = p->hdr_offset;
    ev->tag_class     = p->h_cls;
    ev->constructed   = p->h_constructed;
    ev->indefinite    = p->h_indefinite;
    ev->tag           = p->h_tag;
    ev->length        = p->h_length;
    ev->header_offset = p->hdr_offset;
    ev->header_size   = p->hdr_len;
    ev->path          = p->path;
}

/*
 * Bill a completed child TLV of total size `sz` to the enclosing
 * containers, popping (and reporting EXIT for) any definite container
 * whose content is now fully consumed. Skip-stack levels are billed
 * silently; main-stack levels produce events.
 */
static int bill(ber_parser *p, uint64_t sz)
{
    for (;;) {
        if (p->sdepth > 0) {
            uint32_t t = p->sdepth - 1;
            if (p->sk_indef[t]) {
                p->sk_total[t] += sz;
                return 0;
            }
            if (sz > p->sk_remaining[t])
                return fail(p, BER_ERR_CONTENT_OVERFLOW, p->offset);
            p->sk_remaining[t] -= sz;
            p->sk_total[t]     += sz;
            if (p->sk_remaining[t] > 0)
                return 0;
            sz = p->sk_total[t];
            p->sdepth--;
            continue;
        }
        if (p->depth > 0) {
            uint32_t t = p->depth - 1;
            if (p->st_indef[t]) {
                p->st_total[t] += sz;
                return 0;
            }
            if (sz > p->st_remaining[t])
                return fail(p, BER_ERR_CONTENT_OVERFLOW, p->offset);
            p->st_remaining[t] -= sz;
            p->st_total[t]     += sz;
            if (p->st_remaining[t] > 0)
                return 0;
            {
                ber_event ev;
                sz = p->st_total[t];
                ev.type    = BER_EV_EXIT;
                ev.offset  = p->offset;
                ev.depth   = p->depth;
                ev.path    = p->path;
                ev.tag_class   = p->path[t].cls;
                ev.constructed = 1;
                ev.indefinite = 0;
                ev.tag         = p->path[t].tag;
                p->depth--;
                if (emit(p, &ev))
                    return p->failed;
            }
            continue;
        }
        return 0; /* top-level object complete */
    }
}

static void reset_header(ber_parser *p)
{
    p->hdr_len       = 0;
    p->h_tag         = 0;
    p->h_length      = 0;
    p->h_tag_octets  = 0;
    p->h_len_left    = 0;
    p->h_cls         = 0;
    p->h_constructed = 0;
    p->h_indefinite  = 0;
    p->h_len_long    = 0;
    p->state         = ST_TAG;
}

/* Handle end-of-contents (00 00). */
static int handle_eoc(ber_parser *p)
{
    uint64_t sz;

    if (p->sdepth > 0) {
        uint32_t t = p->sdepth - 1;
        if (!p->sk_indef[t])
            return fail(p, BER_ERR_UNEXPECTED_EOC, p->hdr_offset);
        sz = p->sk_total[t] + 2; /* + EOC itself */
        p->sdepth--;
        reset_header(p);
        return bill(p, sz);
    }
    if (p->depth > 0 && p->st_indef[p->depth - 1]) {
        ber_event ev;
        uint32_t t = p->depth - 1;
        sz = p->st_total[t] + 2;
        ev.type        = BER_EV_EXIT;
        ev.offset      = p->offset; /* just past the EOC octets */
        ev.depth       = p->depth;
        ev.path        = p->path;
        ev.tag_class   = p->path[t].cls;
        ev.constructed = 1;
        ev.indefinite  = 1;
        ev.tag         = p->path[t].tag;
        p->depth--;
        reset_header(p);
        if (emit(p, &ev))
            return p->failed;
        return bill(p, sz);
    }
    return fail(p, BER_ERR_UNEXPECTED_EOC, p->hdr_offset);
}

/* A complete tag+length header has been assembled; act on it. */
static int header_complete(ber_parser *p)
{
    uint64_t hdr_size = p->hdr_len;

    /* End-of-contents: universal, primitive, tag 0, length 0. */
    if (p->h_cls == BER_CLASS_UNIVERSAL && p->h_tag == 0 && !p->h_constructed) {
        if (p->h_indefinite || p->h_length != 0)
            return fail(p, BER_ERR_EOC_FORMAT, p->hdr_offset);
        return handle_eoc(p);
    }

    if (p->h_constructed) {
        if (p->sdepth > 0) {
            /* Already skipping: track structure only. */
            if (p->sdepth == BER_MAX_SKIP)
                return fail(p, BER_ERR_DEPTH, p->hdr_offset);
            p->sk_indef[p->sdepth]     = p->h_indefinite;
            p->sk_remaining[p->sdepth] = p->h_indefinite ? BER_INDEF : p->h_length;
            p->sk_total[p->sdepth]     = hdr_size;
            p->sdepth++;
        } else if (p->depth == BER_MAX_DEPTH) {
            /* Path stack full: report once, keep parsing silently so the
             * objects after this subtree are not disturbed. */
            ber_event ev;
            ev.type   = BER_EV_ERROR;
            ev.error  = BER_ERR_DEPTH;
            ev.offset = p->hdr_offset;
            ev.depth  = p->depth;
            ev.path   = p->path;
            if (p->cb)
                p->cb(p, &ev, p->user);
            p->sk_indef[0]     = p->h_indefinite;
            p->sk_remaining[0] = p->h_indefinite ? BER_INDEF : p->h_length;
            p->sk_total[0]     = hdr_size;
            p->sdepth          = 1;
        } else {
            ber_event ev;
            uint32_t d = p->depth;
            p->st_indef[d]     = p->h_indefinite;
            p->st_remaining[d] = p->h_indefinite ? BER_INDEF : p->h_length;
            p->st_total[d]     = hdr_size;
            p->path[d].cls         = p->h_cls;
            p->path[d].constructed = 1;
            p->path[d].tag         = p->h_tag;
            p->depth = d + 1;
            fill_header_event(p, &ev, BER_EV_ENTER);
            ev.depth = p->depth;
            reset_header(p);
            if (emit(p, &ev))
                return p->failed;
            return 0;
        }
        reset_header(p);
        return 0;
    }

    /* Primitive. */
    if (p->h_indefinite)
        return fail(p, BER_ERR_INDEF_PRIMITIVE, p->hdr_offset);

    p->leaf_total        = hdr_size + p->h_length;
    p->content_remaining = p->h_length;
    p->leaf_cls          = p->h_cls;
    p->leaf_tag          = p->h_tag;

    if (p->sdepth == 0) {
        ber_event ev;
        p->path[p->depth].cls         = p->h_cls;
        p->path[p->depth].constructed = 0;
        p->path[p->depth].tag         = p->h_tag;
        fill_header_event(p, &ev, BER_EV_LEAF_BEGIN);
        ev.depth = p->depth + 1;
        if (emit(p, &ev))
            return p->failed;
    }

    if (p->h_length == 0) {
        uint64_t total = p->leaf_total;
        if (p->sdepth == 0) {
            ber_event ev;
            ev.type  = BER_EV_LEAF_END;
            ev.offset = p->offset;
            ev.depth = p->depth + 1;
            ev.path  = p->path;
            if (emit(p, &ev))
                return p->failed;
        }
        reset_header(p);
        return bill(p, total);
    }

    p->hdr_len = 0; /* header consumed; content state owns the stream now */
    p->state   = ST_CONTENT;
    return 0;
}

/* Consume one header octet. Returns 0, or a terminal error code. */
static int header_byte(ber_parser *p, uint8_t b)
{
    switch (p->state) {
    case ST_TAG:
        p->hdr_offset    = p->offset - 1;
        p->h_cls         = (uint8_t)(b >> 6);
        p->h_constructed = (uint8_t)((b >> 5) & 1);
        if ((b & 0x1F) != 0x1F) {
            p->h_tag  = b & 0x1F;
            p->state  = ST_LEN_FIRST;
        } else {
            p->h_tag        = 0;
            p->h_tag_octets = 0;
            p->state        = ST_TAG_HIGH;
        }
        return 0;

    case ST_TAG_HIGH:
        p->h_tag_octets++;
        if (p->h_tag_octets > 9 || p->h_tag > (UINT64_MAX >> 7))
            return fail(p, BER_ERR_TAG_OVERFLOW, p->offset - 1);
        p->h_tag = (p->h_tag << 7) | (b & 0x7F);
        if (!(b & 0x80))
            p->state = ST_LEN_FIRST;
        return 0;

    case ST_LEN_FIRST:
        if (b < 0x80) {
            p->h_length = b;
            return header_complete(p);
        }
        if (b == 0x80) {
            p->h_indefinite = 1;
            return header_complete(p);
        }
        if (b == 0xFF)
            return fail(p, BER_ERR_RESERVED_LENGTH, p->offset - 1);
        p->h_len_left = b & 0x7F;
        if (p->h_len_left > 8)
            return fail(p, BER_ERR_LENGTH_OVERFLOW, p->offset - 1);
        p->h_len_long = 1;
        p->h_length   = 0;
        p->state      = ST_LEN_LONG;
        return 0;

    case ST_LEN_LONG:
        if (p->h_len_long == 1 && (p->flags & BER_OPT_CER)) {
            /* CER: long form only above 127, minimally encoded. */
            if (b == 0)
                return fail(p, BER_ERR_CER, p->offset - 1);
            p->h_len_long = 2;
        }
        p->h_length = (p->h_length << 8) | b;
        if (--p->h_len_left == 0) {
            if ((p->flags & BER_OPT_CER) && p->h_length < 128)
                return fail(p, BER_ERR_CER, p->offset - 1);
            return header_complete(p);
        }
        return 0;

    default:
        return fail(p, BER_ERR_ABORTED, p->offset - 1); /* unreachable */
    }
}

int ber_parser_feed(ber_parser *p, const uint8_t *data, size_t len)
{
    size_t i = 0;

    if (p->failed)
        return p->failed;

    while (i < len) {
        if (p->state == ST_CONTENT) {
            /* Bulk path: hand content bytes straight to the callback. */
            uint64_t avail = len - i;
            uint64_t n = p->content_remaining < avail ? p->content_remaining
                                                      : avail;
            if (p->sdepth == 0) {
                ber_event ev;
                ev.type     = BER_EV_VALUE;
                ev.offset   = p->offset;
                ev.data     = data + i;
                ev.data_len = (size_t)n;
                ev.depth    = p->depth + 1;
                ev.path     = p->path;
                if (emit(p, &ev))
                    return p->failed;
            }
            p->offset            += n;
            i                    += (size_t)n;
            p->content_remaining -= n;
            if (p->content_remaining == 0) {
                uint64_t total = p->leaf_total;
                if (p->sdepth == 0) {
                    ber_event ev;
                    ev.type   = BER_EV_LEAF_END;
                    ev.offset = p->offset;
                    ev.depth  = p->depth + 1;
                    ev.path   = p->path;
                    if (emit(p, &ev))
                        return p->failed;
                }
                reset_header(p);
                if (bill(p, total))
                    return p->failed;
            }
            continue;
        }

        /* Header states: one byte at a time. */
        {
            uint8_t b = data[i++];
            p->offset++;
            if (p->hdr_len < BER_MAX_HEADER)
                p->hdr_buf[p->hdr_len] = b;
            p->hdr_len++;
            if (header_byte(p, b))
                return p->failed;
        }
    }
    return 0;
}

int ber_parser_finish(ber_parser *p)
{
    uint32_t k;
    int has_indef = 0;

    if (p->failed)
        return p->failed;

    if (p->state != ST_TAG)
        /* Mid-content truncation belongs to the active leaf; mid-header
         * truncation belongs to the enclosing container. */
        return faild(p, BER_ERR_TRUNCATED, p->offset,
                     p->state == ST_CONTENT ? p->depth + 1 : p->depth);

    for (k = 0; k < p->depth; k++)
        if (p->st_indef[k])
            has_indef = 1;
    for (k = 0; k < p->sdepth; k++)
        if (p->sk_indef[k])
            has_indef = 1;

    if (p->depth > 0 || p->sdepth > 0)
        return fail(p, has_indef ? BER_ERR_MISSING_EOC : BER_ERR_TRUNCATED,
                    p->offset);

    return BER_OK;
}
