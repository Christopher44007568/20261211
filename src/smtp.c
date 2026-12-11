/*
 * smtpstream core: incremental SMTP DATA (RFC 5321 dot transparency) and
 * BDAT (RFC 3030 chunking) parser.  C11, no dynamic payload buffers.
 */
#include "smtpstream/smtp.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SMTP_U64_MAX UINT64_MAX

enum {
    ST_CMD_START = 0,   /* first byte of a command line */
    ST_CMD_NAME,        /* accumulating the command name token */
    ST_CMD_ARG,         /* accumulating argument tokens */
    ST_CMD_SKIP,       /* command line too long: ignore until EOL */
    ST_CMD_CR,         /* command line ended with CR, waiting for LF/replay */
    ST_DATA_START,     /* first byte of a DATA line */
    ST_DATA_DOT1,       /* one leading '.' held at line start */
    ST_DATA_DOT_CR,     /* terminator dot followed by CR */
    ST_DATA_BODY,       /* inside a DATA line (fast scan) */
    ST_DATA_BODY_CR,   /* body line CR emitted, pending LF/replay */
    ST_BDAT_PAYLOAD    /* consuming exactly the declared chunk bytes */
};

enum { CMD_UNKNOWN = 0, CMD_DATA = 1, CMD_BDAT = 2 };

struct smtp_parser {
    smtp_callbacks cb;
    int mode;
    int state;
    int finished;
    int finish_rc;
    uint64_t total;          /* bytes consumed by all feeds */

    uint32_t next_index;     /* index to assign to the next new message */
    smtp_message msg;
    int have_msg;            /* a message record is open (begin sent) */

    int err_code;
    uint64_t err_offset;

    /* Command line tokenizer (tiny fixed tokens; no line buffer). */
    char name_tok[16];
    uint8_t name_len;
    int cmd_kind;
    int name_too_long;

    char arg_tok[16];
    uint8_t arg_len;
    uint32_t arg_tokens;     /* completed argument tokens on this line */
    int arg_all_digits;
    uint64_t arg_number;
    int arg_overflow;

    uint64_t bdat_size;
    int bdat_size_valid;
    int bdat_last;
    int bdat_bad;
    int data_extra_arg;      /* DATA command carried arguments */
    uint64_t cmd_line_start;

    /* DATA dot lookahead */
    uint64_t dot_marker;
    uint8_t dot_scratch;

    /* BDAT payload framing */
    uint64_t bdat_remaining;
    int bdat_chunk_last;
};

static int lower_ascii(int c) { return (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c; }

static void emit_body(smtp_parser *p, const uint8_t *d, size_t n) {
    if (n == 0) return;
    p->msg.body_len += n;
    if (p->cb.on_body) p->cb.on_body(p->cb.user, &p->msg, d, n);
}

static void emit_decoded(smtp_parser *p, const uint8_t *d, size_t n) {
    if (n == 0) return;
    p->msg.decoded_len += n;
    if (p->cb.on_decoded) p->cb.on_decoded(p->cb.user, &p->msg, d, n);
}

static void report_error(smtp_parser *p, int code, uint64_t offset, const char *detail) {
    if (p->err_code == SMTP_OK) {
        p->err_code = code;
        p->err_offset = offset;
    }
    if (p->cb.on_error) p->cb.on_error(p->cb.user, code, offset, detail);
}

static void begin_message(smtp_parser *p, int kind, uint64_t data_start) {
    memset(&p->msg, 0, sizeof(p->msg));
    p->msg.index = p->next_index++;
    p->msg.kind = kind;
    p->msg.status = SMTP_OK;
    p->msg.data_start = data_start;
    p->msg.marker_offset = SMTP_U64_MAX;
    p->msg.terminator_eol = SMTP_EOL_NONE;
    p->have_msg = 1;
    if (p->cb.on_message_begin) p->cb.on_message_begin(p->cb.user, &p->msg);
}

static void end_data_message(smtp_parser *p, int eol, uint64_t end_offset) {
    p->msg.status = SMTP_OK;
    p->msg.terminator_eol = eol;
    p->msg.eol_mask |= (unsigned)(1u << eol);
    p->msg.marker_offset = p->dot_marker;
    p->msg.end_offset = end_offset;
    if (p->cb.on_message_end) p->cb.on_message_end(p->cb.user, &p->msg);
    p->have_msg = 0;
}

static void end_bdat_message(smtp_parser *p, uint64_t end_offset) {
    p->msg.status = SMTP_OK;
    p->msg.end_offset = end_offset;
    if (p->cb.on_message_end) p->cb.on_message_end(p->cb.user, &p->msg);
    p->have_msg = 0;
}

/* Close a message that never received its terminator / LAST chunk. */
static void abort_open_message(smtp_parser *p, uint64_t end_offset) {
    if (!p->have_msg) return;
    p->msg.status = SMTP_ERR_TRUNCATED;
    p->msg.end_offset = end_offset;
    if (p->msg.kind == SMTP_MSG_DATA) p->msg.marker_offset = p->dot_marker;
    if (p->cb.on_message_end) p->cb.on_message_end(p->cb.user, &p->msg);
    p->have_msg = 0;
    if (p->err_code == SMTP_OK) {
        p->err_code = SMTP_ERR_TRUNCATED;
        p->err_offset = end_offset;
    }
    report_error(p, SMTP_ERR_TRUNCATED, end_offset,
                 "stream ended before message termination");
}

static void reset_command_tokens(smtp_parser *p) {
    p->name_len = 0;
    p->name_tok[0] = '\0';
    p->cmd_kind = CMD_UNKNOWN;
    p->name_too_long = 0;
    p->arg_len = 0;
    p->arg_tok[0] = '\0';
    p->arg_tokens = 0;
    p->arg_all_digits = 1;
    p->arg_number = 0;
    p->arg_overflow = 0;
    p->bdat_size = 0;
    p->bdat_size_valid = 0;
    p->bdat_last = 0;
    p->bdat_bad = 0;
    p->data_extra_arg = 0;
}

static void classify_name(smtp_parser *p) {
    p->name_tok[p->name_len] = '\0';
    if (p->name_len == 4 && memcmp(p->name_tok, "data", 4) == 0) {
        p->cmd_kind = CMD_DATA;
    } else if (p->name_len == 4 && memcmp(p->name_tok, "bdat", 4) == 0) {
        p->cmd_kind = CMD_BDAT;
    } else {
        p->cmd_kind = CMD_UNKNOWN;
    }
}

/* Called when an argument token ends (whitespace or EOL). */
static void finish_arg_token(smtp_parser *p) {
    if (p->arg_len == 0) return;
    p->arg_tok[p->arg_len] = '\0';
    uint32_t tok = p->arg_tokens++;

    if (p->cmd_kind == CMD_DATA) {
        p->data_extra_arg = 1;
    } else if (p->cmd_kind == CMD_BDAT) {
        if (tok == 0) {
            if (!p->arg_all_digits || p->arg_overflow || p->arg_len == 0) {
                p->bdat_bad = 1;
                report_error(p, SMTP_ERR_BAD_BDAT, p->cmd_line_start,
                             "BDAT chunk size is not a decimal integer");
            } else {
                p->bdat_size = p->arg_number;
                p->bdat_size_valid = 1;
            }
        } else if (tok == 1) {
            if (p->arg_len == 4 && memcmp(p->arg_tok, "last", 4) == 0) {
                p->bdat_last = 1;
            } else {
                p->bdat_bad = 1;
                report_error(p, SMTP_ERR_BAD_BDAT, p->cmd_line_start,
                             "BDAT optional flag must be LAST");
            }
        } else {
            p->bdat_bad = 1;
            report_error(p, SMTP_ERR_BAD_BDAT, p->cmd_line_start,
                         "too many BDAT arguments");
        }
    }

    p->arg_len = 0;
    p->arg_tok[0] = '\0';
    p->arg_all_digits = 1;
    p->arg_number = 0;
    p->arg_overflow = 0;
}

static void arg_byte(smtp_parser *p, int c) {
    if (c >= '0' && c <= '9') {
        unsigned digit = (unsigned)(c - '0');
        if (p->arg_number > (SMTP_U64_MAX - digit) / 10) p->arg_overflow = 1;
        else p->arg_number = p->arg_number * 10 + digit;
        if (p->arg_len < sizeof(p->arg_tok) - 1)
            p->arg_tok[p->arg_len++] = (char)c;
    } else {
        p->arg_all_digits = 0;
        if (p->arg_len < sizeof(p->arg_tok) - 1)
            p->arg_tok[p->arg_len++] = (char)lower_ascii(c);
    }
}

/*
 * A command line's EOL has just been fully consumed; eol_end is the
 * absolute offset of the first byte after the line ending.  Performs the
 * DATA/BDAT transition or returns to command scanning.
 */
static void complete_command_line(smtp_parser *p, uint64_t eol_end) {
    if (p->state == ST_CMD_NAME) classify_name(p);
    if (p->state == ST_CMD_ARG || p->state == ST_CMD_CR) finish_arg_token(p);

    if (p->cmd_kind == CMD_DATA && !p->data_extra_arg && !p->name_too_long) {
        if (p->have_msg) abort_open_message(p, eol_end);
        begin_message(p, SMTP_MSG_DATA, eol_end);
        p->msg.chunk_count = 1;
        p->dot_marker = SMTP_U64_MAX;
        p->state = ST_DATA_START;
        reset_command_tokens(p);
        return;
    }

    if (p->cmd_kind == CMD_BDAT) {
        if (!p->bdat_size_valid || p->bdat_bad) {
            /* Malformed size token already reported; a missing size (bare
             * "BDAT" or only whitespace) is an error here. */
            if (!p->bdat_bad) {
                report_error(p, SMTP_ERR_BAD_BDAT, p->cmd_line_start,
                             "BDAT requires a decimal chunk size");
            }
            reset_command_tokens(p);
            p->state = ST_CMD_START;
            return;
        }
        if (!p->have_msg || p->msg.kind != SMTP_MSG_BDAT) {
            if (p->have_msg) abort_open_message(p, eol_end);
            begin_message(p, SMTP_MSG_BDAT, eol_end);
            p->msg.data_start = eol_end;
        }
        p->msg.chunk_count += 1;
        p->bdat_remaining = p->bdat_size;
        p->bdat_chunk_last = p->bdat_last;
        p->state = ST_BDAT_PAYLOAD;
        reset_command_tokens(p);
        if (p->bdat_remaining == 0) {
            if (p->bdat_chunk_last) end_bdat_message(p, eol_end);
            p->state = ST_CMD_START;
        }
        return;
    }

    reset_command_tokens(p);
    p->state = ST_CMD_START;
}

smtp_parser *smtp_new(const smtp_callbacks *callbacks, int mode) {
    smtp_parser *p = (smtp_parser *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    if (callbacks) p->cb = *callbacks;
    p->mode = (mode == SMTP_MODE_DATA_ONLY) ? SMTP_MODE_DATA_ONLY : SMTP_MODE_STREAM;
    p->err_code = SMTP_OK;
    p->dot_marker = SMTP_U64_MAX;
    if (p->mode == SMTP_MODE_DATA_ONLY) {
        p->state = ST_DATA_START;
    } else {
        p->state = ST_CMD_START;
    }
    return p;
}

void smtp_free(smtp_parser *p) { free(p); }

size_t smtp_state_size(void) { return sizeof(smtp_parser); }

const char *smtp_status_name(int code) {
    switch (code) {
    case SMTP_OK: return "OK";
    case SMTP_ERR_TRUNCATED: return "TRUNCATED_STREAM";
    case SMTP_ERR_BAD_BDAT: return "BAD_BDAT_COMMAND";
    case SMTP_ERR_USAGE: return "USAGE_ERROR";
    default: return "UNKNOWN";
    }
}

const char *smtp_eol_name(int eol) {
    switch (eol) {
    case SMTP_EOL_CRLF: return "crlf";
    case SMTP_EOL_LF: return "lf";
    case SMTP_EOL_CR: return "cr";
    default: return "none";
    }
}

int smtp_last_error(const smtp_parser *p, uint64_t *offset) {
    if (!p) return SMTP_ERR_USAGE;
    if (offset) *offset = p->err_offset;
    return p->err_code;
}

/* Resolve a command line whose final token/CR is still pending at EOF. */
static void finish_pending_command(smtp_parser *p) {
    if (p->state == ST_CMD_NAME) {
        classify_name(p);
        complete_command_line(p, p->total);
    } else if (p->state == ST_CMD_ARG) {
        finish_arg_token(p);
        complete_command_line(p, p->total);
    } else if (p->state == ST_CMD_CR) {
        complete_command_line(p, p->total);
    } else if (p->state == ST_CMD_SKIP) {
        reset_command_tokens(p);
        p->state = ST_CMD_START;
    }
}

int smtp_finish(smtp_parser *p) {
    if (!p) return SMTP_ERR_USAGE;
    if (p->finished) return p->finish_rc;
    p->finished = 1;

    finish_pending_command(p);

    /* A body CR left pending at EOF is a lone-CR line ending. */
    if (p->state == ST_DATA_BODY_CR) {
        p->msg.eol_mask |= (unsigned)(1u << SMTP_EOL_CR);
    }

    if (p->state == ST_DATA_DOT_CR) {
        /* File/stream ends right after the dot's CR: a lone-CR terminator. */
        end_data_message(p, SMTP_EOL_CR, p->total);
        p->state = (p->mode == SMTP_MODE_DATA_ONLY) ? ST_DATA_START : ST_CMD_START;
    }

    /* Any message still open (DATA without dot terminator, a short BDAT
     * chunk, or a non-LAST BDAT chunk awaiting its next command) is a
     * truncation at the end of the connection stream. */
    abort_open_message(p, p->total);

    p->finish_rc = p->err_code;
    return p->finish_rc;
}

int smtp_feed(smtp_parser *p, const void *buffer, size_t len) {
    if (!p) return SMTP_ERR_USAGE;
    if (p->finished) return SMTP_ERR_USAGE;
    if (len == 0) return SMTP_OK;
    if (!buffer) return SMTP_ERR_USAGE;

    const uint8_t *data = (const uint8_t *)buffer;
    size_t i = 0;

    while (i < len) {
        uint64_t off = p->total + (uint64_t)i;
        int c = data[i];

        switch (p->state) {
        case ST_CMD_START: {
            if (c == ' ' || c == '\t') { i++; break; }
            p->cmd_line_start = off;
            reset_command_tokens(p);
            p->name_tok[0] = (char)lower_ascii(c);
            p->name_len = 1;
            p->state = ST_CMD_NAME;
            i++;
            break;
        }
        case ST_CMD_NAME: {
            if (c == ' ' || c == '\t') {
                classify_name(p);
                p->state = ST_CMD_ARG;
                i++;
            } else if (c == '\n') {
                classify_name(p);
                i++;
                complete_command_line(p, p->total + (uint64_t)i);
            } else if (c == '\r') {
                classify_name(p);
                p->state = ST_CMD_CR;
                i++;
            } else if (p->name_len < sizeof(p->name_tok) - 1) {
                p->name_tok[p->name_len++] = (char)lower_ascii(c);
                i++;
            } else {
                p->name_too_long = 1;
                p->cmd_kind = CMD_UNKNOWN;
                p->state = ST_CMD_SKIP;
                i++;
            }
            break;
        }
        case ST_CMD_ARG: {
            if (c == ' ' || c == '\t') {
                finish_arg_token(p);
                i++;
            } else if (c == '\n') {
                finish_arg_token(p);
                i++;
                complete_command_line(p, p->total + (uint64_t)i);
            } else if (c == '\r') {
                finish_arg_token(p);
                p->state = ST_CMD_CR;
                i++;
            } else {
                arg_byte(p, c);
                i++;
            }
            break;
        }
        case ST_CMD_SKIP: {
            if (c == '\n') {
                i++;
                reset_command_tokens(p);
                p->state = ST_CMD_START;
            } else if (c == '\r') {
                p->state = ST_CMD_CR;
                i++;
            } else {
                i++;
            }
            break;
        }
        case ST_CMD_CR: {
            if (c == '\n') {
                i++;
                complete_command_line(p, p->total + (uint64_t)i);
            } else {
                /* Lone CR is the line ending; replay this byte in the new line. */
                complete_command_line(p, off);
            }
            break;
        }
        case ST_DATA_START: {
            /* In DATA_ONLY mode a new section starts at the first byte
             * after the previous terminator; begin the record lazily so a
             * stream ending exactly on a terminator yields no empty message. */
            if (!p->have_msg) {
                begin_message(p, SMTP_MSG_DATA, off);
                p->msg.chunk_count = 1;
                p->dot_marker = SMTP_U64_MAX;
            }
            if (c == '.') {
                p->dot_marker = off;
                p->state = ST_DATA_DOT1;
                i++;
            } else if (c == '\n') {
                emit_body(p, data + i, 1);
                emit_decoded(p, data + i, 1);
                p->msg.eol_mask |= (unsigned)(1u << SMTP_EOL_LF);
                i++;
            } else if (c == '\r') {
                emit_body(p, data + i, 1);
                emit_decoded(p, data + i, 1);
                p->state = ST_DATA_BODY_CR;
                i++;
            } else {
                p->state = ST_DATA_BODY;
            }
            break;
        }
        case ST_DATA_DOT1: {
            if (c == '.') {
                /* Stuffed line "..": wire keeps both dots, decoded drops one. */
                p->dot_scratch = '.';
                emit_body(p, &p->dot_scratch, 1);
                emit_body(p, data + i, 1);
                emit_decoded(p, data + i, 1);
                p->dot_marker = SMTP_U64_MAX;
                p->state = ST_DATA_BODY;
                i++;
            } else if (c == '\r') {
                p->state = ST_DATA_DOT_CR;
                i++;
            } else if (c == '\n') {
                uint64_t end = p->total + (uint64_t)(i + 1);
                i++;
                end_data_message(p, SMTP_EOL_LF, end);
                if (p->mode == SMTP_MODE_DATA_ONLY) {
                    p->state = ST_DATA_START;
                } else {
                    reset_command_tokens(p);
                    p->state = ST_CMD_START;
                }
            } else {
                /* A single leading dot followed by more content is passed
                 * through unchanged (no transparency dot to remove). */
                p->dot_scratch = '.';
                emit_body(p, &p->dot_scratch, 1);
                emit_decoded(p, &p->dot_scratch, 1);
                emit_body(p, data + i, 1);
                emit_decoded(p, data + i, 1);
                p->dot_marker = SMTP_U64_MAX;
                p->state = ST_DATA_BODY;
                i++;
            }
            break;
        }
        case ST_DATA_DOT_CR: {
            if (c == '\n') {
                uint64_t end = p->total + (uint64_t)(i + 1);
                i++;
                end_data_message(p, SMTP_EOL_CRLF, end);
                if (p->mode == SMTP_MODE_DATA_ONLY) {
                    p->state = ST_DATA_START;
                } else {
                    reset_command_tokens(p);
                    p->state = ST_CMD_START;
                }
            } else {
                /* Lone-CR terminator ".\r"; current byte starts next phase. */
                uint64_t end = off;
                end_data_message(p, SMTP_EOL_CR, end);
                if (p->mode == SMTP_MODE_DATA_ONLY) {
                    p->state = ST_DATA_START;
                } else {
                    reset_command_tokens(p);
                    p->state = ST_CMD_START;
                }
            }
            break;
        }
        case ST_DATA_BODY: {
            const uint8_t *nl = memchr(data + i, '\n', len - i);
            const uint8_t *cr = memchr(data + i, '\r', len - i);
            size_t nl_pos = nl ? (size_t)(nl - data) : len;
            size_t cr_pos = cr ? (size_t)(cr - data) : len;
            size_t eol = nl_pos < cr_pos ? nl_pos : cr_pos;
            if (eol == len) {
                emit_body(p, data + i, len - i);
                emit_decoded(p, data + i, len - i);
                i = len;
            } else {
                if (eol > i) {
                    emit_body(p, data + i, eol - i);
                    emit_decoded(p, data + i, eol - i);
                }
                if (data[eol] == '\n') {
                    emit_body(p, data + eol, 1);
                    emit_decoded(p, data + eol, 1);
                    p->msg.eol_mask |= (unsigned)(1u << SMTP_EOL_LF);
                    i = eol + 1;
                    p->state = ST_DATA_START;
                } else {
                    emit_body(p, data + eol, 1);
                    emit_decoded(p, data + eol, 1);
                    i = eol + 1;
                    p->state = ST_DATA_BODY_CR;
                }
            }
            break;
        }
        case ST_DATA_BODY_CR: {
            if (c == '\n') {
                emit_body(p, data + i, 1);
                emit_decoded(p, data + i, 1);
                p->msg.eol_mask |= (unsigned)(1u << SMTP_EOL_CRLF);
                i++;
                p->state = ST_DATA_START;
            } else {
                /* Lone CR ended the body line; replay at line start. */
                p->msg.eol_mask |= (unsigned)(1u << SMTP_EOL_CR);
                p->state = ST_DATA_START;
            }
            break;
        }
        case ST_BDAT_PAYLOAD: {
            size_t avail = len - i;
            uint64_t take64 = p->bdat_remaining < (uint64_t)avail
                                  ? p->bdat_remaining
                                  : (uint64_t)avail;
            size_t take = (size_t)take64;
            emit_body(p, data + i, take);
            emit_decoded(p, data + i, take);
            p->bdat_remaining -= take64;
            i += take;
            if (p->bdat_remaining == 0) {
                uint64_t end = p->total + (uint64_t)i;
                if (p->bdat_chunk_last) {
                    end_bdat_message(p, end);
                    p->state = ST_CMD_START;
                    reset_command_tokens(p);
                } else {
                    p->state = ST_CMD_START;
                    reset_command_tokens(p);
                }
            }
            break;
        }
        default:
            p->state = ST_CMD_START;
            break;
        }
    }

    p->total += len;
    return SMTP_OK;
}
