/*
 * smtpstream — incremental SMTP DATA / BDAT stream parser.
 *
 * The parser is a pure streaming state machine: it never buffers a whole
 * message and its per-connection state is a fixed-size struct (see
 * SMTP_STATE_LIMIT).  All message bytes are delivered through callbacks as
 * pointers into the caller's feed buffer (valid only for the duration of the
 * callback), so a consumer that needs to keep bytes must copy or persist
 * them itself.
 *
 * Offsets are absolute byte offsets inside the connection stream passed to
 * smtp_feed(), starting at 0 for the first byte ever fed to the parser.
 */
#ifndef SMTPSTREAM_SMTP_H
#define SMTPSTREAM_SMTP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SMTPSTREAM_VERSION_MAJOR 1
#define SMTPSTREAM_VERSION_MINOR 0
#define SMTPSTREAM_VERSION_PATCH 0

/* Hard contract for the acceptance gate: one connection state stays below 64 KiB. */
#define SMTP_STATE_LIMIT ((size_t)64 * 1024)

typedef enum smtp_status {
    SMTP_OK = 0,
    /* smtp_finish() found an open DATA message or a short BDAT chunk. */
    SMTP_ERR_TRUNCATED = 1,
    /* A BDAT command line has no decimal size or the size overflows uint64. */
    SMTP_ERR_BAD_BDAT = 2,
    /* Parser used incorrectly (NULL arguments / feed after finish). */
    SMTP_ERR_USAGE = 3
} smtp_status;

typedef enum smtp_mode {
    /* Full connection stream: command lines (DATA / BDAT / ...) plus data. */
    SMTP_MODE_STREAM = 0,
    /* Feed starts directly inside a DATA data section; after a dot
       terminator the next bytes start another DATA section (no commands). */
    SMTP_MODE_DATA_ONLY = 1
} smtp_mode;

typedef enum smtp_msg_kind {
    SMTP_MSG_DATA = 1,
    SMTP_MSG_BDAT = 2
} smtp_msg_kind;

typedef enum smtp_eol {
    SMTP_EOL_NONE = 0,
    SMTP_EOL_CRLF = 1,
    SMTP_EOL_LF = 2,
    SMTP_EOL_CR = 3
} smtp_eol;

/*
 * Metadata for one message.  The same struct pointer is passed to the
 * begin/end callbacks; its fields are filled as parsing progresses and are
 * final when on_message_end fires.  For a truncated message reported by
 * smtp_finish(), status is SMTP_ERR_TRUNCATED and marker_offset is
 * UINT64_MAX when no terminator dot was reached.
 */
typedef struct smtp_message {
    uint32_t index;          /* 0-based message index on this connection */
    int kind;                /* smtp_msg_kind */
    int status;              /* SMTP_OK or SMTP_ERR_TRUNCATED */
    uint64_t data_start;     /* first data byte offset (after command EOL / stream start) */
    uint64_t marker_offset;  /* DATA: offset of the terminating '.'; BDAT: UINT64_MAX */
    uint64_t end_offset;     /* exclusive offset after terminator EOL / final chunk */
    uint64_t body_len;       /* bytes delivered on the body channel */
    uint64_t decoded_len;    /* bytes delivered on the decoded channel */
    uint32_t chunk_count;    /* BDAT chunks belonging to this message (DATA: 1) */
    int terminator_eol;      /* smtp_eol of the DATA terminator / NONE for BDAT */
    unsigned eol_mask;       /* bit 1<<smtp_eol seen inside body/terminator */
} smtp_message;

/*
 * Data callbacks.  `data` points into the feed buffer (or a one-byte parser
 * scratch for a synthetic transparency dot) and is valid only during the
 * call.  body   = exact wire bytes of the data section
 *                (DATA includes every body line ending, excludes the '.')
 * decoded= DATA with exactly one leading dot removed from every line that
 *          was dot-stuffed on the wire (".." -> "."); BDAT equals body.
 */
typedef void (*smtp_body_fn)(void *user, const smtp_message *msg,
                             const uint8_t *data, size_t len);
typedef void (*smtp_decoded_fn)(void *user, const smtp_message *msg,
                                const uint8_t *data, size_t len);
typedef void (*smtp_message_begin_fn)(void *user, const smtp_message *msg);
typedef void (*smtp_message_end_fn)(void *user, const smtp_message *msg);
typedef void (*smtp_error_fn)(void *user, int code, uint64_t offset,
                              const char *detail);

typedef struct smtp_callbacks {
    smtp_body_fn on_body;
    smtp_decoded_fn on_decoded;
    smtp_message_begin_fn on_message_begin;
    smtp_message_end_fn on_message_end;
    smtp_error_fn on_error;
    void *user;
} smtp_callbacks;

typedef struct smtp_parser smtp_parser;

/* Allocates one parser for one connection.  Returns NULL on OOM. */
smtp_parser *smtp_new(const smtp_callbacks *callbacks, int mode);
void smtp_free(smtp_parser *parser);

/* Feeds an arbitrary chunk.  Always consumes all bytes; returns SMTP_OK or
 * SMTP_ERR_USAGE.  Protocol errors are delivered through on_error and the
 * parser stays resynchronised at line/chunk boundaries. */
int smtp_feed(smtp_parser *parser, const void *data, size_t len);

/* Signals end of connection stream.  Emits an end record for a message left
 * open by truncation and returns SMTP_ERR_TRUNCATED in that case. */
int smtp_finish(smtp_parser *parser);

/* Latched first protocol error (code/offset); SMTP_OK when none. */
int smtp_last_error(const smtp_parser *parser, uint64_t *offset);

/* Fixed per-connection state size in bytes (the parser struct, no payload
 * buffers are allocated by the library). */
size_t smtp_state_size(void);

const char *smtp_status_name(int code);
const char *smtp_eol_name(int eol);

#ifdef __cplusplus
}
#endif
#endif /* SMTPSTREAM_SMTP_H */
