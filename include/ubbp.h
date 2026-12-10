#ifndef UBBP_H
#define UBBP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UBBP_VERSION "1.0.0"
#define UBBP_SCHEMA "ubbp-report/1"

typedef enum ubbp_status {
    UBBP_OK = 0,
    UBBP_E_INVALID_ARGUMENT = 1,
    UBBP_E_NO_MEMORY = 2,
    UBBP_E_INVALID_UTF8 = 3,
    UBBP_E_TRUNCATED_UTF8 = 4,
    UBBP_E_CALLBACK_ABORT = 5
} ubbp_status;

typedef enum ubbp_direction {
    UBBP_DIR_UNKNOWN = 0,
    UBBP_DIR_LTR = 1,
    UBBP_DIR_RTL = 2,
    UBBP_DIR_AUTO = 3,
    UBBP_DIR_NEUTRAL = 4
} ubbp_direction;

typedef enum ubbp_bracket_kind {
    UBBP_BR_NONE = 0,
    UBBP_BR_ASCII_ROUND = 1,
    UBBP_BR_ASCII_SQUARE = 2,
    UBBP_BR_ASCII_CURLY = 3,
    UBBP_BR_FULLWIDTH_ROUND = 4,
    UBBP_BR_FULLWIDTH_SQUARE = 5,
    UBBP_BR_FULLWIDTH_CURLY = 6,
    UBBP_BR_FULLWIDTH_WHITE_ROUND = 7,
    UBBP_BR_BLACK_LENTICULAR = 8,
    UBBP_BR_TORTOISE_SHELL = 9,
    UBBP_BR_WHITE_LENTICULAR = 10,
    UBBP_BR_WHITE_TORTOISE = 11,
    UBBP_BR_SQUARE_TORTOISE = 12,
    UBBP_BR_CORNER = 13,
    UBBP_BR_WHITE_CORNER = 14,
    UBBP_BR_VERTICAL_CORNER = 15,
    UBBP_BR_VERTICAL_WHITE_CORNER = 16,
    UBBP_BR_ANGLE = 17,
    UBBP_BR_DOUBLE_ANGLE = 18,
    UBBP_BR_MATH_ANGLE = 19,
    UBBP_BR_MATH_DOUBLE_ANGLE = 20,
    UBBP_BR_MATH_WHITE_SQUARE = 21,
    UBBP_BR_MATH_TORTOISE = 22,
    UBBP_BR_MATH_FLATTENED_ROUND = 23,
    UBBP_BR_WHITE_CURLY = 24,
    UBBP_BR_WHITE_ROUND = 25,
    UBBP_BR_Z_NOTATION_IMAGE = 26,
    UBBP_BR_Z_NOTATION_RIGHT_IMAGE = 27,
    UBBP_BR_CURVED_ANGLE = 28,
    UBBP_BR_SMALL_ROUND = 29,
    UBBP_BR_SMALL_CURLY = 30,
    UBBP_BR_SMALL_TORTOISE = 31,
    UBBP_BR_GUILLEMET = 32,
    UBBP_BR_SINGLE_GUILLEMET = 33
} ubbp_bracket_kind;

typedef enum ubbp_event_type {
    UBBP_EVENT_PAIR = 1,
    UBBP_EVENT_ORPHAN = 2,
    UBBP_EVENT_CONTROL = 3,
    UBBP_EVENT_DIRECTION_RANGE = 4,
    UBBP_EVENT_DIAGNOSTIC = 5,
    UBBP_EVENT_FSI_RESOLUTION = 6
} ubbp_event_type;

typedef enum ubbp_orphan_role {
    UBBP_ORPHAN_OPEN = 1,
    UBBP_ORPHAN_CLOSE = 2
} ubbp_orphan_role;

typedef enum ubbp_control_category {
    UBBP_CTRL_CATEGORY_PUSH_FORMAT = 1,
    UBBP_CTRL_CATEGORY_PUSH_ISOLATE = 2,
    UBBP_CTRL_CATEGORY_POP_FORMAT = 3,
    UBBP_CTRL_CATEGORY_POP_ISOLATE = 4
} ubbp_control_category;

typedef enum ubbp_diagnostic_code {
    UBBP_DIAG_UNMATCHED_CLOSE = 1,
    UBBP_DIAG_MISMATCHED_BRACKET = 2,
    UBBP_DIAG_UNCLOSED_BRACKET = 3,
    UBBP_DIAG_UNMATCHED_PDF = 4,
    UBBP_DIAG_UNMATCHED_PDI = 5,
    UBBP_DIAG_UNCLOSED_CONTROL = 6,
    UBBP_DIAG_INVALID_UTF8 = 7,
    UBBP_DIAG_TRUNCATED_UTF8 = 8
} ubbp_diagnostic_code;

typedef struct ubbp_event {
    ubbp_event_type type;
    uint32_t id;
    uint32_t related_id;
    uint32_t codepoint;
    uint8_t kind;
    uint8_t role;
    uint8_t reason;
    uint8_t direction;
    uint8_t direction_before;
    uint8_t direction_after;
    uint64_t char_offset;
    uint64_t byte_offset;
    uint64_t end_char_offset;
    uint64_t end_byte_offset;
    uint64_t close_char_offset;
    uint64_t close_byte_offset;
    uint32_t stack_depth;
    const char *message;
} ubbp_event;

typedef int (*ubbp_event_callback)(void *user_data, const ubbp_event *event);

typedef struct ubbp_options {
    uint32_t struct_size;
    ubbp_direction base_direction;
} ubbp_options;

typedef struct ubbp_error {
    ubbp_status status;
    uint8_t diagnostic_code;
    uint64_t char_offset;
    uint64_t byte_offset;
    uint32_t codepoint;
    char message[96];
} ubbp_error;

typedef struct ubbp_parser ubbp_parser;

ubbp_options ubbp_options_default(void);
ubbp_parser *ubbp_parser_new(const ubbp_options *options);
void ubbp_parser_free(ubbp_parser *parser);

ubbp_status ubbp_feed(ubbp_parser *parser, const void *data, size_t length,
                      ubbp_event_callback callback, void *user_data);
ubbp_status ubbp_finish(ubbp_parser *parser, ubbp_event_callback callback,
                        void *user_data);

uint64_t ubbp_bytes_received(const ubbp_parser *parser);
uint64_t ubbp_code_points(const ubbp_parser *parser);
size_t ubbp_state_bytes(const ubbp_parser *parser);
const ubbp_error *ubbp_parser_error(const ubbp_parser *parser);

const char *ubbp_status_name(ubbp_status status);
const char *ubbp_direction_name(uint8_t direction);
const char *ubbp_bracket_name(uint8_t kind);
const char *ubbp_control_name(uint32_t codepoint);
const char *ubbp_diagnostic_name(uint8_t code);

#ifdef __cplusplus
}
#endif

#endif
