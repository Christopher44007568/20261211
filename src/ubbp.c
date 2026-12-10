#include "ubbp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ubbp_generated_tables.h"

typedef struct ubbp_bracket_frame {
    uint64_t char_offset;
    uint64_t byte_offset;
    uint8_t kind;
    uint8_t direction;
} ubbp_bracket_frame;

typedef struct ubbp_control_frame {
    uint32_t id;
    uint32_t codepoint;
    uint8_t category;
    uint8_t direction;
    uint8_t before_direction;
    uint64_t char_offset;
    uint64_t byte_offset;
} ubbp_control_frame;

struct ubbp_parser {
    ubbp_options options;
    ubbp_error error;
    uint64_t bytes_received;
    uint64_t code_points;
    int finished;

    uint8_t utf8_need;
    uint8_t utf8_seen;
    uint32_t utf8_value;
    uint32_t utf8_minimum;
    uint64_t utf8_start_char;
    uint64_t utf8_start_byte;

    ubbp_bracket_frame *brackets;
    size_t bracket_length;
    size_t bracket_capacity;

    ubbp_control_frame *controls;
    size_t control_length;
    size_t control_capacity;
    uint32_t pending_fsi;

    int have_direction_run;
    uint8_t run_direction;
    uint64_t run_start_char;
    uint64_t run_start_byte;

    uint32_t pair_id;
    uint32_t orphan_id;
    uint32_t control_id;
    uint32_t range_id;
    uint32_t diagnostic_id;
    uint32_t resolution_id;
};

ubbp_options ubbp_options_default(void) {
    ubbp_options options;
    memset(&options, 0, sizeof(options));
    options.struct_size = (uint32_t)sizeof(options);
    options.base_direction = UBBP_DIR_LTR;
    return options;
}

ubbp_parser *ubbp_parser_new(const ubbp_options *options) {
    ubbp_options defaults = ubbp_options_default();
    if (options != NULL) {
        if (options->struct_size != 0 && options->struct_size < sizeof(ubbp_options)) {
            return NULL;
        }
        defaults = *options;
        if (defaults.base_direction == UBBP_DIR_UNKNOWN) {
            defaults.base_direction = UBBP_DIR_LTR;
        }
        if (defaults.base_direction != UBBP_DIR_LTR &&
            defaults.base_direction != UBBP_DIR_RTL &&
            defaults.base_direction != UBBP_DIR_AUTO &&
            defaults.base_direction != UBBP_DIR_NEUTRAL) {
            return NULL;
        }
    }

    ubbp_parser *parser = calloc(1, sizeof(*parser));
    if (parser == NULL) {
        return NULL;
    }
    parser->options = defaults;
    parser->error.status = UBBP_OK;
    return parser;
}

void ubbp_parser_free(ubbp_parser *parser) {
    if (parser == NULL) {
        return;
    }
    free(parser->brackets);
    free(parser->controls);
    free(parser);
}

uint64_t ubbp_bytes_received(const ubbp_parser *parser) {
    return parser == NULL ? 0 : parser->bytes_received;
}

uint64_t ubbp_code_points(const ubbp_parser *parser) {
    return parser == NULL ? 0 : parser->code_points;
}

size_t ubbp_state_bytes(const ubbp_parser *parser) {
    if (parser == NULL) {
        return 0;
    }
    size_t total = sizeof(*parser);
    total += parser->bracket_capacity * sizeof(ubbp_bracket_frame);
    total += parser->control_capacity * sizeof(ubbp_control_frame);
    return total;
}

const ubbp_error *ubbp_parser_error(const ubbp_parser *parser) {
    return parser == NULL ? NULL : &parser->error;
}

const char *ubbp_status_name(ubbp_status status) {
    switch (status) {
    case UBBP_OK:
        return "ok";
    case UBBP_E_INVALID_ARGUMENT:
        return "invalid_argument";
    case UBBP_E_NO_MEMORY:
        return "no_memory";
    case UBBP_E_INVALID_UTF8:
        return "invalid_utf8";
    case UBBP_E_TRUNCATED_UTF8:
        return "truncated_utf8";
    case UBBP_E_CALLBACK_ABORT:
        return "callback_abort";
    }
    return "unknown";
}

const char *ubbp_direction_name(uint8_t direction) {
    switch ((ubbp_direction)direction) {
    case UBBP_DIR_LTR:
        return "ltr";
    case UBBP_DIR_RTL:
        return "rtl";
    case UBBP_DIR_AUTO:
        return "auto";
    case UBBP_DIR_NEUTRAL:
        return "neutral";
    case UBBP_DIR_UNKNOWN:
        break;
    }
    return "unknown";
}

const char *ubbp_bracket_name(uint8_t kind) {
    switch ((ubbp_bracket_kind)kind) {
    case UBBP_BR_ASCII_ROUND: return "ascii_round";
    case UBBP_BR_ASCII_SQUARE: return "ascii_square";
    case UBBP_BR_ASCII_CURLY: return "ascii_curly";
    case UBBP_BR_FULLWIDTH_ROUND: return "fullwidth_round";
    case UBBP_BR_FULLWIDTH_SQUARE: return "fullwidth_square";
    case UBBP_BR_FULLWIDTH_CURLY: return "fullwidth_curly";
    case UBBP_BR_FULLWIDTH_WHITE_ROUND: return "fullwidth_white_round";
    case UBBP_BR_BLACK_LENTICULAR: return "black_lenticular";
    case UBBP_BR_TORTOISE_SHELL: return "tortoise_shell";
    case UBBP_BR_WHITE_LENTICULAR: return "white_lenticular";
    case UBBP_BR_WHITE_TORTOISE: return "white_tortoise";
    case UBBP_BR_SQUARE_TORTOISE: return "square_tortoise";
    case UBBP_BR_CORNER: return "corner";
    case UBBP_BR_WHITE_CORNER: return "white_corner";
    case UBBP_BR_VERTICAL_CORNER: return "vertical_corner";
    case UBBP_BR_VERTICAL_WHITE_CORNER: return "vertical_white_corner";
    case UBBP_BR_ANGLE: return "angle";
    case UBBP_BR_DOUBLE_ANGLE: return "double_angle";
    case UBBP_BR_MATH_ANGLE: return "math_angle";
    case UBBP_BR_MATH_DOUBLE_ANGLE: return "math_double_angle";
    case UBBP_BR_MATH_WHITE_SQUARE: return "math_white_square";
    case UBBP_BR_MATH_TORTOISE: return "math_tortoise";
    case UBBP_BR_MATH_FLATTENED_ROUND: return "math_flattened_round";
    case UBBP_BR_WHITE_CURLY: return "white_curly";
    case UBBP_BR_WHITE_ROUND: return "white_round";
    case UBBP_BR_Z_NOTATION_IMAGE: return "z_notation_image";
    case UBBP_BR_Z_NOTATION_RIGHT_IMAGE: return "z_notation_right_image";
    case UBBP_BR_CURVED_ANGLE: return "curved_angle";
    case UBBP_BR_SMALL_ROUND: return "small_round";
    case UBBP_BR_SMALL_CURLY: return "small_curly";
    case UBBP_BR_SMALL_TORTOISE: return "small_tortoise";
    case UBBP_BR_GUILLEMET: return "guillemet";
    case UBBP_BR_SINGLE_GUILLEMET: return "single_guillemet";
    case UBBP_BR_NONE: break;
    }
    return "unknown_bracket";
}

const char *ubbp_control_name(uint32_t codepoint) {
    switch (codepoint) {
    case 0x202A: return "LRE";
    case 0x202B: return "RLE";
    case 0x202C: return "PDF";
    case 0x202D: return "LRO";
    case 0x202E: return "RLO";
    case 0x2066: return "LRI";
    case 0x2067: return "RLI";
    case 0x2068: return "FSI";
    case 0x2069: return "PDI";
    default: return "unknown_control";
    }
}

const char *ubbp_diagnostic_name(uint8_t code) {
    switch ((ubbp_diagnostic_code)code) {
    case UBBP_DIAG_UNMATCHED_CLOSE: return "unmatched_closing_bracket";
    case UBBP_DIAG_MISMATCHED_BRACKET: return "mismatched_bracket";
    case UBBP_DIAG_UNCLOSED_BRACKET: return "unclosed_bracket";
    case UBBP_DIAG_UNMATCHED_PDF: return "unmatched_pdf";
    case UBBP_DIAG_UNMATCHED_PDI: return "unmatched_pdi";
    case UBBP_DIAG_UNCLOSED_CONTROL: return "unclosed_direction_control";
    case UBBP_DIAG_INVALID_UTF8: return "invalid_utf8";
    case UBBP_DIAG_TRUNCATED_UTF8: return "truncated_utf8";
    }
    return "unknown_diagnostic";
}

static ubbp_status emit_event(ubbp_event_callback callback, void *user_data,
                              const ubbp_event *event) {
    if (callback == NULL) {
        return UBBP_OK;
    }
    if (callback(user_data, event) != 0) {
        return UBBP_E_CALLBACK_ABORT;
    }
    return UBBP_OK;
}

static ubbp_status emit_diagnostic(ubbp_parser *parser,
                                  ubbp_event_callback callback, void *user_data,
                                  uint8_t code, uint32_t codepoint,
                                  uint64_t char_offset, uint64_t byte_offset,
                                  const char *message) {
    ubbp_event event;
    memset(&event, 0, sizeof(event));
    event.type = UBBP_EVENT_DIAGNOSTIC;
    event.id = ++parser->diagnostic_id;
    event.reason = code;
    event.codepoint = codepoint;
    event.char_offset = char_offset;
    event.byte_offset = byte_offset;
    event.message = message;
    return emit_event(callback, user_data, &event);
}

static uint8_t current_direction(const ubbp_parser *parser) {
    if (parser->control_length == 0) {
        return (uint8_t)parser->options.base_direction;
    }
    uint8_t direction = parser->controls[parser->control_length - 1].direction;
    if (direction == UBBP_DIR_UNKNOWN) {
        return (uint8_t)parser->options.base_direction;
    }
    return direction;
}

static ubbp_status flush_direction_run(ubbp_parser *parser,
                                        ubbp_event_callback callback,
                                        void *user_data, uint64_t end_char,
                                        uint64_t end_byte) {
    if (!parser->have_direction_run) {
        return UBBP_OK;
    }
    ubbp_event event;
    memset(&event, 0, sizeof(event));
    event.type = UBBP_EVENT_DIRECTION_RANGE;
    event.id = ++parser->range_id;
    event.direction = parser->run_direction;
    event.char_offset = parser->run_start_char;
    event.byte_offset = parser->run_start_byte;
    event.end_char_offset = end_char;
    event.end_byte_offset = end_byte;
    event.stack_depth = (uint32_t)parser->control_length;
    parser->have_direction_run = 0;
    return emit_event(callback, user_data, &event);
}

static ubbp_status note_text_direction(ubbp_parser *parser,
                                         ubbp_event_callback callback,
                                         void *user_data, uint64_t char_offset,
                                         uint64_t byte_offset) {
    uint8_t direction = current_direction(parser);
    if (!parser->have_direction_run) {
        parser->have_direction_run = 1;
        parser->run_direction = direction;
        parser->run_start_char = char_offset;
        parser->run_start_byte = byte_offset;
        return UBBP_OK;
    }
    if (parser->run_direction == direction) {
        return UBBP_OK;
    }
    ubbp_status status = flush_direction_run(parser, callback, user_data,
                                             char_offset, byte_offset);
    if (status != UBBP_OK) {
        return status;
    }
    parser->have_direction_run = 1;
    parser->run_direction = direction;
    parser->run_start_char = char_offset;
    parser->run_start_byte = byte_offset;
    return UBBP_OK;
}

static uint8_t strong_direction(uint32_t codepoint) {
    size_t low = 0;
    size_t high = UBBP_STRONG_RANGE_COUNT;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        const ubbp_strong_range *range = &ubbp_strong_ranges[middle];
        if (codepoint < range->start) {
            high = middle;
        } else if (codepoint > range->end) {
            low = middle + 1;
        } else {
            return range->direction;
        }
    }
    return UBBP_DIR_UNKNOWN;
}

static ubbp_status resolve_fsi(ubbp_parser *parser, uint32_t codepoint,
                               uint64_t char_offset, uint64_t byte_offset,
                               ubbp_event_callback callback, void *user_data) {
    if (parser->pending_fsi == 0) {
        return UBBP_OK;
    }
    uint8_t direction = strong_direction(codepoint);
    if (direction != UBBP_DIR_LTR && direction != UBBP_DIR_RTL) {
        return UBBP_OK;
    }
    for (size_t index = parser->control_length; index-- > 0;) {
        ubbp_control_frame *frame = &parser->controls[index];
        if (frame->category == UBBP_CTRL_CATEGORY_PUSH_ISOLATE &&
            frame->codepoint == 0x2068 &&
            frame->direction == UBBP_DIR_AUTO) {
            frame->direction = direction;
            parser->pending_fsi -= 1;

            ubbp_event event;
            memset(&event, 0, sizeof(event));
            event.type = UBBP_EVENT_FSI_RESOLUTION;
            event.id = ++parser->resolution_id;
            event.related_id = frame->id;
            event.codepoint = codepoint;
            event.direction = direction;
            event.char_offset = char_offset;
            event.byte_offset = byte_offset;
            return emit_event(callback, user_data, &event);
        }
    }
    return UBBP_OK;
}

static int control_info(uint32_t codepoint, uint8_t *category, uint8_t *role,
                        uint8_t *direction) {
    switch (codepoint) {
    case 0x202A:
        *category = UBBP_CTRL_CATEGORY_PUSH_FORMAT;
        *role = 1;
        *direction = UBBP_DIR_LTR;
        return 1;
    case 0x202B:
        *category = UBBP_CTRL_CATEGORY_PUSH_FORMAT;
        *role = 1;
        *direction = UBBP_DIR_RTL;
        return 1;
    case 0x202D:
        *category = UBBP_CTRL_CATEGORY_PUSH_FORMAT;
        *role = 1;
        *direction = UBBP_DIR_LTR;
        return 1;
    case 0x202E:
        *category = UBBP_CTRL_CATEGORY_PUSH_FORMAT;
        *role = 1;
        *direction = UBBP_DIR_RTL;
        return 1;
    case 0x2066:
        *category = UBBP_CTRL_CATEGORY_PUSH_ISOLATE;
        *role = 1;
        *direction = UBBP_DIR_LTR;
        return 1;
    case 0x2067:
        *category = UBBP_CTRL_CATEGORY_PUSH_ISOLATE;
        *role = 1;
        *direction = UBBP_DIR_RTL;
        return 1;
    case 0x2068:
        *category = UBBP_CTRL_CATEGORY_PUSH_ISOLATE;
        *role = 1;
        *direction = UBBP_DIR_AUTO;
        return 1;
    case 0x202C:
        *category = UBBP_CTRL_CATEGORY_POP_FORMAT;
        *role = 2;
        *direction = UBBP_DIR_UNKNOWN;
        return 1;
    case 0x2069:
        *category = UBBP_CTRL_CATEGORY_POP_ISOLATE;
        *role = 2;
        *direction = UBBP_DIR_UNKNOWN;
        return 1;
    default:
        return 0;
    }
}

static ubbp_status push_control_frame(ubbp_parser *parser,
                                      const ubbp_control_frame *frame) {
    if (parser->control_length == parser->control_capacity) {
        size_t new_capacity = parser->control_capacity == 0 ? 8 : parser->control_capacity * 2;
        ubbp_control_frame *new_controls = realloc(parser->controls,
                                                   new_capacity * sizeof(*new_controls));
        if (new_controls == NULL) {
            return UBBP_E_NO_MEMORY;
        }
        parser->controls = new_controls;
        parser->control_capacity = new_capacity;
    }
    parser->controls[parser->control_length++] = *frame;
    return UBBP_OK;
}

static ubbp_status handle_control(ubbp_parser *parser, uint32_t codepoint,
                                 uint64_t char_offset, uint64_t byte_offset,
                                 ubbp_event_callback callback, void *user_data) {
    uint8_t category = 0;
    uint8_t role = 0;
    uint8_t requested_direction = UBBP_DIR_UNKNOWN;
    if (!control_info(codepoint, &category, &role, &requested_direction)) {
        return UBBP_OK;
    }

    ubbp_event event;
    memset(&event, 0, sizeof(event));
    event.type = UBBP_EVENT_CONTROL;
    event.codepoint = codepoint;
    event.kind = category;
    event.role = role;
    event.char_offset = char_offset;
    event.byte_offset = byte_offset;
    event.message = ubbp_control_name(codepoint);

    if (role == 1) {
        uint8_t before = current_direction(parser);
        ubbp_control_frame frame;
        memset(&frame, 0, sizeof(frame));
        frame.id = ++parser->control_id;
        frame.codepoint = codepoint;
        frame.category = category;
        frame.direction = requested_direction;
        frame.before_direction = before;
        frame.char_offset = char_offset;
        frame.byte_offset = byte_offset;

        ubbp_status status = push_control_frame(parser, &frame);
        if (status != UBBP_OK) {
            return status;
        }
        if (codepoint == 0x2068) {
            parser->pending_fsi += 1;
        }

        event.id = frame.id;
        event.direction = requested_direction;
        event.direction_before = before;
        event.direction_after = requested_direction;
        event.stack_depth = (uint32_t)parser->control_length;
        return emit_event(callback, user_data, &event);
    }

    uint8_t expected_category = category == UBBP_CTRL_CATEGORY_POP_FORMAT
        ? UBBP_CTRL_CATEGORY_PUSH_FORMAT
        : UBBP_CTRL_CATEGORY_PUSH_ISOLATE;
    uint8_t active_direction = current_direction(parser);

    if (parser->control_length > 0 &&
        parser->controls[parser->control_length - 1].category == expected_category) {
        ubbp_control_frame closed = parser->controls[parser->control_length - 1];
        parser->control_length -= 1;

        event.id = ++parser->control_id;
        event.related_id = closed.id;
        event.direction_before = closed.direction;
        event.direction_after = closed.before_direction;
        event.direction = closed.direction;
        event.stack_depth = (uint32_t)parser->control_length;
        return emit_event(callback, user_data, &event);
    }

    ubbp_diagnostic_code diagnostic = category == UBBP_CTRL_CATEGORY_POP_FORMAT
        ? UBBP_DIAG_UNMATCHED_PDF
        : UBBP_DIAG_UNMATCHED_PDI;
    ubbp_status status = emit_diagnostic(parser, callback, user_data,
                                          (uint8_t)diagnostic, codepoint,
                                          char_offset, byte_offset,
                                          ubbp_diagnostic_name((uint8_t)diagnostic));
    if (status != UBBP_OK) {
        return status;
    }

    event.id = ++parser->control_id;
    event.reason = (uint8_t)diagnostic;
    event.direction_before = active_direction;
    event.direction_after = active_direction;
    event.direction = active_direction;
    event.stack_depth = (uint32_t)parser->control_length;
    return emit_event(callback, user_data, &event);
}

static ubbp_status push_bracket_frame(ubbp_parser *parser,
                                      const ubbp_bracket_frame *frame) {
    if (parser->bracket_length == parser->bracket_capacity) {
        size_t new_capacity = parser->bracket_capacity == 0 ? 16 : parser->bracket_capacity * 2;
        ubbp_bracket_frame *new_frames = realloc(parser->brackets,
                                                  new_capacity * sizeof(*new_frames));
        if (new_frames == NULL) {
            return UBBP_E_NO_MEMORY;
        }
        parser->brackets = new_frames;
        parser->bracket_capacity = new_capacity;
    }
    parser->brackets[parser->bracket_length++] = *frame;
    return UBBP_OK;
}

static ubbp_status emit_orphan(ubbp_parser *parser,
                               ubbp_event_callback callback, void *user_data,
                               uint8_t kind, uint8_t role, uint8_t reason,
                               uint32_t codepoint, uint64_t char_offset,
                               uint64_t byte_offset, uint32_t related_id) {
    ubbp_event event;
    memset(&event, 0, sizeof(event));
    event.type = UBBP_EVENT_ORPHAN;
    event.id = ++parser->orphan_id;
    event.related_id = related_id;
    event.codepoint = codepoint;
    event.kind = kind;
    event.role = role;
    event.reason = reason;
    event.char_offset = char_offset;
    event.byte_offset = byte_offset;
    return emit_event(callback, user_data, &event);
}

static ubbp_status handle_bracket_close(ubbp_parser *parser, uint8_t kind,
                                        uint32_t codepoint, uint64_t char_offset,
                                        uint64_t byte_offset, uint8_t codepoint_length,
                                        ubbp_event_callback callback, void *user_data) {
    if (parser->bracket_length == 0) {
        ubbp_status status = emit_diagnostic(parser, callback, user_data,
                                              UBBP_DIAG_UNMATCHED_CLOSE, codepoint,
                                              char_offset, byte_offset,
                                              ubbp_diagnostic_name(
                                                  UBBP_DIAG_UNMATCHED_CLOSE));
        if (status != UBBP_OK) {
            return status;
        }
        return emit_orphan(parser, callback, user_data, kind,
                           UBBP_ORPHAN_CLOSE, UBBP_DIAG_UNMATCHED_CLOSE,
                           codepoint, char_offset, byte_offset, 0);
    }

    ubbp_bracket_frame open = parser->brackets[parser->bracket_length - 1];
    if (open.kind != kind) {
        ubbp_status status = emit_diagnostic(parser, callback, user_data,
                                              UBBP_DIAG_MISMATCHED_BRACKET,
                                              codepoint, char_offset, byte_offset,
                                              ubbp_diagnostic_name(
                                                  UBBP_DIAG_MISMATCHED_BRACKET));
        if (status != UBBP_OK) {
            return status;
        }
        return emit_orphan(parser, callback, user_data, kind,
                           UBBP_ORPHAN_CLOSE, UBBP_DIAG_MISMATCHED_BRACKET,
                           codepoint, char_offset, byte_offset, open.kind);
    }

    parser->bracket_length -= 1;
    ubbp_event event;
    memset(&event, 0, sizeof(event));
    event.type = UBBP_EVENT_PAIR;
    event.id = ++parser->pair_id;
    event.kind = kind;
    event.char_offset = open.char_offset;
    event.byte_offset = open.byte_offset;
    event.close_char_offset = char_offset;
    event.close_byte_offset = byte_offset;
    event.end_char_offset = char_offset + 1;
    event.end_byte_offset = byte_offset + codepoint_length;
    event.direction = open.direction;
    event.direction_after = current_direction(parser);
    return emit_event(callback, user_data, &event);
}

static ubbp_status process_codepoint(ubbp_parser *parser, uint32_t codepoint,
                                    uint64_t char_offset, uint64_t byte_offset,
                                    uint8_t codepoint_length,
                                    ubbp_event_callback callback, void *user_data) {
    uint8_t category = 0;
    uint8_t role = 0;
    uint8_t direction = UBBP_DIR_UNKNOWN;
    if (control_info(codepoint, &category, &role, &direction)) {
        ubbp_status status = flush_direction_run(parser, callback, user_data,
                                                 char_offset, byte_offset);
        if (status != UBBP_OK) {
            return status;
        }
        return handle_control(parser, codepoint, char_offset, byte_offset,
                              callback, user_data);
    }

    ubbp_status status = resolve_fsi(parser, codepoint, char_offset, byte_offset,
                                      callback, user_data);
    if (status != UBBP_OK) {
        return status;
    }

    uint8_t packed = codepoint < UBBP_BRACKET_TABLE_SIZE
        ? ubbp_bracket_table[codepoint]
        : 0;
    if (packed != 0) {
        uint8_t kind = (uint8_t)(packed & 0x3F);
        status = note_text_direction(parser, callback, user_data,
                                     char_offset, byte_offset);
        if (status != UBBP_OK) {
            return status;
        }
        if (packed & 0x80) {
            ubbp_bracket_frame frame;
            memset(&frame, 0, sizeof(frame));
            frame.char_offset = char_offset;
            frame.byte_offset = byte_offset;
            frame.kind = kind;
            frame.direction = parser->run_direction;
            return push_bracket_frame(parser, &frame);
        }
        return handle_bracket_close(parser, kind, codepoint, char_offset,
                                     byte_offset, codepoint_length,
                                     callback, user_data);
    }

    return note_text_direction(parser, callback, user_data, char_offset, byte_offset);
}

static void set_fatal_error(ubbp_parser *parser, ubbp_status status,
                            uint8_t diagnostic_code, uint32_t codepoint,
                            uint64_t char_offset, uint64_t byte_offset,
                            const char *message) {
    parser->error.status = status;
    parser->error.diagnostic_code = diagnostic_code;
    parser->error.codepoint = codepoint;
    parser->error.char_offset = char_offset;
    parser->error.byte_offset = byte_offset;
    snprintf(parser->error.message, sizeof(parser->error.message), "%s", message);
}

static ubbp_status fail_utf8(ubbp_parser *parser,
                             ubbp_event_callback callback, void *user_data,
                             ubbp_status status, uint8_t code, uint32_t codepoint,
                             uint64_t char_offset, uint64_t byte_offset) {
    const char *message = ubbp_diagnostic_name(code);
    set_fatal_error(parser, status, code, codepoint, char_offset, byte_offset, message);
    ubbp_status callback_status = emit_diagnostic(parser, callback, user_data,
                                                    code, codepoint,
                                                    char_offset, byte_offset, message);
    if (callback_status != UBBP_OK) {
        return callback_status;
    }
    return status;
}

static ubbp_status decode_and_process_byte(ubbp_parser *parser, uint8_t byte,
                                           uint64_t absolute_byte,
                                           ubbp_event_callback callback,
                                           void *user_data) {
    if (parser->utf8_need == 0) {
        if (byte < 0x80) {
            uint64_t char_offset = parser->code_points;
            ubbp_status status = process_codepoint(parser, byte, char_offset,
                                                   absolute_byte, 1,
                                                   callback, user_data);
            if (status != UBBP_OK) {
                return status;
            }
            parser->code_points += 1;
            return UBBP_OK;
        }
        if ((byte & 0xE0) == 0xC0) {
            parser->utf8_need = 1;
            parser->utf8_seen = 0;
            parser->utf8_value = byte & 0x1F;
            parser->utf8_minimum = 0x80;
            parser->utf8_start_char = parser->code_points;
            parser->utf8_start_byte = absolute_byte;
            return UBBP_OK;
        }
        if ((byte & 0xF0) == 0xE0) {
            parser->utf8_need = 2;
            parser->utf8_seen = 0;
            parser->utf8_value = byte & 0x0F;
            parser->utf8_minimum = 0x800;
            parser->utf8_start_char = parser->code_points;
            parser->utf8_start_byte = absolute_byte;
            return UBBP_OK;
        }
        if ((byte & 0xF8) == 0xF0) {
            parser->utf8_need = 3;
            parser->utf8_seen = 0;
            parser->utf8_value = byte & 0x07;
            parser->utf8_minimum = 0x10000;
            parser->utf8_start_char = parser->code_points;
            parser->utf8_start_byte = absolute_byte;
            return UBBP_OK;
        }
        return fail_utf8(parser, callback, user_data, UBBP_E_INVALID_UTF8,
                          UBBP_DIAG_INVALID_UTF8, byte, parser->code_points,
                          absolute_byte);
    }

    if ((byte & 0xC0) != 0x80) {
        return fail_utf8(parser, callback, user_data, UBBP_E_INVALID_UTF8,
                         UBBP_DIAG_INVALID_UTF8, parser->utf8_value,
                         parser->utf8_start_char, parser->utf8_start_byte);
    }

    parser->utf8_value = (parser->utf8_value << 6) | (uint32_t)(byte & 0x3F);
    parser->utf8_seen += 1;
    if (parser->utf8_seen < parser->utf8_need) {
        return UBBP_OK;
    }

    uint32_t codepoint = parser->utf8_value;
    uint8_t length = (uint8_t)(parser->utf8_need + 1);
    uint64_t char_offset = parser->utf8_start_char;
    uint64_t byte_offset = parser->utf8_start_byte;
    parser->utf8_need = 0;
    parser->utf8_seen = 0;

    if (codepoint < parser->utf8_minimum ||
        (codepoint >= 0xD800 && codepoint <= 0xDFFF) ||
        codepoint > 0x10FFFF) {
        return fail_utf8(parser, callback, user_data, UBBP_E_INVALID_UTF8,
                          UBBP_DIAG_INVALID_UTF8, codepoint, char_offset, byte_offset);
    }

    ubbp_status status = process_codepoint(parser, codepoint, char_offset,
                                             byte_offset, length,
                                             callback, user_data);
    if (status != UBBP_OK) {
        return status;
    }
    parser->code_points += 1;
    return UBBP_OK;
}

ubbp_status ubbp_feed(ubbp_parser *parser, const void *data, size_t length,
                      ubbp_event_callback callback, void *user_data) {
    if (parser == NULL) {
        return UBBP_E_INVALID_ARGUMENT;
    }
    if (length == 0) {
        return UBBP_OK;
    }
    if (data == NULL) {
        return UBBP_E_INVALID_ARGUMENT;
    }
    if (parser->error.status != UBBP_OK) {
        return parser->error.status;
    }

    const uint8_t *bytes = (const uint8_t *)data;
    uint64_t base_byte = parser->bytes_received;
    parser->bytes_received += length;
    for (size_t index = 0; index < length; index += 1) {
        ubbp_status status = decode_and_process_byte(parser, bytes[index],
                                                      base_byte + index,
                                                      callback, user_data);
        if (status != UBBP_OK) {
            return status;
        }
    }
    return UBBP_OK;
}

static ubbp_status finalize_semantics(ubbp_parser *parser,
                                     ubbp_event_callback callback, void *user_data) {
    ubbp_status status = flush_direction_run(parser, callback, user_data,
                                               parser->code_points,
                                               parser->bytes_received);
    if (status != UBBP_OK) {
        return status;
    }

    for (size_t index = 0; index < parser->bracket_length; index += 1) {
        const ubbp_bracket_frame *frame = &parser->brackets[index];
        status = emit_orphan(parser, callback, user_data, frame->kind,
                             UBBP_ORPHAN_OPEN, UBBP_DIAG_UNCLOSED_BRACKET,
                             0, frame->char_offset, frame->byte_offset, 0);
        if (status != UBBP_OK) {
            return status;
        }
        status = emit_diagnostic(parser, callback, user_data,
                                  UBBP_DIAG_UNCLOSED_BRACKET, 0,
                                  frame->char_offset, frame->byte_offset,
                                  ubbp_diagnostic_name(UBBP_DIAG_UNCLOSED_BRACKET));
        if (status != UBBP_OK) {
            return status;
        }
    }
    parser->bracket_length = 0;

    for (size_t index = 0; index < parser->control_length; index += 1) {
        const ubbp_control_frame *frame = &parser->controls[index];
        status = emit_diagnostic(parser, callback, user_data,
                                  UBBP_DIAG_UNCLOSED_CONTROL, frame->codepoint,
                                  frame->char_offset, frame->byte_offset,
                                  ubbp_diagnostic_name(UBBP_DIAG_UNCLOSED_CONTROL));
        if (status != UBBP_OK) {
            return status;
        }
    }
    parser->control_length = 0;
    parser->pending_fsi = 0;
    return UBBP_OK;
}

ubbp_status ubbp_finish(ubbp_parser *parser, ubbp_event_callback callback,
                        void *user_data) {
    if (parser == NULL) {
        return UBBP_E_INVALID_ARGUMENT;
    }
    if (parser->finished) {
        return UBBP_OK;
    }
    parser->finished = 1;
    if (parser->error.status != UBBP_OK) {
        return parser->error.status;
    }

    ubbp_status status = finalize_semantics(parser, callback, user_data);
    if (status != UBBP_OK) {
        return status;
    }

    if (parser->utf8_need != 0) {
        const char *message = ubbp_diagnostic_name(UBBP_DIAG_TRUNCATED_UTF8);
        set_fatal_error(parser, UBBP_E_TRUNCATED_UTF8,
                        UBBP_DIAG_TRUNCATED_UTF8, 0,
                        parser->utf8_start_char, parser->utf8_start_byte, message);
        ubbp_status callback_status = emit_diagnostic(
            parser, callback, user_data, UBBP_DIAG_TRUNCATED_UTF8, 0,
            parser->utf8_start_char, parser->utf8_start_byte, message);
        if (callback_status != UBBP_OK) {
            return callback_status;
        }
        return UBBP_E_TRUNCATED_UTF8;
    }
    return UBBP_OK;
}
