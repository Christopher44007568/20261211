#include "workload.h"

#include <string.h>

static size_t encode_utf8(uint32_t codepoint, uint8_t *output) {
    if (codepoint < 0x80) {
        output[0] = (uint8_t)codepoint;
        return 1;
    }
    if (codepoint < 0x800) {
        output[0] = (uint8_t)(0xC0 | (codepoint >> 6));
        output[1] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return 2;
    }
    if (codepoint < 0x10000) {
        output[0] = (uint8_t)(0xE0 | (codepoint >> 12));
        output[1] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
        output[2] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return 3;
    }
    output[0] = (uint8_t)(0xF0 | (codepoint >> 18));
    output[1] = (uint8_t)(0x80 | ((codepoint >> 12) & 0x3F));
    output[2] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
    output[3] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return 4;
}

static void append_bytes(uint8_t *buffer, size_t *length, const char *text) {
    size_t text_length = strlen(text);
    memcpy(buffer + *length, text, text_length);
    *length += text_length;
}

static void append_codepoint(uint8_t *buffer, size_t *length, uint32_t codepoint) {
    *length += encode_utf8(codepoint, buffer + *length);
}

void ubbp_build_workload_block(uint8_t *buffer, size_t capacity) {
    if (buffer == NULL || capacity == 0) {
        return;
    }

    uint8_t cycle[2048];
    size_t cycle_length = 0;

    append_bytes(cycle, &cycle_length, "alpha ");
    append_bytes(cycle, &cycle_length, "中文测试 ");
    append_bytes(cycle, &cycle_length, "مرحبا ");
    append_bytes(cycle, &cycle_length, "שלום ");

    append_bytes(cycle, &cycle_length, "(");
    append_bytes(cycle, &cycle_length, "nested [");
    append_codepoint(cycle, &cycle_length, 0x3010);
    append_bytes(cycle, &cycle_length, "括号");
    append_codepoint(cycle, &cycle_length, 0x3011);
    append_bytes(cycle, &cycle_length, "]");
    append_bytes(cycle, &cycle_length, ") ");

    append_codepoint(cycle, &cycle_length, 0x202B);
    append_bytes(cycle, &cycle_length, "rtl-text");
    append_codepoint(cycle, &cycle_length, 0x202C);
    append_bytes(cycle, &cycle_length, " ");

    append_codepoint(cycle, &cycle_length, 0x2067);
    append_bytes(cycle, &cycle_length, "עברית");
    append_codepoint(cycle, &cycle_length, 0x2069);
    append_bytes(cycle, &cycle_length, " ");

    append_codepoint(cycle, &cycle_length, 0x2068);
    append_bytes(cycle, &cycle_length, "ABC");
    append_codepoint(cycle, &cycle_length, 0x2069);
    append_bytes(cycle, &cycle_length, " ");

    append_codepoint(cycle, &cycle_length, 0xFF08);
    append_bytes(cycle, &cycle_length, "全角");
    append_codepoint(cycle, &cycle_length, 0xFF09);
    append_bytes(cycle, &cycle_length, " ");

    append_bytes(cycle, &cycle_length, "{[");
    append_codepoint(cycle, &cycle_length, 0x3014);
    append_bytes(cycle, &cycle_length, "x");
    append_codepoint(cycle, &cycle_length, 0x3015);
    append_bytes(cycle, &cycle_length, "]}");
    append_bytes(cycle, &cycle_length, " ");

    size_t written = 0;
    while (written + cycle_length <= capacity) {
        memcpy(buffer + written, cycle, cycle_length);
        written += cycle_length;
    }
    if (written < capacity) {
        memset(buffer + written, ' ', capacity - written);
    }
}
