#include "qpack_internal.h"

#include <string.h>

int qpack_huffman_decode(const uint8_t *input,
                         size_t input_len,
                         uint8_t *output,
                         size_t output_cap,
                         size_t *output_len,
                         QpackReason *reason)
{
    size_t bit_count = input_len * 8;
    size_t bit_pos = 0;
    size_t produced = 0;
    int node = 0;
    size_t partial_bits = 0;
    int partial_all_ones = 1;

    *output_len = 0;
    if (reason != NULL) {
        *reason = QPACK_REASON_NONE;
    }

    while (bit_pos < bit_count) {
        uint8_t byte = input[bit_pos >> 3];
        int bit = (byte >> (7 - (bit_pos & 7))) & 1;
        bit_pos++;
        partial_bits++;
        if (bit == 0) {
            partial_all_ones = 0;
        }

        if (node < 0 || (size_t)node >= qpack_huff_node_count) {
            if (reason != NULL) {
                *reason = QPACK_REASON_HUFFMAN;
            }
            return QPACK_ERR_HUFFMAN;
        }

        int next = qpack_huff_nodes[node].child[bit];
        if (next < 0) {
            if (reason != NULL) {
                *reason = QPACK_REASON_HUFFMAN;
            }
            return QPACK_ERR_HUFFMAN;
        }
        node = next;

        int symbol = qpack_huff_nodes[node].symbol;
        if (symbol >= 0) {
            if (symbol == 256) {
                if (reason != NULL) {
                    *reason = QPACK_REASON_HUFFMAN;
                }
                return QPACK_ERR_HUFFMAN;
            }
            if (produced >= output_cap) {
                if (reason != NULL) {
                    *reason = QPACK_REASON_STRING_TOO_LONG;
                }
                return QPACK_ERR_TOO_LARGE;
            }
            output[produced++] = (uint8_t)symbol;
            node = 0;
            partial_bits = 0;
            partial_all_ones = 1;
        }
    }

    /*
     * A trailing incomplete code is padding.  HPACK requires at most seven
     * padding bits and those bits must match the MSBs of the EOS code, which
     * are all one.
     */
    if (node != 0) {
        if (partial_bits > 7 || !partial_all_ones) {
            if (reason != NULL) {
                *reason = QPACK_REASON_HUFFMAN;
            }
            return QPACK_ERR_HUFFMAN;
        }
    }

    *output_len = produced;
    return QPACK_OK;
}
