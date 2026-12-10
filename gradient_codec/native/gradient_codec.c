/*
 * C11 hot kernel for the cross-worker gradient codec.
 *
 * The wire format is shared with gradient_codec/quant.py.  All multi-byte
 * values are written little-endian so the format is independent of host
 * byte order.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#define BLOCK_SIZE_DEFAULT 32
#define CODE_MAX 32767
#define MAX_OUTLIERS_DEFAULT 8

static int put_u8(uint8_t *out, int capacity, int *offset, uint8_t value) {
    if (*offset + 1 > capacity) return -1;
    out[(*offset)++] = value;
    return 0;
}

static void write_le16(uint8_t *destination, uint16_t value) {
    destination[0] = (uint8_t)(value & 0xFFu);
    destination[1] = (uint8_t)((value >> 8) & 0xFFu);
}

static void write_le32(uint8_t *destination, uint32_t value) {
    destination[0] = (uint8_t)(value & 0xFFu);
    destination[1] = (uint8_t)((value >> 8) & 0xFFu);
    destination[2] = (uint8_t)((value >> 16) & 0xFFu);
    destination[3] = (uint8_t)((value >> 24) & 0xFFu);
}

static void write_le64(uint8_t *destination, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        destination[i] = (uint8_t)((value >> (8 * i)) & 0xFFu);
    }
}

static int put_f32le(uint8_t *out, int capacity, int *offset, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if (*offset + 4 > capacity) return -1;
    write_le32(out + *offset, bits);
    *offset += 4;
    return 0;
}

static int put_f64le(uint8_t *out, int capacity, int *offset, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if (*offset + 8 > capacity) return -1;
    write_le64(out + *offset, bits);
    *offset += 8;
    return 0;
}

static uint16_t read_le16(const uint8_t *source) {
    return (uint16_t)source[0] | ((uint16_t)source[1] << 8);
}

static uint32_t read_le32(const uint8_t *source) {
    return (uint32_t)source[0]
         | ((uint32_t)source[1] << 8)
         | ((uint32_t)source[2] << 16)
         | ((uint32_t)source[3] << 24);
}

static uint64_t read_le64(const uint8_t *source) {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= (uint64_t)source[i] << (8 * i);
    }
    return value;
}

static float read_f32le(const uint8_t *source) {
    uint32_t bits = read_le32(source);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static double read_f64le(const uint8_t *source) {
    uint64_t bits = read_le64(source);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int round_half_away(double value) {
    double magnitude = fabs(value);
    int rounded = (int)floor(magnitude + 0.5);
    return value < 0.0 ? -rounded : rounded;
}

/*
 * Encode a vector.  Returns 0 on success and writes the encoded length to
 * *bytes_written.  Negative return values indicate invalid arguments or a
 * too-small output buffer.
 */
int gcodec_encode(const double *values, int n, int block_size,
                  double outlier_factor, int max_outliers_per_block,
                  uint8_t *output, int output_capacity, int *bytes_written) {
    if (values == NULL || output == NULL || bytes_written == NULL) return -1;
    if (n < 0 || block_size <= 0 || block_size > 256) return -2;
    if (outlier_factor <= 0.0 || max_outliers_per_block < 0) return -3;
    if (output_capacity < n * 10 + 4096) return -4;

    int offset = 0;
    for (int start = 0; start < n; start += block_size) {
        int block_len = n - start;
        if (block_len > block_size) block_len = block_size;

        double absolute_values[256];
        double sorted_absolute[256];
        for (int j = 0; j < block_len; ++j) {
            if (!isfinite(values[start + j])) return -5;
            absolute_values[j] = fabs(values[start + j]);
            sorted_absolute[j] = absolute_values[j];
        }

        /* Insertion sort is cheap for the fixed small blocks. */
        for (int i = 1; i < block_len; ++i) {
            double key = sorted_absolute[i];
            int j = i - 1;
            while (j >= 0 && sorted_absolute[j] > key) {
                sorted_absolute[j + 1] = sorted_absolute[j];
                --j;
            }
            sorted_absolute[j + 1] = key;
        }

        int q75_index = (int)(0.75 * (double)(block_len - 1));
        if (q75_index < 0) q75_index = 0;
        if (q75_index >= block_len) q75_index = block_len - 1;
        double robust_scale = sorted_absolute[q75_index];
        double threshold = outlier_factor * robust_scale;

        int candidate_indices[256];
        int candidate_count = 0;
        for (int j = 0; j < block_len; ++j) {
            if (absolute_values[j] > threshold) {
                candidate_indices[candidate_count++] = j;
            }
        }

        int outlier_indices[256];
        int outlier_count = 0;
        unsigned char is_outlier[256] = {0};
        int selected_count = candidate_count;
        if (selected_count > max_outliers_per_block) {
            selected_count = max_outliers_per_block;
        }

        int selected[256];
        int selected_len = 0;
        unsigned char already_selected[256] = {0};
        for (int pick = 0; pick < selected_count; ++pick) {
            int best_local = -1;
            double best_magnitude = -1.0;
            for (int c = 0; c < candidate_count; ++c) {
                int local = candidate_indices[c];
                if (already_selected[local]) continue;
                if (absolute_values[local] > best_magnitude ||
                    (absolute_values[local] == best_magnitude &&
                     (best_local < 0 || local < best_local))) {
                    best_magnitude = absolute_values[local];
                    best_local = local;
                }
            }
            if (best_local < 0) break;
            already_selected[best_local] = 1;
            selected[selected_len++] = best_local;
        }

        /* Deterministic ascending order in the wire format. */
        for (int i = 0; i < selected_len; ++i) outlier_indices[i] = selected[i];
        for (int i = 0; i < selected_len; ++i) {
            for (int j = i + 1; j < selected_len; ++j) {
                if (outlier_indices[j] < outlier_indices[i]) {
                    int temporary = outlier_indices[i];
                    outlier_indices[i] = outlier_indices[j];
                    outlier_indices[j] = temporary;
                }
            }
            is_outlier[outlier_indices[i]] = 1;
        }
        outlier_count = selected_len;

        double normal_max = 0.0;
        for (int j = 0; j < block_len; ++j) {
            if (!is_outlier[j] && absolute_values[j] > normal_max) {
                normal_max = absolute_values[j];
            }
        }
        float scale32 = normal_max > 0.0f ? (float)(normal_max / CODE_MAX) : 0.0f;
        unsigned char flags = outlier_count > 0 ? 0x01u : 0x00u;

        if (put_u8(output, output_capacity, &offset, flags) != 0 ||
            put_f32le(output, output_capacity, &offset, scale32) != 0 ||
            put_u8(output, output_capacity, &offset, (uint8_t)outlier_count) != 0) {
            return -4;
        }

        for (int i = 0; i < outlier_count; ++i) {
            int local_index = outlier_indices[i];
            if (put_u8(output, output_capacity, &offset, (uint8_t)local_index) != 0 ||
                put_f64le(output, output_capacity, &offset,
                          values[start + local_index]) != 0) {
                return -4;
            }
        }

        for (int local_index = 0; local_index < block_len; ++local_index) {
            if (is_outlier[local_index]) continue;
            double value = values[start + local_index];
            int code = 0;
            if (scale32 != 0.0f) {
                code = round_half_away(value / (double)scale32);
                if (code > CODE_MAX) code = CODE_MAX;
                if (code < -CODE_MAX) code = -CODE_MAX;
            }
            int16_t signed_code = (int16_t)code;
            uint16_t code_bits;
            memcpy(&code_bits, &signed_code, sizeof(code_bits));
            if (offset + 2 > output_capacity) return -4;
            write_le16(output + offset, code_bits);
            offset += 2;
        }
    }

    *bytes_written = offset;
    return 0;
}

/* Decode a block payload into a float64 vector in original order. */
int gcodec_decode(const uint8_t *payload, int payload_length, int n,
                   int block_size, double *output) {
    if (payload == NULL || output == NULL) return -1;
    if (payload_length < 0 || n < 0 || block_size <= 0 || block_size > 256) return -2;

    int offset = 0;
    for (int start = 0; start < n; start += block_size) {
        int block_len = n - start;
        if (block_len > block_size) block_len = block_size;
        if (offset + 6 > payload_length) return -3;

        uint8_t flags = payload[offset++];
        float scale = read_f32le(payload + offset);
        offset += 4;
        uint8_t outlier_count = payload[offset++];
        if ((flags & ~0x01u) != 0) return -4;
        if (outlier_count > block_len) return -5;

        unsigned char is_outlier[256] = {0};
        for (int i = 0; i < outlier_count; ++i) {
            if (offset + 9 > payload_length) return -3;
            uint8_t local_index = payload[offset++];
            double value = read_f64le(payload + offset);
            offset += 8;
            if (local_index >= block_len) return -6;
            output[start + local_index] = value;
            is_outlier[local_index] = 1;
        }

        int code_count = block_len - outlier_count;
        if (offset + 2 * code_count > payload_length) return -3;
        int code_position = 0;
        for (int local_index = 0; local_index < block_len; ++local_index) {
            if (is_outlier[local_index]) continue;
            uint16_t code_bits = read_le16(payload + offset);
            offset += 2;
            int16_t code;
            memcpy(&code, &code_bits, sizeof(code));
            output[start + local_index] = (double)code * (double)scale;
            ++code_position;
        }
        if (code_position != code_count) return -7;
    }
    if (offset != payload_length) return -8;
    return 0;
}

/* Replace non-finite values and collect a compact node report. */
int gcodec_sanitize(const double *input, int n, double *output,
                     int *nan_count_out, int *pos_inf_count_out,
                     int *neg_inf_count_out,
                     int *replaced_out, double *abs_max_out,
                     double *l2_norm_out) {
    if (input == NULL || output == NULL) return -1;
    int nan_count = 0;
    int positive_inf_count = 0;
    int negative_inf_count = 0;
    int replaced = 0;
    double abs_max = 0.0;
    double sum_squares = 0.0;
    for (int i = 0; i < n; ++i) {
        double value = input[i];
        if (isnan(value)) {
            ++nan_count;
            ++replaced;
            output[i] = 0.0;
        } else if (isinf(value)) {
            if (value > 0.0) ++positive_inf_count;
            else ++negative_inf_count;
            ++replaced;
            output[i] = 0.0;
        } else {
            output[i] = value;
            double magnitude = fabs(value);
            if (magnitude > abs_max) abs_max = magnitude;
            sum_squares += value * value;
        }
    }
    if (nan_count_out) *nan_count_out = nan_count;
    if (pos_inf_count_out) *pos_inf_count_out = positive_inf_count;
    if (neg_inf_count_out) *neg_inf_count_out = negative_inf_count;
    if (replaced_out) *replaced_out = replaced;
    if (abs_max_out) *abs_max_out = abs_max;
    if (l2_norm_out) *l2_norm_out = sqrt(sum_squares);
    return 0;
}

/* Accumulate quantization error and maintain the compact tiny-value bitset. */
int gcodec_feedback(const double *raw, const double *decoded, int n,
                    double *pending, uint8_t *ledger_bits, int ledger_bytes,
                    double tiny_threshold, int *subquantum_out,
                    int *tiny_observations_out, int *marked_coordinates_out) {
    if (raw == NULL || decoded == NULL || pending == NULL) return -1;
    int subquantum = 0;
    int tiny_observations = 0;
    int newly_marked = 0;
    for (int i = 0; i < n; ++i) {
        double raw_value = raw[i];
        double decoded_value = decoded[i];
        pending[i] += raw_value - decoded_value;
        if (raw_value != 0.0 && decoded_value == 0.0) ++subquantum;
        if (raw_value != 0.0 && fabs(raw_value) <= tiny_threshold) {
            ++tiny_observations;
            if (ledger_bits != NULL && ledger_bytes > (i >> 3)) {
                uint8_t bit = (uint8_t)(1u << (i & 7));
                if ((ledger_bits[i >> 3] & bit) == 0) {
                    ledger_bits[i >> 3] |= bit;
                    ++newly_marked;
                }
            }
        }
    }
    if (subquantum_out) *subquantum_out = subquantum;
    if (tiny_observations_out) *tiny_observations_out = tiny_observations;
    if (marked_coordinates_out) *marked_coordinates_out = newly_marked;
    return 0;
}

/* SGD update on a global parameter array starting at an optional shard offset. */
int gcodec_sgd_update_offset(double *parameters, int offset, const double *gradient,
                             int n, double learning_rate) {
    if (parameters == NULL || gradient == NULL || offset < 0 || n < 0) return -1;
    for (int i = 0; i < n; ++i) {
        parameters[offset + i] -= learning_rate * gradient[i];
    }
    return 0;
}

/* Add a scaled correction to a global parameter shard. */
int gcodec_add_scaled_offset(double *parameters, int offset,
                             const double *correction, int n, double scale) {
    if (parameters == NULL || correction == NULL || offset < 0 || n < 0) return -1;
    for (int i = 0; i < n; ++i) {
        parameters[offset + i] += scale * correction[i];
    }
    return 0;
}
