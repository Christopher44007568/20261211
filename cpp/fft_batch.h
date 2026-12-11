#ifndef COMPLEX_FFT_BATCH_H
#define COMPLEX_FFT_BATCH_H

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

#define CFB_VERSION_MAJOR 1
#define CFB_VERSION_MINOR 0
#define CFB_VERSION_PATCH 0

/*
 * All complex values use interleaved IEEE-754 binary64 pairs:
 *   [real_0, imag_0, real_1, imag_1, ...]
 *
 * sign = -1 selects the conventional forward DFT:
 *   X[k] = sum_n x[n] * exp(-2*pi*i*k*n/N)
 * sign = +1 selects the opposite exponent.  The C API does not normalize
 * the inverse transform.
 */

enum cfb_status {
    CFB_OK = 0,
    CFB_E_INVALID_ARGUMENT = -1,
    CFB_E_TOO_LARGE = -2,
    CFB_E_NO_MEMORY = -3,
    CFB_E_INTERNAL = -99
};

typedef struct cfb_options {
    int32_t struct_size;
    int32_t flags;
    int32_t reserved[2];
} cfb_options;

const char *cfb_version(void);

/* Transform B independent rows, every row has exactly n complex samples. */
int cfb_transform_batch(const double *input_interleaved,
                        double *output_interleaved,
                        int32_t batch,
                        int32_t n,
                        int32_t sign,
                        const cfb_options *options);

/*
 * Transform packed, potentially different-length segments.  offsets has
 * count + 1 complex-element offsets and offsets[0] must be zero.  Segment i
 * contains offsets[i + 1] - offsets[i] complex samples.
 */
int cfb_transform_segments(const double *input_interleaved,
                           double *output_interleaved,
                           const size_t *offsets_complex,
                           int32_t count,
                           int32_t sign,
                           const cfb_options *options);

/* Straight O(B*N^2) reference used by benchmarks and native self-checks. */
int cfb_naive_batch(const double *input_interleaved,
                     double *output_interleaved,
                     int32_t batch,
                     int32_t n,
                     int32_t sign);

/*
 * Conservative kernel-owned scratch bytes for the batch implementation
 * selected by cfb_transform_batch.  This excludes caller input/output arrays
 * and ordinary process/runtime memory.
 */
size_t cfb_estimated_scratch_bytes(int32_t batch, int32_t n);

#ifdef __cplusplus
}
#endif

#endif
