// Fused CPU kernels for per-channel quantization-aware training.
//
// The ABI is intentionally small and uses raw pointers so the same kernel can
// be loaded with ctypes.  The PyTorch backend is the portable reference and
// fallback; this kernel only accelerates contiguous float32 CPU tensors.

#include <cmath>
#include <cstdint>
#include <fenv.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

constexpr int kOk = 0;
constexpr int kInvalidArgument = -1;

bool valid_layout(int64_t channels, int64_t width) {
    return channels > 0 && width > 0;
}

}  // namespace

extern "C" {

const char* qat_kernel_version(void) {
    return "qat-perchannel-kernel-1.0";
}

int qat_kernel_openmp(void) {
#if defined(_OPENMP)
    return 1;
#else
    return 0;
#endif
}

int qat_kernel_threads(void) {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void qat_set_threads(int threads) {
#if defined(_OPENMP)
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
#else
    (void)threads;
#endif
}

// Compute symmetric per-output-channel scales: scale[c] = max(abs(w[c, :])) / qmax.
// A zero channel keeps an exact zero scale and later quantizes to all-zero codes.
int qat_compute_scales_f32(const float* weight, int64_t channels, int64_t width,
                            float* scale, int qmax) {
    if (weight == nullptr || scale == nullptr || !valid_layout(channels, width) || qmax <= 0) {
        return kInvalidArgument;
    }

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < channels; ++c) {
        const float* row = weight + c * width;
        float max_abs = 0.0f;
        for (int64_t j = 0; j < width; ++j) {
            const float magnitude = std::fabs(row[j]);
            if (magnitude > max_abs) {
                max_abs = magnitude;
            }
        }
        scale[c] = max_abs / static_cast<float>(qmax);
    }
    return kOk;
}

// Quantize one channel-major weight matrix.
//
// channel_block and element_block control explicit tiles.  The final tile in
// either dimension is clamped with min(end, begin + block), and every element
// always indexes scale[absolute_channel].  In particular, an odd final channel
// block such as C=7 with channel_block=3 uses scales [3], [4], [5] for its
// three channels and never reuses scale[0..2].
int qat_quantize_f32(const float* weight, const float* scale, int8_t* quantized,
                      float* dequantized, int64_t channels, int64_t width,
                      int qmin, int qmax, int64_t channel_block,
                      int64_t element_block) {
    if (weight == nullptr || scale == nullptr || quantized == nullptr ||
        dequantized == nullptr || !valid_layout(channels, width) || qmin >= qmax ||
        channel_block <= 0 || element_block <= 0) {
        return kInvalidArgument;
    }

    for (int64_t c = 0; c < channels; ++c) {
        if (!std::isfinite(scale[c]) || scale[c] < 0.0f) {
            return kInvalidArgument;
        }
    }

    // PyTorch's torch.round uses round-to-nearest-even.  Keep the native kernel
    // on the same deterministic tie rule.
    std::fesetround(FE_TONEAREST);

    for (int64_t channel_begin = 0; channel_begin < channels;
         channel_begin += channel_block) {
        const int64_t channel_end =
            std::min(channels, channel_begin + channel_block);

        #pragma omp parallel for schedule(static)
        for (int64_t c = channel_begin; c < channel_end; ++c) {
            const float* row = weight + c * width;
            int8_t* q_row = quantized + c * width;
            float* deq_row = dequantized + c * width;
            const float channel_scale = scale[c];

            // Exact zero is a supported scale parameter.  Do not divide by it
            // and do not substitute an epsilon or another channel's scale.
            if (channel_scale == 0.0f) {
                for (int64_t j = 0; j < width; ++j) {
                    q_row[j] = 0;
                    deq_row[j] = 0.0f;
                }
                continue;
            }

            for (int64_t element_begin = 0; element_begin < width;
                 element_begin += element_block) {
                const int64_t element_end =
                    std::min(width, element_begin + element_block);
                for (int64_t j = element_begin; j < element_end; ++j) {
                    // Use direct IEEE float division so the native backend has
                    // the same rounding boundary as the PyTorch reference.
                    // A reciprocal multiply can differ by one ULP near a tie.
                    const float scaled = row[j] / channel_scale;
                    float rounded = std::nearbyintf(scaled);
                    long code = static_cast<long>(rounded);
                    if (code < qmin) {
                        code = qmin;
                    } else if (code > qmax) {
                        code = qmax;
                    }

                    q_row[j] = static_cast<int8_t>(code);
                    deq_row[j] = static_cast<float>(code) * channel_scale;
                }
            }
        }
    }
    return kOk;
}

// Straight-through estimator for the weight is identity: grad_weight equals
// grad_dequantized.  This kernel only accumulates the scale gradient:
// d(dequant[c,j]) / d(scale[c]) = q[c,j], with integer codes treated as fixed.
//
// Float64 accumulation gives a canonical order-independent-ish reduction for
// the small per-channel sum and avoids losing tiny contributions to larger
// terms.  The result is cast back to float32 for autograd.
int qat_scale_backward_f32(const float* grad_dequantized, const int8_t* quantized,
                           float* grad_scale, int64_t channels, int64_t width) {
    if (grad_dequantized == nullptr || quantized == nullptr ||
        grad_scale == nullptr || !valid_layout(channels, width)) {
        return kInvalidArgument;
    }

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < channels; ++c) {
        const float* grad_row = grad_dequantized + c * width;
        const int8_t* q_row = quantized + c * width;
        double accumulation = 0.0;
        for (int64_t j = 0; j < width; ++j) {
            accumulation += static_cast<double>(grad_row[j]) *
                            static_cast<double>(q_row[j]);
        }
        grad_scale[c] = static_cast<float>(accumulation);
    }
    return kOk;
}

}  // extern "C"
