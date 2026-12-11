#include "fft_batch.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <vector>

namespace {

using Complex = std::complex<double>;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr int kDirectLimit = 32;
constexpr double kLargeAmplitude = 1.0e100;

int smallest_prime_factor(int n) {
    if (n % 2 == 0) {
        return 2;
    }
    for (int p = 3; static_cast<long long>(p) * p <= n; p += 2) {
        if (n % p == 0) {
            return p;
        }
    }
    return n;
}

/* Direct DFT for small blocks and prime blocks selected by the planner. */
void direct_dft(const Complex *input, Complex *output, int n, int sign,
                double input_gain) {
    if (n == 0) {
        return;
    }

    const Complex root = std::polar(1.0, sign * kTwoPi / static_cast<double>(n));
    Complex frequency_root = 1.0;

    for (int k = 0; k < n; ++k) {
        Complex sum = 0.0;
        Complex twiddle = 1.0;
        for (int j = 0; j < n; ++j) {
            sum += (input[j] * input_gain) * twiddle;
            twiddle *= frequency_root;
        }
        output[k] = sum;
        frequency_root *= root;
    }
}

/*
 * Bluestein converts an arbitrary-length DFT into a power-of-two linear
 * convolution.  It is only used for prime or highly composite blocks whose
 * factor decomposition would otherwise choose an expensive large prime.
 */
void bluestein_dft(const Complex *input, Complex *output, int n, int sign,
                   double input_gain) {
    int convolution_length = 1;
    while (convolution_length < 2 * n - 1) {
        convolution_length <<= 1;
    }

    std::vector<Complex> spectrum(convolution_length, Complex(0.0, 0.0));
    std::vector<Complex> work_a(convolution_length, Complex(0.0, 0.0));
    std::vector<Complex> work_h(convolution_length, Complex(0.0, 0.0));

    for (int i = 0; i < n; ++i) {
        const double phase =
            sign * kPi * static_cast<double>(i) * static_cast<double>(i) /
            static_cast<double>(n);
        work_a[i] = input[i] * input_gain * std::polar(1.0, phase);
    }

    work_h[0] = Complex(1.0, 0.0);
    for (int lag = 1; lag < n; ++lag) {
        const double phase =
            -sign * kPi * static_cast<double>(lag) * static_cast<double>(lag) /
            static_cast<double>(n);
        const Complex chirp = std::polar(1.0, phase);
        work_h[lag] = chirp;
        work_h[convolution_length - lag] = chirp;
    }

    void fft_core(const Complex *, Complex *, int, int, double);

    fft_core(work_a.data(), spectrum.data(), convolution_length, sign, 1.0);
    fft_core(work_h.data(), work_a.data(), convolution_length, sign, 1.0);

    for (int i = 0; i < convolution_length; ++i) {
        spectrum[i] *= work_a[i];
    }

    fft_core(spectrum.data(), work_h.data(), convolution_length, -sign, 1.0);
    const double inverse_scale = 1.0 / static_cast<double>(convolution_length);

    for (int k = 0; k < n; ++k) {
        const double phase =
            sign * kPi * static_cast<double>(k) * static_cast<double>(k) /
            static_cast<double>(n);
        output[k] = work_h[k] * inverse_scale * std::polar(1.0, phase);
    }
}

/*
 * Natural-order Cooley-Tukey decomposition.
 *
 * For N = p*q, input index n = l + p*j and output index k = k2 + q*k1:
 *   X[k2 + q*k1] =
 *       DFT_p_l( DFT_q_j(x[l + p*j]) * W_N^(l*k2) )[k1].
 *
 * Every recursive call returns natural frequency order, so batch rows and
 * segment lengths never share mutable frequency state.
 */
void fft_core(const Complex *input, Complex *output, int n, int sign,
              double input_gain) {
    if (n <= kDirectLimit) {
        direct_dft(input, output, n, sign, input_gain);
        return;
    }

    const int factor = smallest_prime_factor(n);
    if (factor == n || factor > kDirectLimit) {
        bluestein_dft(input, output, n, sign, input_gain);
        return;
    }

    const int q = n / factor;
    std::vector<Complex> twiddled(n);
    std::vector<Complex> column(q);
    std::vector<Complex> column_spectrum(q);

    const Complex root_n =
        std::polar(1.0, sign * kTwoPi / static_cast<double>(n));
    Complex root_l = Complex(1.0, 0.0);

    for (int l = 0; l < factor; ++l) {
        for (int j = 0; j < q; ++j) {
            column[j] = input[l + factor * j] * input_gain;
        }

        fft_core(column.data(), column_spectrum.data(), q, sign, 1.0);

        Complex twiddle = Complex(1.0, 0.0);
        for (int k2 = 0; k2 < q; ++k2) {
            twiddled[l + factor * k2] = column_spectrum[k2] * twiddle;
            twiddle *= root_l;
        }
        root_l *= root_n;
    }

    std::vector<Complex> row(factor);
    std::vector<Complex> row_spectrum(factor);

    for (int k2 = 0; k2 < q; ++k2) {
        for (int l = 0; l < factor; ++l) {
            row[l] = twiddled[l + factor * k2];
        }

        fft_core(row.data(), row_spectrum.data(), factor, sign, 1.0);

        for (int k1 = 0; k1 < factor; ++k1) {
            output[k2 + q * k1] = row_spectrum[k1];
        }
    }
}

double finite_maximum_amplitude(const double *interleaved, int n) {
    double maximum = 0.0;
    for (int i = 0; i < 2 * n; ++i) {
        const double value = interleaved[i];
        if (std::isfinite(value)) {
            maximum = std::max(maximum, std::fabs(value));
        }
    }
    return maximum;
}

void radix2_fft_inplace(Complex *data, int n, int sign) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }

    for (int length = 2; length <= n; length <<= 1) {
        const int half = length >> 1;
        const Complex stage_root =
            std::polar(1.0, sign * kTwoPi / static_cast<double>(length));

        for (int start = 0; start < n; start += length) {
            Complex twiddle = Complex(1.0, 0.0);
            for (int offset = 0; offset < half; ++offset) {
                const Complex even = data[start + offset];
                const Complex odd = data[start + offset + half] * twiddle;
                data[start + offset] = even + odd;
                data[start + offset + half] = even - odd;
                twiddle *= stage_root;
            }
        }
    }
}

/*
 * Batch Bluestein path for long non-power-of-two rows.  The convolution
 * kernel spectrum depends only on N and the exponent sign, so it is built
 * once for the whole batch while each row gets its own padded work array.
 */
int bluestein_batch_transform(const double *input, double *output, int batch,
                             int n, int sign) {
    int convolution_length = 1;
    while (convolution_length < 2 * n - 1) {
        convolution_length <<= 1;
    }

    std::vector<Complex> kernel_spectrum(convolution_length, Complex(0.0, 0.0));
    std::vector<Complex> work(convolution_length, Complex(0.0, 0.0));

    kernel_spectrum[0] = Complex(1.0, 0.0);
    for (int lag = 1; lag < n; ++lag) {
        const double phase =
            -sign * kPi * static_cast<double>(lag) * static_cast<double>(lag) /
            static_cast<double>(n);
        const Complex chirp = std::polar(1.0, phase);
        kernel_spectrum[lag] = chirp;
        kernel_spectrum[convolution_length - lag] = chirp;
    }
    radix2_fft_inplace(kernel_spectrum.data(), convolution_length, sign);

    const double inverse_scale = 1.0 / static_cast<double>(convolution_length);

    for (int b = 0; b < batch; ++b) {
        const size_t row_offset = static_cast<size_t>(b) * n * 2;
        const double *input_row = input + row_offset;
        Complex *output_row =
            reinterpret_cast<Complex *>(output + row_offset);

        double input_gain = 1.0;
        double output_restore = 1.0;
        const double maximum = finite_maximum_amplitude(input_row, n);
        if (maximum > kLargeAmplitude) {
            input_gain = 1.0 / maximum;
            output_restore = maximum;
        }

        std::fill(work.begin(), work.end(), Complex(0.0, 0.0));
        const Complex *input_complex = reinterpret_cast<const Complex *>(input_row);
        for (int i = 0; i < n; ++i) {
            const double phase =
                sign * kPi * static_cast<double>(i) * static_cast<double>(i) /
                static_cast<double>(n);
            work[i] = input_complex[i] * input_gain * std::polar(1.0, phase);
        }

        radix2_fft_inplace(work.data(), convolution_length, sign);
        for (int i = 0; i < convolution_length; ++i) {
            work[i] *= kernel_spectrum[i];
        }
        radix2_fft_inplace(work.data(), convolution_length, -sign);

        for (int k = 0; k < n; ++k) {
            const double phase =
                sign * kPi * static_cast<double>(k) * static_cast<double>(k) /
                static_cast<double>(n);
            output_row[k] =
                work[k] * inverse_scale * std::polar(1.0, phase) * output_restore;
        }
    }
    return CFB_OK;
}

int transform_segment(const double *input, double *output, int n, int sign) {
    if (n == 0) {
        return CFB_OK;
    }

    double input_gain = 1.0;
    double output_restore = 1.0;
    const double maximum = finite_maximum_amplitude(input, n);
    if (maximum > kLargeAmplitude) {
        input_gain = 1.0 / maximum;
        output_restore = maximum;
    }

    const Complex *complex_input = reinterpret_cast<const Complex *>(input);
    Complex *complex_output = reinterpret_cast<Complex *>(output);

    if ((n & (n - 1)) == 0) {
        for (int i = 0; i < n; ++i) {
            complex_output[i] = complex_input[i] * input_gain;
        }
        radix2_fft_inplace(complex_output, n, sign);
    } else {
        fft_core(complex_input, complex_output, n, sign, input_gain);
    }

    if (output_restore != 1.0) {
        for (int k = 0; k < n; ++k) {
            complex_output[k] *= output_restore;
        }
    }
    return CFB_OK;
}

int naive_segment(const double *input, double *output, int n, int sign) {
    if (n == 0) {
        return CFB_OK;
    }
    const Complex *complex_input = reinterpret_cast<const Complex *>(input);
    Complex *complex_output = reinterpret_cast<Complex *>(output);
    direct_dft(complex_input, complex_output, n, sign, 1.0);
    return CFB_OK;
}

bool valid_sign(int sign) {
    return sign == -1 || sign == 1;
}

bool uses_batch_bluestein(int batch, int n) {
    return batch >= 4 && n > kDirectLimit * 2 && (n & (n - 1)) != 0;
}

size_t bluestein_scratch_bytes(int n) {
    int convolution_length = 1;
    while (convolution_length < 2 * n - 1) {
        convolution_length <<= 1;
    }
    return static_cast<size_t>(2) * static_cast<size_t>(convolution_length) *
           sizeof(Complex);
}

}  // namespace

extern "C" const char *cfb_version(void) {
    return "1.0.0";
}

extern "C" int cfb_transform_batch(const double *input_interleaved,
                                   double *output_interleaved,
                                   int32_t batch, int32_t n, int32_t sign,
                                   const cfb_options *options) {
    (void)options;
    try {
        if (input_interleaved == nullptr || output_interleaved == nullptr) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (batch < 0 || n < 0 || !valid_sign(sign)) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (batch == 0 || n == 0) {
            return CFB_OK;
        }
        const size_t complex_count = static_cast<size_t>(batch) *
                                     static_cast<size_t>(n);
        if (complex_count > std::numeric_limits<size_t>::max() / 2) {
            return CFB_E_TOO_LARGE;
        }

        if (uses_batch_bluestein(batch, n)) {
            return bluestein_batch_transform(
                input_interleaved, output_interleaved, batch, n, sign);
        }

        for (int32_t b = 0; b < batch; ++b) {
            const size_t offset = static_cast<size_t>(b) * n * 2;
            const int status = transform_segment(
                input_interleaved + offset, output_interleaved + offset,
                n, sign);
            if (status != CFB_OK) {
                return status;
            }
        }
        return CFB_OK;
    } catch (const std::bad_alloc &) {
        return CFB_E_NO_MEMORY;
    } catch (...) {
        return CFB_E_INTERNAL;
    }
}

extern "C" int cfb_transform_segments(const double *input_interleaved,
                                      double *output_interleaved,
                                      const size_t *offsets_complex,
                                      int32_t count, int32_t sign,
                                      const cfb_options *options) {
    (void)options;
    try {
        if (input_interleaved == nullptr || output_interleaved == nullptr ||
            offsets_complex == nullptr) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (count < 0 || !valid_sign(sign)) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (count == 0) {
            return CFB_OK;
        }
        if (offsets_complex[0] != 0) {
            return CFB_E_INVALID_ARGUMENT;
        }

        for (int32_t i = 0; i < count; ++i) {
            const size_t begin = offsets_complex[i];
            const size_t end = offsets_complex[i + 1];
            if (end < begin) {
                return CFB_E_INVALID_ARGUMENT;
            }
            const int n = static_cast<int>(end - begin);
            const size_t double_offset = begin * 2;
            const int status = transform_segment(
                input_interleaved + double_offset,
                output_interleaved + double_offset, n, sign);
            if (status != CFB_OK) {
                return status;
            }
        }
        return CFB_OK;
    } catch (const std::bad_alloc &) {
        return CFB_E_NO_MEMORY;
    } catch (...) {
        return CFB_E_INTERNAL;
    }
}

extern "C" int cfb_naive_batch(const double *input_interleaved,
                               double *output_interleaved, int32_t batch,
                               int32_t n, int32_t sign) {
    try {
        if (input_interleaved == nullptr || output_interleaved == nullptr) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (batch < 0 || n < 0 || !valid_sign(sign)) {
            return CFB_E_INVALID_ARGUMENT;
        }
        if (batch == 0 || n == 0) {
            return CFB_OK;
        }
        for (int32_t b = 0; b < batch; ++b) {
            const size_t offset = static_cast<size_t>(b) * n * 2;
            const int status = naive_segment(
                input_interleaved + offset, output_interleaved + offset,
                n, sign);
            if (status != CFB_OK) {
                return status;
            }
        }
        return CFB_OK;
    } catch (const std::bad_alloc &) {
        return CFB_E_NO_MEMORY;
    } catch (...) {
        return CFB_E_INTERNAL;
    }
}

extern "C" size_t cfb_estimated_scratch_bytes(int32_t batch, int32_t n) {
    if (batch <= 0 || n <= 0) {
        return 0;
    }
    if (uses_batch_bluestein(batch, n)) {
        return bluestein_scratch_bytes(n);
    }
    return 0;
}
