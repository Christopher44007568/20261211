#include "fused_silu_residual.h"

#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <cstdint>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace fused_silu_residual {

namespace {

#if defined(__x86_64__) || defined(_M_X64)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
// AVX2 expf built from exp(x) = 2^(x * log2(e)). The degree-6 polynomial
// keeps relative error around 1e-7, well inside the 1e-6 kernel budget.
// Overflow and underflow follow the IEEE expf behavior.
inline __m256 exp256_ps(__m256 x) {
  const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);

  __m256 t = _mm256_fmadd_ps(x, log2e, half);
  __m256 flt = _mm256_floor_ps(t);
  // f = x*log2(e) - floor(...) lies in [-0.5, 0.5).
  __m256 f = _mm256_sub_ps(t, flt);
  f = _mm256_fmadd_ps(x, log2e, _mm256_sub_ps(_mm256_setzero_ps(), flt));

  // Coefficients from a degree-6 least-squares fit of 2^f on [-0.5, 0.5].
  const __m256 c6 = _mm256_set1_ps(0.00015465312f);
  const __m256 c5 = _mm256_set1_ps(0.0013395280f);
  const __m256 c4 = _mm256_set1_ps(0.0096180402f);
  const __m256 c3 = _mm256_set1_ps(0.055503406f);
  const __m256 c2 = _mm256_set1_ps(0.24022651f);
  const __m256 c1 = _mm256_set1_ps(0.69314720f);
  __m256 p = c6;
  p = _mm256_fmadd_ps(p, f, c5);
  p = _mm256_fmadd_ps(p, f, c4);
  p = _mm256_fmadd_ps(p, f, c3);
  p = _mm256_fmadd_ps(p, f, c2);
  p = _mm256_fmadd_ps(p, f, c1);
  p = _mm256_fmadd_ps(p, f, one);

  // Scale by 2^n through the exponent field, with saturation to zero or inf.
  __m256i n = _mm256_cvtps_epi32(flt);
  const __m256 underflow = _mm256_cmp_ps(flt, _mm256_set1_ps(-126.0f),
                                         _CMP_LT_OQ);
  const __m256 overflow = _mm256_cmp_ps(flt, _mm256_set1_ps(127.0f),
                                        _CMP_GT_OQ);
  n = _mm256_max_epi32(n, _mm256_set1_epi32(-126));
  n = _mm256_min_epi32(n, _mm256_set1_epi32(127));
  n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
  __m256 result = _mm256_mul_ps(p, _mm256_castsi256_ps(n));
  result = _mm256_andnot_ps(underflow, result);
  const __m256 inf = _mm256_castsi256_ps(
      _mm256_set1_epi32(static_cast<int>(0x7f800000)));
  result = _mm256_blendv_ps(result, inf, overflow);
  return result;
}

inline __m256 sigmoid256_ps(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 abs_mask = _mm256_castsi256_ps(
      _mm256_set1_epi32(static_cast<int>(0x7fffffff)));
  const __m256 ax = _mm256_and_ps(x, abs_mask);
  // 1 / (1 + exp(-|x|), then flip to exp(x)/(1+exp(x)) for x < 0.
  const __m256 s_pos = _mm256_div_ps(
      one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, ax))));
  const __m256 s_neg = _mm256_sub_ps(one, s_pos);
  const __m256 mask = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
  return _mm256_blendv_ps(s_pos, s_neg, mask);
}

void forward_fp16_avx2(const at::Half* x_ptr,
                       const at::Half* r_ptr,
                       at::Half* y_ptr,
                       int64_t numel) {
  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    int64_t i = begin;
    const int64_t vec_end = begin + ((end - begin) / 8) * 8;
    for (; i < vec_end; i += 8) {
      const __m128i xh = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(x_ptr + i));
      const __m128i rh = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(r_ptr + i));
      const __m256 xf = _mm256_cvtph_ps(xh);
      const __m256 rf = _mm256_cvtph_ps(rh);
      const __m256 sig = sigmoid256_ps(xf);
      const __m256 yf = _mm256_fmadd_ps(xf, sig, rf);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(y_ptr + i),
                       _mm256_cvtps_ph(yf, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < end; ++i) {
      const float xv = to_float(x_ptr[i]);
      const float rv = to_float(r_ptr[i]);
      y_ptr[i] = from_float<at::Half>(silu(xv) + rv);
    }
  });
}

void backward_fp16_avx2(const at::Half* x_ptr,
                        const at::Half* dy_ptr,
                        at::Half* dx_ptr,
                        at::Half* dr_ptr,
                        int64_t numel) {
  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    int64_t i = begin;
    const int64_t vec_end = begin + ((end - begin) / 8) * 8;
    for (; i < vec_end; i += 8) {
      const __m128i xh = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(x_ptr + i));
      const __m128i dyh = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(dy_ptr + i));
      const __m256 xf = _mm256_cvtph_ps(xh);
      const __m256 dy = _mm256_cvtph_ps(dyh);
      const __m256 sig = sigmoid256_ps(xf);
      const __m256 one = _mm256_set1_ps(1.0f);
      const __m256 grad_silu = _mm256_mul_ps(
          sig, _mm256_fmadd_ps(
                   xf, _mm256_sub_ps(one, sig), one));
      const __m256 gx = _mm256_mul_ps(dy, grad_silu);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dx_ptr + i),
                       _mm256_cvtps_ph(gx, _MM_FROUND_TO_NEAREST_INT));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dr_ptr + i), dyh);
    }
    for (; i < end; ++i) {
      const float xv = to_float(x_ptr[i]);
      const float dy = to_float(dy_ptr[i]);
      dx_ptr[i] = from_float<at::Half>(dy * silu_grad(xv));
      dr_ptr[i] = from_float<at::Half>(dy);
    }
  });
}

inline bool avx2_f16c_available() {
  return __builtin_cpu_supports("avx2") &&
         __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("f16c");
}

#pragma GCC pop_options
#endif  // x86_64

template <typename scalar_t>
void forward_contiguous_impl(const scalar_t* x_ptr,
                             const scalar_t* r_ptr,
                             scalar_t* y_ptr,
                             int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const compute_t x = to_float(x_ptr[i]);
      const compute_t r = to_float(r_ptr[i]);
      y_ptr[i] = from_float<scalar_t>(silu<compute_t>(x) + r);
    }
  });
}

template <typename scalar_t>
void forward_strided_impl(const at::Tensor& x,
                          const at::Tensor& residual,
                          at::Tensor& output) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t numel = x.numel();
  const int64_t ndim = x.dim();
  const int64_t* sizes = x.sizes().data();
  const int64_t* x_strides = x.strides().data();
  const int64_t* r_strides = residual.strides().data();
  const int64_t* y_strides = output.strides().data();
  const scalar_t* x_ptr = x.data_ptr<scalar_t>();
  const scalar_t* r_ptr = residual.data_ptr<scalar_t>();
  scalar_t* y_ptr = output.data_ptr<scalar_t>();

  // Common 2D non-contiguous case: fixed row base and a constant column
  // stride for each tensor. This avoids the per-element coordinate decode.
  if (ndim == 2) {
    const int64_t rows = sizes[0];
    const int64_t cols = sizes[1];
    const int64_t xs0 = x_strides[0], xs1 = x_strides[1];
    const int64_t rs0 = r_strides[0], rs1 = r_strides[1];
    const int64_t ys0 = y_strides[0], ys1 = y_strides[1];
    at::parallel_for(0, rows, 64, [&](int64_t r0, int64_t r1) {
      for (int64_t row = r0; row < r1; ++row) {
        const int64_t xb = row * xs0;
        const int64_t rb = row * rs0;
        const int64_t yb = row * ys0;
        for (int64_t col = 0; col < cols; ++col) {
          const compute_t xv = to_float(x_ptr[xb + col * xs1]);
          const compute_t rv = to_float(r_ptr[rb + col * rs1]);
          y_ptr[yb + col * ys1] =
              from_float<scalar_t>(silu<compute_t>(xv) + rv);
        }
      }
    });
    return;
  }

  // Convert storage strides into linear-index deltas so the per-element loop
  // only maintains three running offsets. Linear index i has the same
  // row-major coordinates as the logical shape, so incrementing i by one adds
  // the last dimension's stride, and each wrap adds one stride of the parent
  // dimension. Dimensions of size 1 contribute zero, covering zero strides.
  std::vector<int64_t> x_lin(ndim, 0), r_lin(ndim, 0), y_lin(ndim, 0);
  std::vector<int64_t> wrap(ndim, 0);
  for (int64_t dim = 0; dim < ndim; ++dim) {
    x_lin[dim] = sizes[dim] > 1 ? x_strides[dim] : 0;
    r_lin[dim] = sizes[dim] > 1 ? r_strides[dim] : 0;
    y_lin[dim] = sizes[dim] > 1 ? y_strides[dim] : 0;
    wrap[dim] = sizes[dim];
  }

  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      int64_t remainder = i;
      int64_t x_off = 0;
      int64_t r_off = 0;
      int64_t y_off = 0;
      for (int64_t dim = ndim - 1; dim >= 0; --dim) {
        if (wrap[dim] <= 1) {
          continue;
        }
        const int64_t coord = remainder % wrap[dim];
        remainder /= wrap[dim];
        x_off += coord * x_lin[dim];
        r_off += coord * r_lin[dim];
        y_off += coord * y_lin[dim];
      }
      const compute_t xv = to_float(x_ptr[x_off]);
      const compute_t rv = to_float(r_ptr[r_off]);
      y_ptr[y_off] = from_float<scalar_t>(silu<compute_t>(xv) + rv);
    }
  });
}

template <typename scalar_t>
void backward_contiguous_impl(const scalar_t* x_ptr,
                              const scalar_t* dy_ptr,
                              scalar_t* dx_ptr,
                              scalar_t* dr_ptr,
                              int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const compute_t x = to_float(x_ptr[i]);
      const compute_t dy = to_float(dy_ptr[i]);
      dx_ptr[i] = from_float<scalar_t>(dy * silu_grad<compute_t>(x));
      dr_ptr[i] = from_float<scalar_t>(dy);
    }
  });
}

template <typename scalar_t>
void backward_strided_impl(const at::Tensor& x,
                           const at::Tensor& grad_output,
                           at::Tensor& grad_x,
                           at::Tensor& grad_residual) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t numel = x.numel();
  const int64_t ndim = x.dim();
  const int64_t* sizes = x.sizes().data();
  const int64_t* x_strides = x.strides().data();
  const int64_t* dy_strides = grad_output.strides().data();
  const int64_t* dx_strides = grad_x.strides().data();
  const int64_t* dr_strides = grad_residual.strides().data();
  const scalar_t* x_ptr = x.data_ptr<scalar_t>();
  const scalar_t* dy_ptr = grad_output.data_ptr<scalar_t>();
  scalar_t* dx_ptr = grad_x.data_ptr<scalar_t>();
  scalar_t* dr_ptr = grad_residual.data_ptr<scalar_t>();

  if (ndim == 2) {
    const int64_t rows = sizes[0];
    const int64_t cols = sizes[1];
    const int64_t xs0 = x_strides[0], xs1 = x_strides[1];
    const int64_t dys0 = dy_strides[0], dys1 = dy_strides[1];
    const int64_t dxs0 = dx_strides[0], dxs1 = dx_strides[1];
    const int64_t drs0 = dr_strides[0], drs1 = dr_strides[1];
    at::parallel_for(0, rows, 64, [&](int64_t r0, int64_t r1) {
      for (int64_t row = r0; row < r1; ++row) {
        const int64_t xb = row * xs0, dyb = row * dys0;
        const int64_t dxb = row * dxs0, drb = row * drs0;
        for (int64_t col = 0; col < cols; ++col) {
          const compute_t xv = to_float(x_ptr[xb + col * xs1]);
          const compute_t dyv = to_float(dy_ptr[dyb + col * dys1]);
          dx_ptr[dxb + col * dxs1] =
              from_float<scalar_t>(dyv * silu_grad<compute_t>(xv));
          dr_ptr[drb + col * drs1] = from_float<scalar_t>(dyv);
        }
      }
    });
    return;
  }

  std::vector<int64_t> x_lin(ndim, 0), dy_lin(ndim, 0);
  std::vector<int64_t> dx_lin(ndim, 0), dr_lin(ndim, 0), wrap(ndim, 0);
  for (int64_t dim = 0; dim < ndim; ++dim) {
    x_lin[dim] = sizes[dim] > 1 ? x_strides[dim] : 0;
    dy_lin[dim] = sizes[dim] > 1 ? dy_strides[dim] : 0;
    dx_lin[dim] = sizes[dim] > 1 ? dx_strides[dim] : 0;
    dr_lin[dim] = sizes[dim] > 1 ? dr_strides[dim] : 0;
    wrap[dim] = sizes[dim];
  }

  at::parallel_for(0, numel, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      int64_t remainder = i;
      int64_t x_off = 0, dy_off = 0, dx_off = 0, dr_off = 0;
      for (int64_t dim = ndim - 1; dim >= 0; --dim) {
        if (wrap[dim] <= 1) {
          continue;
        }
        const int64_t coord = remainder % wrap[dim];
        remainder /= wrap[dim];
        x_off += coord * x_lin[dim];
        dy_off += coord * dy_lin[dim];
        dx_off += coord * dx_lin[dim];
        dr_off += coord * dr_lin[dim];
      }
      const compute_t xv = to_float(x_ptr[x_off]);
      const compute_t dyv = to_float(dy_ptr[dy_off]);
      dx_ptr[dx_off] = from_float<scalar_t>(dyv * silu_grad<compute_t>(xv));
      dr_ptr[dr_off] = from_float<scalar_t>(dyv);
    }
  });
}

template <typename scalar_t>
at::Tensor forward_typed(const at::Tensor& x, const at::Tensor& residual) {
  at::Tensor output = at::empty_like(x);
  const int64_t numel = x.numel();
  if (numel == 0) {
    return output;
  }
  if (x.is_contiguous() && residual.is_contiguous() && output.is_contiguous()) {
#if defined(__x86_64__) || defined(_M_X64)
    if constexpr (std::is_same<scalar_t, at::Half>::value) {
      if (avx2_f16c_available()) {
        forward_fp16_avx2(x.data_ptr<at::Half>(),
                          residual.data_ptr<at::Half>(),
                          output.data_ptr<at::Half>(), numel);
        return output;
      }
    }
#endif
    forward_contiguous_impl<scalar_t>(x.data_ptr<scalar_t>(),
                                      residual.data_ptr<scalar_t>(),
                                      output.data_ptr<scalar_t>(), numel);
  } else {
    forward_strided_impl<scalar_t>(x, residual, output);
  }
  return output;
}

template <typename scalar_t>
std::vector<at::Tensor> backward_typed(const at::Tensor& x,
                                       const at::Tensor& grad_output) {
  at::Tensor grad_x = at::empty_like(x);
  at::Tensor grad_residual = at::empty_like(x);
  const int64_t numel = x.numel();
  if (numel == 0) {
    return {grad_x, grad_residual};
  }
  if (x.is_contiguous() && grad_output.is_contiguous() &&
      grad_x.is_contiguous() && grad_residual.is_contiguous()) {
#if defined(__x86_64__) || defined(_M_X64)
    if constexpr (std::is_same<scalar_t, at::Half>::value) {
      if (avx2_f16c_available()) {
        backward_fp16_avx2(x.data_ptr<at::Half>(),
                           grad_output.data_ptr<at::Half>(),
                           grad_x.data_ptr<at::Half>(),
                           grad_residual.data_ptr<at::Half>(), numel);
        return {grad_x, grad_residual};
      }
    }
#endif
    backward_contiguous_impl<scalar_t>(
        x.data_ptr<scalar_t>(), grad_output.data_ptr<scalar_t>(),
        grad_x.data_ptr<scalar_t>(), grad_residual.data_ptr<scalar_t>(), numel);
  } else {
    backward_strided_impl<scalar_t>(x, grad_output, grad_x, grad_residual);
  }
  return {grad_x, grad_residual};
}

}  // namespace

at::Tensor cpu_forward(const at::Tensor& x, const at::Tensor& residual) {
  check_inputs(x, residual);
  if (x.scalar_type() == at::kFloat) {
    return forward_typed<float>(x, residual);
  }
  if (x.scalar_type() == at::kDouble) {
    return forward_typed<double>(x, residual);
  }
  return forward_typed<at::Half>(x, residual);
}

std::vector<at::Tensor> cpu_backward(const at::Tensor& x,
                                     const at::Tensor& grad_output) {
  TORCH_CHECK(x.sizes() == grad_output.sizes(),
              "fused_silu_residual backward: shape mismatch");
  TORCH_CHECK(x.scalar_type() == grad_output.scalar_type(),
              "fused_silu_residual backward: dtype mismatch");
  if (x.numel() == 0) {
    return {at::empty_like(x), at::empty_like(x)};
  }
  if (x.scalar_type() == at::kFloat) {
    return backward_typed<float>(x, grad_output);
  }
  if (x.scalar_type() == at::kDouble) {
    return backward_typed<double>(x, grad_output);
  }
  return backward_typed<at::Half>(x, grad_output);
}

}  // namespace fused_silu_residual
