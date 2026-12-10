#pragma once

#include <torch/extension.h>
#include <c10/util/Half.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fused_silu_residual {

#ifdef __CUDACC__
#define FSR_HOST_DEVICE __host__ __device__
#else
#define FSR_HOST_DEVICE
#endif

// Convert the supported storage scalar types to the float32 value used for
// every arithmetic operation. All accumulation is performed in float32 so that
// half precision inputs do not lose precision inside the kernel.
FSR_HOST_DEVICE inline float to_float(float v) { return v; }
FSR_HOST_DEVICE inline float to_float(at::Half v) {
  // Explicit conversion through the half's float operator.
  return static_cast<float>(v);
}
FSR_HOST_DEVICE inline double to_float(double v) { return v; }

template <typename scalar_t>
struct ComputeType {
  using type = float;
};
template <>
struct ComputeType<double> {
  using type = double;
};

template <typename scalar_t>
FSR_HOST_DEVICE inline scalar_t
from_float(typename ComputeType<scalar_t>::type v);

template <>
FSR_HOST_DEVICE inline float from_float<float>(float v) {
  return v;
}

template <>
FSR_HOST_DEVICE inline at::Half from_float<at::Half>(float v) {
  return at::Half(v);
}

template <>
FSR_HOST_DEVICE inline double from_float<double>(double v) {
  return v;
}

// Numerically stable sigmoid. The branch keeps the exponent magnitude bounded
// for large positive and negative inputs. This is the exact definition, not an
// approximation.
template <typename T>
FSR_HOST_DEVICE inline T stable_sigmoid(T x) {
  if (x >= 0.0f) {
    return T(1) / (T(1) + std::exp(-x));
  }
  const T e = std::exp(x);
  return e / (T(1) + e);
}

// silu(x) = x * sigmoid(x)
template <typename T>
FSR_HOST_DEVICE inline T silu(T x) {
  return x * stable_sigmoid<T>(x);
}

// silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
template <typename T>
FSR_HOST_DEVICE inline T silu_grad(T x) {
  const T s = stable_sigmoid<T>(x);
  return s * (T(1) + x * (T(1) - s));
}

// Validate the forward inputs and return the common number of elements.
inline int64_t check_inputs(const at::Tensor& x, const at::Tensor& residual) {
  TORCH_CHECK(x.sizes() == residual.sizes(),
              "fused_silu_residual: x and residual must have the same shape, got ",
              x.sizes(), " vs ", residual.sizes());
  TORCH_CHECK(x.scalar_type() == residual.scalar_type(),
              "fused_silu_residual: x and residual must have the same dtype, got ",
              x.scalar_type(), " vs ", residual.scalar_type());
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kDouble,
              "fused_silu_residual: only float64, float32 and float16 tensors are supported, got ",
              x.scalar_type());
  TORCH_CHECK(x.device() == residual.device(),
              "fused_silu_residual: x and residual must be on the same device");
  TORCH_CHECK(x.is_floating_point(), "fused_silu_residual: x must be floating point");
  return x.numel();
}

}  // namespace fused_silu_residual

// Device-specific entry points. CUDA definitions only exist in builds that
// compile cuda_kernel.cu.
namespace fused_silu_residual {

at::Tensor cpu_forward(const at::Tensor& x, const at::Tensor& residual);
std::vector<at::Tensor> cpu_backward(const at::Tensor& x,
                                     const at::Tensor& grad_output);
at::Tensor cuda_forward(const at::Tensor& x, const at::Tensor& residual);
std::vector<at::Tensor> cuda_backward(const at::Tensor& x,
                                      const at::Tensor& grad_output);

}  // namespace fused_silu_residual
