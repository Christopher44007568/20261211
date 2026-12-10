#include "fused_silu_residual.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <vector>

namespace fused_silu_residual {

namespace {

constexpr int kThreadsPerBlock = 256;

inline int grid_size_for(int64_t numel) {
  const int64_t blocks =
      (numel + kThreadsPerBlock - 1) / kThreadsPerBlock;
  const int64_t max_blocks = 4096;
  return static_cast<int>(std::min<int64_t>(blocks, max_blocks));
}

// Vectorized contiguous forward. Four float or two half elements are loaded
// per transaction; a scalar tail handles every odd or unaligned remainder, so
// no tail element is skipped and no padding is read past the allocation.
__global__ void fused_forward_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ r4,
    float4* __restrict__ y4,
    int64_t vec_count) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < vec_count; i += stride) {
    const float4 xv = x4[i];
    const float4 rv = r4[i];
    float4 out;
    out.x = silu<float>(xv.x) + rv.x;
    out.y = silu<float>(xv.y) + rv.y;
    out.z = silu<float>(xv.z) + rv.z;
    out.w = silu<float>(xv.w) + rv.w;
    y4[i] = out;
  }
}

template <typename scalar_t>
__global__ void fused_forward_tail_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    scalar_t* __restrict__ output,
    int64_t begin,
    int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = begin + tid; i < numel; i += stride) {
    const compute_t xv = to_float(x[i]);
    const compute_t rv = to_float(residual[i]);
    output[i] = from_float<scalar_t>(silu<compute_t>(xv) + rv);
  }
}

__global__ void fused_forward_half2_kernel(
    const __half2* __restrict__ x2,
    const __half2* __restrict__ r2,
    __half2* __restrict__ y2,
    int64_t vec_count) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < vec_count; i += stride) {
    const __half2 xv = x2[i];
    const __half2 rv = r2[i];
    const float x0 = __half2float(xv.x);
    const float x1 = __half2float(xv.y);
    __half2 out;
    out.x = __float2half(silu<float>(x0) + __half2float(rv.x));
    out.y = __float2half(silu<float>(x1) + __half2float(rv.y));
    y2[i] = out;
  }
}

__global__ void fused_backward_vec4_kernel(
    const float4* __restrict__ x4,
    const float4* __restrict__ dy4,
    float4* __restrict__ dx4,
    float4* __restrict__ dr4,
    int64_t vec_count) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < vec_count; i += stride) {
    const float4 xv = x4[i];
    const float4 dy = dy4[i];
    float4 gx;
    gx.x = dy.x * silu_grad<float>(xv.x);
    gx.y = dy.y * silu_grad<float>(xv.y);
    gx.z = dy.z * silu_grad<float>(xv.z);
    gx.w = dy.w * silu_grad<float>(xv.w);
    dx4[i] = gx;
    dr4[i] = dy;
  }
}

template <typename scalar_t>
__global__ void fused_backward_tail_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_x,
    scalar_t* __restrict__ grad_residual,
    int64_t begin,
    int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = begin + tid; i < numel; i += stride) {
    const compute_t xv = to_float(x[i]);
    const compute_t dy = to_float(grad_output[i]);
    grad_x[i] = from_float<scalar_t>(dy * silu_grad<compute_t>(xv));
    grad_residual[i] = from_float<scalar_t>(dy);
  }
}

__global__ void fused_backward_half2_kernel(
    const __half2* __restrict__ x2,
    const __half2* __restrict__ dy2,
    __half2* __restrict__ dx2,
    __half2* __restrict__ dr2,
    int64_t vec_count) {
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < vec_count; i += stride) {
    const __half2 xv = x2[i];
    const __half2 dy = dy2[i];
    const float x0 = __half2float(xv.x);
    const float x1 = __half2float(xv.y);
    __half2 gx;
    gx.x = __float2half(__half2float(dy.x) * silu_grad<float>(x0));
    gx.y = __float2half(__half2float(dy.y) * silu_grad<float>(x1));
    dx2[i] = gx;
    dr2[i] = dy;
  }
}

// Contiguous path. Every flat index is in range, and the loop body executes
// only when numel > 0, so no thread ever dereferences a null or zero-sized
// allocation.
template <typename scalar_t>
__global__ void fused_forward_contiguous_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    scalar_t* __restrict__ output,
    int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < numel; i += stride) {
    const compute_t xv = to_float(x[i]);
    const compute_t rv = to_float(residual[i]);
    output[i] = from_float<scalar_t>(silu<compute_t>(xv) + rv);
  }
}

template <typename scalar_t>
__global__ void fused_backward_contiguous_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_x,
    scalar_t* __restrict__ grad_residual,
    int64_t numel) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < numel; i += stride) {
    const compute_t xv = to_float(x[i]);
    const compute_t dy = to_float(grad_output[i]);
    grad_x[i] = from_float<scalar_t>(dy * silu_grad<compute_t>(xv));
    grad_residual[i] = from_float<scalar_t>(dy);
  }
}

// Arbitrary-stride path. Shape/stride metadata is copied into fixed-size
// arrays so the kernel needs no host-side memory accesses. Strides of zero on
// broadcast dimensions resolve to offset zero without reading out of bounds.
constexpr int kMaxDims = 16;

struct StrideMeta {
  int64_t ndim;
  int64_t numel;
  int64_t sizes[kMaxDims];
  int64_t x_strides[kMaxDims];
  int64_t r_strides[kMaxDims];
  int64_t y_strides[kMaxDims];
  int64_t dx_strides[kMaxDims];
};

__device__ inline int64_t decode_offset(int64_t linear_index,
                                        const int64_t* sizes,
                                        const int64_t* strides,
                                        int64_t ndim) {
  int64_t offset = 0;
  for (int64_t dim = ndim - 1; dim >= 0; --dim) {
    const int64_t size = sizes[dim];
    if (size <= 1) {
      continue;
    }
    const int64_t coord = linear_index % size;
    linear_index /= size;
    offset += coord * strides[dim];
  }
  return offset;
}

template <typename scalar_t>
__global__ void fused_forward_strided_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    scalar_t* __restrict__ output,
    StrideMeta meta) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < meta.numel; i += stride) {
    const int64_t x_off =
        decode_offset(i, meta.sizes, meta.x_strides, meta.ndim);
    const int64_t r_off =
        decode_offset(i, meta.sizes, meta.r_strides, meta.ndim);
    const int64_t y_off =
        decode_offset(i, meta.sizes, meta.y_strides, meta.ndim);
    const compute_t xv = to_float(x[x_off]);
    const compute_t rv = to_float(residual[r_off]);
    output[y_off] = from_float<scalar_t>(silu<compute_t>(xv) + rv);
  }
}

template <typename scalar_t>
__global__ void fused_backward_strided_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_x,
    scalar_t* __restrict__ grad_residual,
    StrideMeta meta) {
  using compute_t = typename ComputeType<scalar_t>::type;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < meta.numel; i += stride) {
    const int64_t x_off =
        decode_offset(i, meta.sizes, meta.x_strides, meta.ndim);
    const int64_t dy_off =
        decode_offset(i, meta.sizes, meta.y_strides, meta.ndim);
    const int64_t dx_off =
        decode_offset(i, meta.sizes, meta.dx_strides, meta.ndim);
    const int64_t dr_off =
        decode_offset(i, meta.sizes, meta.r_strides, meta.ndim);
    const compute_t xv = to_float(x[x_off]);
    const compute_t dyv = to_float(grad_output[dy_off]);
    grad_x[dx_off] = from_float<scalar_t>(dyv * silu_grad<compute_t>(xv));
    grad_residual[dr_off] = from_float<scalar_t>(dyv);
  }
}

StrideMeta make_meta(const at::Tensor& x,
                     const at::Tensor& residual,
                     const at::Tensor& output) {
  TORCH_CHECK(x.dim() <= kMaxDims,
              "fused_silu_residual: tensors with more than ", kMaxDims,
              " dimensions are not supported");
  StrideMeta meta;
  meta.ndim = x.dim();
  meta.numel = x.numel();
  for (int64_t d = 0; d < meta.ndim; ++d) {
    meta.sizes[d] = x.size(d);
    meta.x_strides[d] = x.stride(d);
    meta.r_strides[d] = residual.stride(d);
    meta.y_strides[d] = output.stride(d);
  }
  return meta;
}

template <typename scalar_t>
at::Tensor forward_cuda_typed(const at::Tensor& x,
                              const at::Tensor& residual) {
  at::Tensor output = at::empty_like(x);
  const int64_t numel = x.numel();
  // Empty tensors never launch reads. Returning the empty allocation keeps
  // shape, dtype, device and stride semantics identical to the reference.
  if (numel == 0) {
    return output;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = grid_size_for(numel);

  if (x.is_contiguous() && residual.is_contiguous() && output.is_contiguous()) {
    const auto x_ptr = x.data_ptr<scalar_t>();
    const auto r_ptr = residual.data_ptr<scalar_t>();
    const auto y_ptr = output.data_ptr<scalar_t>();
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(x_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(r_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(y_ptr) % 16 == 0);
    if (aligned16 && std::is_same<scalar_t, float>::value) {
      const int64_t vec_count = numel / 4;
      const int64_t tail_begin = vec_count * 4;
      if (vec_count > 0) {
        fused_forward_vec4_kernel<<<grid_size_for(vec_count),
                                    kThreadsPerBlock, 0, stream>>>(
            reinterpret_cast<const float4*>(x_ptr),
            reinterpret_cast<const float4*>(r_ptr),
            reinterpret_cast<float4*>(y_ptr), vec_count);
      }
      if (tail_begin < numel) {
        fused_forward_tail_kernel<scalar_t><<<grid, kThreadsPerBlock, 0, stream>>>(
            x_ptr, r_ptr, y_ptr, tail_begin, numel);
      }
    } else if (aligned16 && std::is_same<scalar_t, at::Half>::value) {
      const int64_t vec_count = numel / 2;
      const int64_t tail_begin = vec_count * 2;
      if (vec_count > 0) {
        fused_forward_half2_kernel<<<grid_size_for(vec_count),
                                     kThreadsPerBlock, 0, stream>>>(
            reinterpret_cast<const __half2*>(x_ptr),
            reinterpret_cast<const __half2*>(r_ptr),
            reinterpret_cast<__half2*>(y_ptr), vec_count);
      }
      if (tail_begin < numel) {
        fused_forward_tail_kernel<scalar_t><<<grid, kThreadsPerBlock, 0, stream>>>(
            x_ptr, r_ptr, y_ptr, tail_begin, numel);
      }
    } else {
      fused_forward_contiguous_kernel<scalar_t>
          <<<grid, kThreadsPerBlock, 0, stream>>>(x_ptr, r_ptr, y_ptr, numel);
    }
  } else {
    StrideMeta meta = make_meta(x, residual, output);
    fused_forward_strided_kernel<scalar_t>
        <<<grid, kThreadsPerBlock, 0, stream>>>(
            x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(), meta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <typename scalar_t>
std::vector<at::Tensor> backward_cuda_typed(
    const at::Tensor& x, const at::Tensor& grad_output) {
  at::Tensor grad_x = at::empty_like(x);
  at::Tensor grad_residual = at::empty_like(x);
  const int64_t numel = x.numel();
  if (numel == 0) {
    return {grad_x, grad_residual};
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = grid_size_for(numel);

  if (x.is_contiguous() && grad_output.is_contiguous() &&
      grad_x.is_contiguous() && grad_residual.is_contiguous()) {
    const auto x_ptr = x.data_ptr<scalar_t>();
    const auto dy_ptr = grad_output.data_ptr<scalar_t>();
    const auto dx_ptr = grad_x.data_ptr<scalar_t>();
    const auto dr_ptr = grad_residual.data_ptr<scalar_t>();
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(x_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(dy_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(dx_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(dr_ptr) % 16 == 0);
    if (aligned16 && std::is_same<scalar_t, float>::value) {
      const int64_t vec_count = numel / 4;
      const int64_t tail_begin = vec_count * 4;
      if (vec_count > 0) {
        fused_backward_vec4_kernel<<<grid_size_for(vec_count),
                                     kThreadsPerBlock, 0, stream>>>(
            reinterpret_cast<const float4*>(x_ptr),
            reinterpret_cast<const float4*>(dy_ptr),
            reinterpret_cast<float4*>(dx_ptr),
            reinterpret_cast<float4*>(dr_ptr), vec_count);
      }
      if (tail_begin < numel) {
        fused_backward_tail_kernel<scalar_t><<<grid, kThreadsPerBlock, 0, stream>>>(
            x_ptr, dy_ptr, dx_ptr, dr_ptr, tail_begin, numel);
      }
    } else if (aligned16 && std::is_same<scalar_t, at::Half>::value) {
      const int64_t vec_count = numel / 2;
      const int64_t tail_begin = vec_count * 2;
      if (vec_count > 0) {
        fused_backward_half2_kernel<<<grid_size_for(vec_count),
                                      kThreadsPerBlock, 0, stream>>>(
            reinterpret_cast<const __half2*>(x_ptr),
            reinterpret_cast<const __half2*>(dy_ptr),
            reinterpret_cast<__half2*>(dx_ptr),
            reinterpret_cast<__half2*>(dr_ptr), vec_count);
      }
      if (tail_begin < numel) {
        fused_backward_tail_kernel<scalar_t><<<grid, kThreadsPerBlock, 0, stream>>>(
            x_ptr, dy_ptr, dx_ptr, dr_ptr, tail_begin, numel);
      }
    } else {
      fused_backward_contiguous_kernel<scalar_t>
          <<<grid, kThreadsPerBlock, 0, stream>>>(
              x_ptr, dy_ptr, dx_ptr, dr_ptr, numel);
    }
  } else {
    TORCH_CHECK(x.dim() <= kMaxDims,
                "fused_silu_residual: tensors with more than ", kMaxDims,
                " dimensions are not supported");
    StrideMeta meta;
    meta.ndim = x.dim();
    meta.numel = x.numel();
    for (int64_t d = 0; d < meta.ndim; ++d) {
      meta.sizes[d] = x.size(d);
      meta.x_strides[d] = x.stride(d);
      meta.y_strides[d] = grad_output.stride(d);
      meta.dx_strides[d] = grad_x.stride(d);
      meta.r_strides[d] = grad_residual.stride(d);
    }
    fused_backward_strided_kernel<scalar_t>
        <<<grid, kThreadsPerBlock, 0, stream>>>(
            x.data_ptr<scalar_t>(), grad_output.data_ptr<scalar_t>(),
            grad_x.data_ptr<scalar_t>(), grad_residual.data_ptr<scalar_t>(),
            meta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_x, grad_residual};
}

}  // namespace

at::Tensor cuda_forward(const at::Tensor& x, const at::Tensor& residual) {
  check_inputs(x, residual);
  const c10::cuda::CUDAGuard device_guard(x.device());
  if (x.scalar_type() == at::kFloat) {
    return forward_cuda_typed<float>(x, residual);
  }
  if (x.scalar_type() == at::kDouble) {
    return forward_cuda_typed<double>(x, residual);
  }
  return forward_cuda_typed<at::Half>(x, residual);
}

std::vector<at::Tensor> cuda_backward(const at::Tensor& x,
                                      const at::Tensor& grad_output) {
  TORCH_CHECK(x.sizes() == grad_output.sizes(),
              "fused_silu_residual backward: shape mismatch");
  TORCH_CHECK(x.scalar_type() == grad_output.scalar_type(),
              "fused_silu_residual backward: dtype mismatch");
  TORCH_CHECK(x.device() == grad_output.device(),
              "fused_silu_residual backward: device mismatch");
  const c10::cuda::CUDAGuard device_guard(x.device());
  if (x.numel() == 0) {
    return {at::empty_like(x), at::empty_like(x)};
  }
  if (x.scalar_type() == at::kFloat) {
    return backward_cuda_typed<float>(x, grad_output);
  }
  if (x.scalar_type() == at::kDouble) {
    return backward_cuda_typed<double>(x, grad_output);
  }
  return backward_cuda_typed<at::Half>(x, grad_output);
}

}  // namespace fused_silu_residual
