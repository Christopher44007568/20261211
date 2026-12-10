#include "fused_silu_residual.h"

#include <torch/extension.h>

#include <vector>

namespace fused_silu_residual {

at::Tensor forward_dispatch(const at::Tensor& x, const at::Tensor& residual) {
  check_inputs(x, residual);
  if (x.is_cuda()) {
#ifdef WITH_CUDA
    return cuda_forward(x, residual);
#else
    TORCH_CHECK(false,
                "fused_silu_residual: the extension was built without CUDA support");
#endif
  }
  return cpu_forward(x, residual);
}

std::vector<at::Tensor> backward_dispatch(const at::Tensor& x,
                                          const at::Tensor& grad_output) {
  TORCH_CHECK(x.sizes() == grad_output.sizes(),
              "fused_silu_residual backward: shape mismatch");
  TORCH_CHECK(x.scalar_type() == grad_output.scalar_type(),
              "fused_silu_residual backward: dtype mismatch");
  TORCH_CHECK(x.device() == grad_output.device(),
              "fused_silu_residual backward: device mismatch");
  if (x.is_cuda()) {
#ifdef WITH_CUDA
    return cuda_backward(x, grad_output);
#else
    TORCH_CHECK(false,
                "fused_silu_residual: the extension was built without CUDA support");
#endif
  }
  return cpu_backward(x, grad_output);
}

}  // namespace fused_silu_residual

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &fused_silu_residual::forward_dispatch,
        "Fused SiLU + residual forward",
        py::arg("x"), py::arg("residual"));
  m.def("backward", &fused_silu_residual::backward_dispatch,
        "Fused SiLU + residual backward",
        py::arg("x"), py::arg("grad_output"));
}
