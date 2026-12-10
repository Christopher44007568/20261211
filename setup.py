import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension


def main():
    csrc = os.path.join("csrc")
    cpu_sources = [
        os.path.join(csrc, "binding.cpp"),
        os.path.join(csrc, "cpu_kernel.cpp"),
    ]
    extra_cflags = ["-O3"]
    use_cuda = torch.cuda.is_available() and torch.utils.cpp_extension.CUDA_HOME is not None

    if use_cuda:
        sources = cpu_sources + [os.path.join(csrc, "cuda_kernel.cu")]
        extra_cflags.append("-DWITH_CUDA")
        ext_cls = CUDAExtension
        kwargs = {"extra_cuda_cflags": ["-O3", "-DWITH_CUDA"]}
    else:
        sources = cpu_sources
        ext_cls = CppExtension
        kwargs = {}

    setup(
        name="fused_silu_residual",
        version="1.0.0",
        packages=["fused_silu_residual"],
        ext_modules=[
            ext_cls(
                name="fused_silu_residual_ext",
                sources=sources,
                extra_cflags=extra_cflags,
                **kwargs,
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )


if __name__ == "__main__":
    main()
