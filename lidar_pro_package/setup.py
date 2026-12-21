"""Build the optional CUDA projector against the active PyTorch installation."""

import os
import platform
from pathlib import Path

from setuptools import setup


def cuda_build():
    mode = os.getenv("LIDAR_PRO_CUDA", "auto")
    if mode not in ("0", "1", "auto"):
        raise ValueError("LIDAR_PRO_CUDA must be auto, 0 or 1")
    if mode == "0":
        return {}
    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    except ImportError:
        if mode == "1":
            raise RuntimeError("Install PyTorch and use pip --no-build-isolation")
        return {}

    nvcc = "nvcc.exe" if platform.system() == "Windows" else "nvcc"
    available = torch.version.cuda and CUDA_HOME and (Path(CUDA_HOME) / "bin" / nvcc).is_file()
    arch = os.getenv("TORCH_CUDA_ARCH_LIST") or torch.cuda.is_available()
    if not (available and arch):
        if mode == "1":
            raise RuntimeError(
                "CUDA build requires CUDA-enabled PyTorch, nvcc and a visible GPU "
                "or an explicit TORCH_CUDA_ARCH_LIST."
            )
        return {}

    extension = CUDAExtension(
        name="lidar_pro._projection_cuda",
        sources=["interpolation.cpp", "interpolation_kernel.cu"],
        include_dirs=[str(Path(__file__).resolve().parent / "include")],
        extra_compile_args={
            "cxx": ["/O2", "/std:c++17"] if platform.system() == "Windows" else ["-O3", "-std=c++17"],
            # Keep projection rounding consistent with the torch implementation.
            "nvcc": ["-O3", "-std=c++17", "--fmad=false"],
        },
    )
    return {"ext_modules": [extension], "cmdclass": {"build_ext": BuildExtension}}


setup(
    name="lidar_pro",
    version="0.2.0",
    description="LiDAR depth projection for PyTorch with optional CUDA acceleration",
    packages=["lidar_pro"],
    python_requires=">=3.8",
    install_requires=["torch>=2.0"],
    **cuda_build(),
)
