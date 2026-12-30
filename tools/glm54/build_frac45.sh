#!/usr/bin/env bash
set -eu
dir=$(dirname "$0")
include=$(python -c 'from torch.utils.cpp_extension import include_paths; print(include_paths()[0])')
"${CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc" -std=c++17 -arch="${GPU_ARCH:-sm_100}" -O3 -shared -Xcompiler=-fPIC -I"$include" -I"${EXL_ROOT:-exllamav3}/exllamav3/exllamav3_ext" "$dir/frac45.cu" -o "$dir/libfrac45.so"
