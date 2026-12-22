#pragma once

#include "kernels/mxfp8_gemm.hpp"
#include "kernels/nemochonk.hpp"

namespace dgpp::nemo {

// Scratch for Nano's scale-bearing projections. Every call consumes
// its own output before another projection overwrites the activation.
struct MxWorkspace {
  uint8_t *codes, *scales;
  // An MXFP8 projection is stored as contiguous E4M3 codes then E8M0
  // scales. Q/K/V can consume the same activation conversion.
  void project(const B* weight, B* dst, int rows, int cols, int width, cudaStream_t stream) const {
    const auto* packed = reinterpret_cast<const uint8_t*>(weight);
    // Reuse each activation tile across twice as many output columns in
    // bulk prefill. The narrow K/V and index products need more CTAs.
    const int tile = rows >= 512 && cols >= 1024 ? 128 : 0;
    launch_mxfp8_gemm_bf16(codes, scales, packed, packed + size_t(cols) * width,
                           dst, rows, cols, width, stream, 0, tile);
  }
  void linear(const B* src, const B* weight, B* dst, int rows, int cols, int width,
                 cudaStream_t stream, int stride = 0) const {
    launch_mxfp8_quantize_rows(src, stride ? stride : width, rows, width, codes, scales, stream);
    project(weight, dst, rows, cols, width, stream);
  }
  void ffn(const B* src, const B* up, const B* down, B* mid, B* dst, int rows,
           int width, int intermediate, cudaStream_t stream) const {
    linear(src, up, mid, rows, intermediate, width, stream);
    launch_nemochonk_relu2_mxfp8_rows(mid, rows, intermediate, codes, scales, stream);
    project(down, dst, rows, width, intermediate, stream);
  }
};

}  // namespace dgpp::nemo
