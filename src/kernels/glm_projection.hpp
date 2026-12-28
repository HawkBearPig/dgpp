#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/gemm.hpp"

namespace dgpp {
struct Exl3Matrix;
void glm_exl_draft_rows(const Exl3Matrix& w, int first, int count, uint16_t* dst, cudaStream_t stream);

struct GlmProjection {
  // Signed codes in coalesced groups of 128. bits is the source width.
  const uint8_t* codes = nullptr;
  const uint16_t* scales = nullptr;
  int rows = 0, cols = 0, bits = 0;
  int storage = 8;
  size_t code_bytes() const { return size_t(rows) * cols * storage / 8; }
  size_t scale_bytes() const { return size_t(rows) * cols / 64; }
};

inline constexpr int kGlmProjectionRows = 16;
// Workspace: rows * cols floats for rotated inputs.
void glm_project(const GlmProjection& w, const void* x, void* out, int rows, void* scratch,
                 cudaStream_t stream, const GlmProjection* swiglu_up = nullptr);
// Refit one private resident copy, after its cache image is finalized.
void glm_pack_output(const GlmProjection& w, int bits, uint16_t* scratch, cudaStream_t stream);
// Materialize the BF16 projection for wider prefill tiles.
void glm_expand(const GlmProjection& w, uint16_t* dst, cudaStream_t stream);

inline void glm_matmul(IGemm& gemm, const GlmProjection& w, const void* x, void* y, int rows,
                       uint16_t* scratch, void* ws, size_t ws_bytes, cudaStream_t stream) {
  if (rows <= kGlmProjectionRows) {
    glm_project(w, x, y, rows, scratch, stream);
  } else {
    glm_expand(w, scratch, stream);
    gemm.matmul(x, scratch, y, rows, w.rows, w.cols, DType::BF16, GemmOut::BF16, w.cols, ws,
                ws_bytes, stream);
  }
}
}  // namespace dgpp
