#pragma once
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp::ling::dspark {
// Geometry of the published Ling 3.3 MLA draft on four tensor-parallel ranks.
constexpr int H = 4096, A = 16, Q = 1536, V = 157184, I = 320, E = 128, L = 512, Rot = 64;
constexpr int Block = 5, Layers = 3, Window = 2048, List = Window + Block, Page = 128;
struct Pages {
  const int32_t* table;
  int blocks;
  const int4* coordinates;
  const uint16_t* rope;
};
void append(Pages pages, const int32_t* requests, const int64_t* positions, int rows,
            const uint16_t* kv, const uint16_t* scale, uint16_t* cache, cudaStream_t s);
void stage(Pages pages, int req, const int64_t* positions, int offset, const uint16_t* kv,
           const uint16_t* scale, uint16_t* cache, uint16_t* queries, int* selected, int* counts,
           cudaStream_t s);
void experts(const uint16_t* x, const float* logits, const float* bias, const uint16_t* matrices,
             int* ids, float* weights, uint16_t* mid, uint16_t* out, uint16_t* sum, int rows,
             cudaStream_t s);
void residual(uint16_t* dst, const uint16_t* src, int rows, cudaStream_t s);
}  // namespace dgpp::ling::dspark
