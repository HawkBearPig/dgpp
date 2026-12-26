#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp::hy41 {

// The fourth channel carries the logical coordinate of the next token.
// Placing it next to the three axes keeps all four in the same KV snapshot.
struct PositionPages {
  int32_t* axes;
  const int32_t* table;
  int blocks;
  const int32_t* requests;
  const int64_t* positions;
};

// A span's physical token interval comes from the shared session metadata.
void text_positions(PositionPages pages, const int32_t* spans, int count, cudaStream_t stream);

// For a prompt with images, call once per text or image fragment in order.
// first_cell addresses the full merged grid including its newline column.
// Pass zero height and width for text.
void fragment_positions(PositionPages pages, int start, int length, int first_cell, int height,
                        int width, cudaStream_t stream);

}  // namespace dgpp::hy41
