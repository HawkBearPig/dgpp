#pragma once
// The sliding-attention layers' K/V caches (docs/ergo_plan.md §5). A
// sliding layer's row reads its own position and the window - 1 before
// it, so a request keeps a ring of the most recent positions per layer
// instead of its whole history: at the release's shape that is 48 of the
// 64 layers, and the full history would cost three times the key/value
// memory of the 16 full layers at the same context.
//
// A request's ring holds ring_tokens = ring_blocks x block_tokens
// positions, position p at slot req * ring_tokens + p % ring_tokens. The
// attention kernels reach it through a block table like the paged pool's
// (kernels/sink_attn.hpp): a static table whose entry i of request r is
// block r * ring_blocks + i % ring_blocks, so a position's block is found
// the same way in both kinds of layer. The ring holds the window and the
// rows one walk appends for a request (window - 1 + max_rows positions),
// so a walk's appends never overwrite a position one of its rows reads,
// and a retracted speculative row needs no undo: its slot is rewritten
// before any row reads it again.
//
// The prefix snapshot of the sliding layers is the window - 1 positions
// before the snapshot position (kernels/ergo.hpp's blob), restored into
// another request's ring at the same positions.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {

struct ErgoWindowShape {
  int layers = 0;          // the sliding layers
  int kv_heads = 0;        // this rank's key/value heads
  int head_dim = 128;
  int block_tokens = 0;
  int max_requests = 0;
  int64_t max_context = 0; // positions a request may reach
  int window = 0;          // a row attends [pos - window + 1, pos]
  int max_rows = 0;        // the most rows one walk appends for a request
  int width() const { return kv_heads * head_dim; }
  int ring_blocks() const { return (window - 1 + max_rows + block_tokens - 1) / block_tokens + 1; }
  int ring_tokens() const { return ring_blocks() * block_tokens; }
  int blocks_per_request() const { return static_cast<int>((max_context + block_tokens - 1) / block_tokens); }
  int snapshot_rows() const { return window - 1; }
};

// One layer's cache as the attention kernels see it.
struct ErgoKvView {
  uint16_t* k_cache = nullptr;            // bf16 [slots, kv_heads * 128], or e4m3 codes at the same address
  uint16_t* v_cache = nullptr;
  // The fp8 row form's scales, fp32 [slots, kv_heads] (both null: bf16
  // rows). The full layers' pool takes either form, the rings hold bf16.
  float* k_scale = nullptr;
  float* v_scale = nullptr;
  const int32_t* block_tables = nullptr;  // int32 [max_requests, blocks_per_request]
  int block_tokens = 0;
  int blocks_per_request = 0;
  int kv_heads = 0;
};

class ErgoWindowCache {
 public:
  ErgoWindowCache() = default;
  ~ErgoWindowCache();
  ErgoWindowCache(const ErgoWindowCache&) = delete;
  ErgoWindowCache& operator=(const ErgoWindowCache&) = delete;

  void init(const ErgoWindowShape& shape);
  static size_t cache_bytes(const ErgoWindowShape& shape);
  static size_t snapshot_bytes(const ErgoWindowShape& shape);
  const ErgoWindowShape& shape() const { return shape_; }
  ErgoKvView view(int sliding_ordinal) const;

  // The window before `pos` of request `req` into a snapshot blob, and a
  // blob into a request's ring (the blob carries its position).
  void write_snapshot(int req, int64_t pos, uint8_t* blob, cudaStream_t stream) const;
  void read_snapshot(int req, const uint8_t* blob, cudaStream_t stream);

 private:
  ErgoWindowShape shape_;
  bool initialized_ = false;
  uint16_t* k_ = nullptr;      // [layers][max_requests * ring_tokens, width]
  uint16_t* v_ = nullptr;
  int32_t* tables_ = nullptr;  // [max_requests, blocks_per_request]
  size_t plane_elems() const {
    return static_cast<size_t>(shape_.max_requests) * shape_.ring_tokens() * shape_.width();
  }
};

}  // namespace dgpp
