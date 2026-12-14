#pragma once
// BF16 sliding attention with the same KvCache view in both layouts.
// Without a prefix page budget, logical blocks cycle over a private ring
// per request and snapshots serialize the history. With a budget the
// device table is stable but entries track reference-counted pages.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "engine/window_pages.hpp"
#include "models/kv_pool.hpp"

namespace dgpp {

struct KvWindowShape {
  int layers = 0;          // the sliding layers
  int kv_heads = 0;        // this rank's key/value heads
  int head_dim = 128;
  int block_tokens = 0;
  int max_requests = 0;
  int64_t max_context = 0; // positions a request may reach
  int window = 0;          // a row attends [pos - window + 1, pos]
  int max_rows = 0;        // the most rows one walk appends for a request
  int pin_blocks = 0;      // additional physical pages reserved for saved prefixes
  int batch_blocks = 0;    // shared active reserve, zero for a private ring
  int snapshot_blocks() const { return (snapshot_rows() + 2 * block_tokens - 2) / block_tokens; }
  size_t block_bytes() const { return static_cast<size_t>(layers) * width() * block_tokens * 4; }
  size_t physical_blocks() const {
    const size_t active = batch_blocks ? batch_blocks : static_cast<size_t>(max_requests) * ring_blocks();
    return active + pin_blocks + (pin_blocks > 0);
  }
  int width() const { return kv_heads * head_dim; }
  int ring_blocks() const { return (window - 1 + max_rows + block_tokens - 1) / block_tokens + 1; }
  int ring_tokens() const { return ring_blocks() * block_tokens; }
  int blocks_per_request() const { return static_cast<int>((max_context + block_tokens - 1) / block_tokens); }
  int snapshot_rows() const { return window - 1; }
};

class KvWindowCache {
 public:
  KvWindowCache() = default;
  ~KvWindowCache();
  KvWindowCache(const KvWindowCache&) = delete;
  KvWindowCache& operator=(const KvWindowCache&) = delete;

  void init(const KvWindowShape& shape);
  bool initialized() const { return initialized_; }
  static size_t cache_bytes(const KvWindowShape& shape);
  static size_t snapshot_bytes(const KvWindowShape& shape);
  const KvWindowShape& shape() const { return shape_; }
  KvCache view(int sliding_ordinal) const;

  bool shared() const { return pages_.enabled(); }
  const WindowPages& pages() const { return pages_; }
  void reserve(int64_t pos) { pages_.reserve(pos); }
  void cancel(int64_t pos) { pages_.cancel(pos); }
  void prepare(int req, int64_t keep, int64_t pos, int64_t end, cudaStream_t stream);
  void close(int req, cudaStream_t stream);
  void pin(int req, int64_t pos, std::span<int32_t> ids) { pages_.pin(req, pos, ids); }
  void unpin(std::span<const int32_t> ids) { pages_.unpin(ids); }
  void attach(int req, int64_t pos, std::span<const int32_t> ids, cudaStream_t stream);

  // The window before `pos` of request `req` into a snapshot blob, and a
  // blob into a request's ring (the blob carries its position).
  void write_snapshot(int req, int64_t pos, uint8_t* blob, cudaStream_t stream) const;
  void read_snapshot(int req, const uint8_t* blob, cudaStream_t stream);

 private:
  void publish(int req, int first, const int32_t* ids, int n, cudaStream_t stream);
  WindowPages pages_;
  KvWindowShape shape_;
  bool initialized_ = false;
  uint16_t* k_ = nullptr;      // [layers][physical_blocks * block_tokens, width]
  uint16_t* v_ = nullptr;
  int32_t* tables_ = nullptr;  // [max_requests, blocks_per_request]
  size_t plane_elems() const {
    return shape_.physical_blocks() * shape_.block_tokens * shape_.width();
  }
};

}  // namespace dgpp
