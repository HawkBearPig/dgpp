#include "models/window_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/ergo.hpp"

namespace dgpp {
namespace {

void validate(const KvWindowShape& s) {
  if (s.layers <= 0 || s.kv_heads <= 0 || s.head_dim <= 0 || s.head_dim % 8 != 0 || s.block_tokens <= 0 || s.max_requests <= 0 ||
      s.max_context <= 0 || s.window <= 1 || s.max_rows <= 0 || s.pin_blocks < 0)
    throw std::invalid_argument("KvWindowCache: every shape field must be positive (window at least 2)");
}

size_t table_bytes(const KvWindowShape& s) {
  return static_cast<size_t>(s.max_requests) * static_cast<size_t>(s.blocks_per_request()) * sizeof(int32_t);
}

size_t plane_bytes(const KvWindowShape& s) {
  return static_cast<size_t>(s.layers) * s.physical_blocks() * s.block_tokens * s.width() * 2;
}

}  // namespace

KvWindowCache::~KvWindowCache() {
  cudaFree(k_);
  cudaFree(v_);
  cudaFree(tables_);
}

size_t KvWindowCache::cache_bytes(const KvWindowShape& s) {
  validate(s);
  return 2 * plane_bytes(s) + table_bytes(s);
}

size_t KvWindowCache::snapshot_bytes(const KvWindowShape& s) {
  validate(s);
  if (s.pin_blocks) return 0;
  return ergo_window_blob_bytes(s.layers, s.width(), s.snapshot_rows());
}

void KvWindowCache::init(const KvWindowShape& shape) {
  if (initialized_) throw std::logic_error("KvWindowCache: init twice");
  validate(shape);
  shape_ = shape;
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&k_), plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&v_), plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&tables_), table_bytes(shape_)));
  DGPP_CUDA_OK(cudaMemset(k_, 0, plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMemset(v_, 0, plane_bytes(shape_)));
  if (shape_.pin_blocks) {
    pages_.init(shape.max_requests, shape.blocks_per_request(), shape.ring_blocks(), shape.pin_blocks,
                shape.block_tokens, shape.snapshot_rows(), shape.batch_blocks);
    DGPP_CUDA_OK(cudaMemset(tables_, 0, table_bytes(shape_)));
    initialized_ = true;
    return;
  }
  const int R = shape_.ring_blocks(), B = shape_.blocks_per_request();
  std::vector<int32_t> table(static_cast<size_t>(shape_.max_requests) * static_cast<size_t>(B));
  for (int r = 0; r < shape_.max_requests; ++r)
    for (int i = 0; i < B; ++i) table[static_cast<size_t>(r) * B + i] = r * R + i % R;
  DGPP_CUDA_OK(cudaMemcpy(tables_, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  initialized_ = true;
}

KvCache KvWindowCache::view(int ordinal) const {
  if (!initialized_) throw std::logic_error("KvWindowCache: view before init");
  if (ordinal < 0 || ordinal >= shape_.layers)
    throw std::out_of_range("KvWindowCache: layer " + std::to_string(ordinal));
  KvCache c;
  c.k_cache = k_ + static_cast<size_t>(ordinal) * plane_elems();
  c.v_cache = v_ + static_cast<size_t>(ordinal) * plane_elems();
  c.block_tables = tables_;
  c.block_tokens = shape_.block_tokens;
  c.blocks_per_request = shape_.blocks_per_request();
  c.kv_heads = shape_.kv_heads;
  return c;
}

void KvWindowCache::publish(int req, int first, const int32_t* ids, int n, cudaStream_t stream) {
  int32_t* row = tables_ + static_cast<size_t>(req) * shape_.blocks_per_request();
  DGPP_CUDA_OK(cudaMemcpyAsync(row + first, ids, n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void KvWindowCache::prepare(int req, int64_t keep, int64_t pos, int64_t end, cudaStream_t stream) {
  auto copy = [&](int from, int to) {
    const size_t width = static_cast<size_t>(shape_.block_tokens) * shape_.width();
    const size_t pitch = plane_elems() * sizeof(uint16_t);
    for (auto* base : {k_, v_})
      DGPP_CUDA_OK(cudaMemcpy2DAsync(base + to * width, pitch, base + from * width, pitch,
                                    width * sizeof(uint16_t), shape_.layers, cudaMemcpyDeviceToDevice, stream));
  };
  pages_.prepare(req, keep, pos, std::min(end, shape_.max_context), copy,
                 [&](int first, const int32_t* ids, int n) { publish(req, first, ids, n, stream); });
}

void KvWindowCache::close(int req, cudaStream_t stream) {
  pages_.close(req);
  // Fixed batches can still execute padding rows for a closed request.
  const int n = shape_.blocks_per_request();
  DGPP_CUDA_OK(cudaMemsetAsync(tables_ + static_cast<size_t>(req) * n, 0, n * sizeof(int32_t), stream));
}

void KvWindowCache::attach(int req, int64_t pos, std::span<const int32_t> ids, cudaStream_t stream) {
  pages_.attach(req, pos, ids, [&](int first, const int32_t* src, int n) { publish(req, first, src, n, stream); });
}

void KvWindowCache::write_snapshot(int req, int64_t pos, uint8_t* blob, cudaStream_t stream) const {
  if (!initialized_ || shared()) throw std::logic_error("KvWindowCache: snapshot requires a private ring");
  ergo_window_snapshot(k_, v_, plane_elems(), shape_.layers, shape_.width(), req, shape_.ring_tokens(), pos,
                       shape_.snapshot_rows(), blob, stream);
}

void KvWindowCache::read_snapshot(int req, const uint8_t* blob, cudaStream_t stream) {
  if (!initialized_ || shared()) throw std::logic_error("KvWindowCache: restore requires a private ring");
  ergo_window_restore(blob, k_, v_, plane_elems(), shape_.layers, shape_.width(), req, shape_.ring_tokens(),
                      shape_.snapshot_rows(), stream);
}

}  // namespace dgpp
