#include "models/ergo/window_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/ergo.hpp"

namespace dgpp {
namespace {

void validate(const ErgoWindowShape& s) {
  if (s.layers <= 0 || s.kv_heads <= 0 || s.head_dim != kErgoHeadDim || s.block_tokens <= 0 || s.max_requests <= 0 ||
      s.max_context <= 0 || s.window <= 1 || s.max_rows <= 0)
    throw std::invalid_argument("ErgoWindowCache: every shape field must be positive (window at least 2)");
}

size_t table_bytes(const ErgoWindowShape& s) {
  return static_cast<size_t>(s.max_requests) * static_cast<size_t>(s.blocks_per_request()) * sizeof(int32_t);
}

size_t plane_bytes(const ErgoWindowShape& s) {
  return static_cast<size_t>(s.layers) * static_cast<size_t>(s.max_requests) * s.ring_tokens() * s.width() * 2;
}

}  // namespace

ErgoWindowCache::~ErgoWindowCache() {
  cudaFree(k_);
  cudaFree(v_);
  cudaFree(tables_);
}

size_t ErgoWindowCache::cache_bytes(const ErgoWindowShape& s) {
  validate(s);
  return 2 * plane_bytes(s) + table_bytes(s);
}

size_t ErgoWindowCache::snapshot_bytes(const ErgoWindowShape& s) {
  validate(s);
  return ergo_window_blob_bytes(s.layers, s.width(), s.snapshot_rows());
}

void ErgoWindowCache::init(const ErgoWindowShape& shape) {
  if (initialized_) throw std::logic_error("ErgoWindowCache: init twice");
  validate(shape);
  shape_ = shape;
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&k_), plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&v_), plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&tables_), table_bytes(shape_)));
  DGPP_CUDA_OK(cudaMemset(k_, 0, plane_bytes(shape_)));
  DGPP_CUDA_OK(cudaMemset(v_, 0, plane_bytes(shape_)));
  const int R = shape_.ring_blocks(), B = shape_.blocks_per_request();
  std::vector<int32_t> table(static_cast<size_t>(shape_.max_requests) * static_cast<size_t>(B));
  for (int r = 0; r < shape_.max_requests; ++r)
    for (int i = 0; i < B; ++i) table[static_cast<size_t>(r) * B + i] = r * R + i % R;
  DGPP_CUDA_OK(cudaMemcpy(tables_, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  initialized_ = true;
}

ErgoKvView ErgoWindowCache::view(int ordinal) const {
  if (!initialized_) throw std::logic_error("ErgoWindowCache: view before init");
  if (ordinal < 0 || ordinal >= shape_.layers)
    throw std::out_of_range("ErgoWindowCache: layer " + std::to_string(ordinal));
  ErgoKvView c;
  c.k_cache = k_ + static_cast<size_t>(ordinal) * plane_elems();
  c.v_cache = v_ + static_cast<size_t>(ordinal) * plane_elems();
  c.block_tables = tables_;
  c.block_tokens = shape_.block_tokens;
  c.blocks_per_request = shape_.blocks_per_request();
  c.kv_heads = shape_.kv_heads;
  return c;
}

void ErgoWindowCache::write_snapshot(int req, int64_t pos, uint8_t* blob, cudaStream_t stream) const {
  if (!initialized_) throw std::logic_error("ErgoWindowCache: snapshot before init");
  ergo_window_snapshot(k_, v_, plane_elems(), shape_.layers, shape_.width(), req, shape_.ring_tokens(), pos,
                       shape_.snapshot_rows(), blob, stream);
}

void ErgoWindowCache::read_snapshot(int req, const uint8_t* blob, cudaStream_t stream) {
  if (!initialized_) throw std::logic_error("ErgoWindowCache: restore before init");
  ergo_window_restore(blob, k_, v_, plane_elems(), shape_.layers, shape_.width(), req, shape_.ring_tokens(),
                      shape_.snapshot_rows(), stream);
}

}  // namespace dgpp
