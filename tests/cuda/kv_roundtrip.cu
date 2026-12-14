#include "kv_roundtrip.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/attn/seal_codec.cuh"  // from the optional Seppia checkout
#include "kernels/paged_kv_append.hpp"

namespace kv_quality {
namespace {

namespace codec = seppia::kernels::attn::detail;
constexpr int kDim = codec::k_d;
constexpr int kHeads = codec::k_hkv;
constexpr int kWidth = kDim * kHeads;
constexpr int kBlock = codec::k_seal_blk;
constexpr int kCodes = kBlock * kDim / 2;
constexpr int kBytes = kCodes + kBlock * sizeof(uint16_t);
static_assert(kDim == 128 && kBlock == 16);

template <typename T>
struct Buffer {
  T* ptr = nullptr;
  cudaStream_t stream;
  Buffer(size_t n, cudaStream_t s) : stream(s) {
    DGPP_CUDA_OK(cudaMallocAsync(&ptr, n * sizeof(T), stream));
  }
  ~Buffer() { cudaFreeAsync(ptr, stream); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

__device__ size_t offset(dgpp::KvCache c, int pos) {
  const size_t block = c.block_tables[pos / c.block_tokens];
  return (block * c.block_tokens + pos % c.block_tokens) * kWidth;
}

__global__ void gather(dgpp::KvCache c, int first, uint16_t* k, uint16_t* v, int64_t* pos) {
  const int row = blockIdx.x;
  const size_t base = offset(c, first + row);
  if (threadIdx.x == 0) pos[row] = row;
  for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {
    k[row * kWidth + i] = c.k_cache[base + i];
    v[row * kWidth + i] = c.v_cache[base + i];
  }
}

__global__ void restore_fp8(dgpp::KvCache c, int first, const uint8_t* k, const uint8_t* v,
                            const float* ks, const float* vs) {
  const int row = blockIdx.x;
  const size_t base = offset(c, first + row);
  for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {
    const int j = row * kWidth + i;
    c.k_cache[base + i] = dgpp::latent_fp8_decode_bf16(k[j], ks[j / kDim]);
    c.v_cache[base + i] = dgpp::latent_fp8_decode_bf16(v[j], vs[j / kDim]);
  }
}

// Control for rounding from the change of basis alone. The only lossy
// operations are the BF16 stores in the rotated and original bases.
__global__ void rotate_bf16(dgpp::KvCache c, int first) {
  const int lane = threadIdx.x % 32;
  const size_t base = offset(c, first + blockIdx.x) + 4 * threadIdx.x;
  for (int kv = 0; kv < 2; ++kv) {
    uint16_t* p = (kv ? c.v_cache : c.k_cache) + base;
    float x[4];
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(__ushort_as_bfloat16(p[j]));
    codec::rotate_seal(x, lane);
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
    codec::unrotate_seal(x, lane);
    for (int j = 0; j < 4; ++j) p[j] = __bfloat16_as_ushort(__float2bfloat16_rn(x[j]));
  }
}

// Reconstruct in the original basis for dgpp's BF16 attention. One warp per
// head. Each channel reads a circular 10-bit window at its 4-bit offset.
__global__ void restore_seal(dgpp::KvCache c, int first, const char* k, const char* v,
                             const char* aux) {
  const int row = blockIdx.x;
  const int head = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int block = (codec::k_seal_sink + row) / kBlock * kHeads + head;
  const size_t base = offset(c, first + row) + head * kDim + 4 * lane;
  for (int kv = 0; kv < 2; ++kv) {
    const char* data = (kv ? v : k) + block * kBytes;
    const auto* words = reinterpret_cast<const uint32_t*>(data) + row % kBlock * 16;
    const auto* scales = reinterpret_cast<const uint16_t*>(data + kCodes);
    const float scale = __bfloat162float(__ushort_as_bfloat16(scales[row % kBlock]));
    const unsigned bits = __funnelshift_r(words[lane / 2], words[(lane / 2 + 1) % 16],
                                          (lane % 2) * 16);
    float x[4];
    codec::decode_seal_half_aux(aux + block * codec::k_seal_aux_bytes, kv, lane, x);
    for (int j = 0; j < 4; ++j) {
      const auto code = codec::cptc10_f16((bits >> (4 * j)) & 1023);
      x[j] += scale * __half2float(__ushort_as_half(code));
    }
    codec::unrotate_seal(x, lane);
    for (int j = 0; j < 4; ++j)
      (kv ? c.v_cache : c.k_cache)[base + j] = __bfloat16_as_ushort(__float2bfloat16_rn(x[j]));
  }
}

}  // namespace

int sink_tokens() { return seppia::kv::k_seal_sink_tokens; }
int sealed_end(int live) { return seppia::kv::seal_boundary(live); }

void roundtrip(dgpp::KvCache c, int dim, int first, int end, Storage storage, cudaStream_t stream) {
  const int n = end - first;
  if (c.fp8() || dim != kDim || c.kv_heads != kHeads || first < 0 || n <= 0 ||
      end > c.block_tokens * c.blocks_per_request ||
      (storage == Storage::Seal4 && (first % kBlock || n % kBlock)))
    throw std::invalid_argument("unsupported KV shape or row range for Seppia comparison");

  if (storage == Storage::Bf16) return;
  if (storage == Storage::RotatedBf16) {
    rotate_bf16<<<n, 32 * kHeads, 0, stream>>>(c, first);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  Buffer<uint16_t> k(n * kWidth, stream), v(n * kWidth, stream);
  Buffer<int64_t> pos(n, stream);
  gather<<<n, 256, 0, stream>>>(c, first, k.ptr, v.ptr, pos.ptr);
  if (storage == Storage::Fp8) {
    // A single contiguous scratch page with request ID and block ID zero.
    Buffer<int32_t> zeros(n, stream);
    DGPP_CUDA_OK(cudaMemsetAsync(zeros.ptr, 0, n * sizeof(int32_t), stream));
    Buffer<uint8_t> kc(n * kWidth, stream), vc(n * kWidth, stream);
    Buffer<float> ks(n * kHeads, stream), vs(n * kHeads, stream);
    dgpp::paged_kv_append(k.ptr, kWidth, v.ptr, kWidth, zeros.ptr, pos.ptr, n, zeros.ptr,
                          1, n, kHeads, kDim, reinterpret_cast<uint16_t*>(kc.ptr),
                          reinterpret_cast<uint16_t*>(vc.ptr), ks.ptr, vs.ptr, stream);
    restore_fp8<<<n, 256, 0, stream>>>(c, first, kc.ptr, vc.ptr, ks.ptr, vs.ptr);
  } else {
    // Encode whole blocks exactly once. Rebase each independent run just
    // past the sink so the packer never reads a previous partial block.
    const size_t blocks = (sink_tokens() + n) / kBlock * kHeads;
    Buffer<char> kc(blocks * kBytes, stream), vc(blocks * kBytes, stream);
    Buffer<char> aux(blocks * codec::k_seal_aux_bytes, stream);
    Buffer<uint16_t> kw(codec::k_seal_ring * kWidth, stream), vw(codec::k_seal_ring * kWidth, stream);
    seppia::kernels::attn::PackKv p;
    p.format = seppia::kv::Format::seal4;
    p.pos0 = sink_tokens();
    p.tokens = n;
    p.k = k.ptr;
    p.v = v.ptr;
    p.k_cache = kc.ptr;
    p.v_cache = vc.ptr;
    p.aux_cache = aux.ptr;
    p.k_win = kw.ptr;
    p.v_win = vw.ptr;
    codec::pack_seal_kv_impl(p, stream);
    restore_seal<<<n, 32 * kHeads, 0, stream>>>(c, first, kc.ptr, vc.ptr, aux.ptr);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace kv_quality
