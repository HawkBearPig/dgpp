// Message recording and exact matrix address ranges for the standalone replay tools.
#pragma once
#include "kernels/mma_gemv.hpp"
#include "replay_graph.cuh"

namespace {
struct Slice {
  Word *target, *sent, *delivered;
  int count, first, last, index;
  unsigned* errors;
};

enum Action { SaveSend, SaveResult, Restore, CheckAndRestore, ForwardAndRestore };
// Compare the local contribution before overwriting the staging area.
// In a gather, the other three quarters did not belong to this sender.
// Only already published data may be accessed on a programmatic edge.
template <Action action>
__global__ void transfer(Slice s) {
  dgpp_pdl_wait();
  const int tid = threadIdx.x + blockDim.x * blockIdx.x;
  for (int lo = tid * 8; lo < s.count; lo += blockDim.x * gridDim.x * 8) {
    if constexpr (action == SaveSend) {
      if (lo >= s.first && lo < s.last)
        *reinterpret_cast<uint4*>(s.sent + lo) = *reinterpret_cast<uint4*>(s.target + lo);
    } else if constexpr (action == SaveResult) {
      *reinterpret_cast<uint4*>(s.delivered + lo) = *reinterpret_cast<uint4*>(s.target + lo);
    } else {
      if constexpr (action == CheckAndRestore || action == ForwardAndRestore) {
        if (lo >= s.first && lo < s.last) {
          uint4 u = *reinterpret_cast<uint4*>(s.sent + lo),
                v = *reinterpret_cast<uint4*>(s.target + lo);
          if (((u.x ^ v.x) | (u.y ^ v.y) | (u.z ^ v.z) | (u.w ^ v.w)) != 0)
            atomicAdd(s.errors + s.index, 1u);
          // Keep the current pass as the sender for the network comparison.
          if constexpr (action == ForwardAndRestore) *reinterpret_cast<uint4*>(s.sent + lo) = v;
        }
      }
      *reinterpret_cast<uint4*>(s.target + lo) = *reinterpret_cast<uint4*>(s.delivered + lo);
    }
  }
}
template <Action action>
void attach(GraphHandle g, Node me, const std::vector<Node>& parents,
            const std::vector<Node>& children, Slice s) {
  Params p{};
  p.func = reinterpret_cast<void*>(transfer<action>);
  p.gridDim = dim3(std::min(24, (s.count + 1023) / 1024));
  p.blockDim = dim3(128);
  void* args[] = {&s};
  p.kernelParams = args;
  if (me) {
    CUDA_CHECK(cudaGraphKernelNodeSetParams(me, &p));
    return;
  }
  Node n;
  CUDA_CHECK(cudaGraphAddKernelNode(&n, g, parents.data(), parents.size(), &p));
  for (Node child : children) CUDA_CHECK(cudaGraphAddDependencies(g, &n, &child, nullptr, 1));
}
// Keep the actual routing, tile table and addresses on both sides of
// SwiGLU. This measures the price of streaming just the packed payload
// with the same per-layer dependencies. Only the next collective's
// recorded result can make the continuation meaningful.
constexpr int kBlockBytes = 128 * 8 * sizeof(uint4);
constexpr int kDownBytes = 1536 * 384 * 3 / 2;
struct ExpertRead {
  const uint4* base;
  const dgpp::MoeSegment* segments;
  const dgpp::MoeTile* tiles;
  const int32_t* count;
  unsigned* observed;
};
__device__ unsigned checksum[2];
__global__ void read_packed(ExpertRead r) {
  dgpp_pdl_wait();
  const int count = *r.count;
  if (r.observed && !(blockIdx.x | blockIdx.y | threadIdx.x)) *r.observed = count;
  if (int(blockIdx.y) >= count) return;
  const int id = r.segments[r.tiles[blockIdx.y].seg].expert;
  const auto* start = r.base + (size_t(id) * gridDim.x + blockIdx.x) * 8 * blockDim.x;
  unsigned x = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const auto v = __ldcg(start + j * blockDim.x + threadIdx.x);
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  // Keep every load live without a global atomic on each lane.
  if (x == checksum[0] + 0x33781ccbu) atomicXor(checksum + 1, x);
}

// The kernel arguments mirror PackedGroup and Bf12MultiDev. The shape
// checks below are specific to the short-context TP4 control.
struct Group {
  dgpp::MmaBf12Problem p[5];
  int first[5], count;
};
struct Multi {
  const Word* act[4];
  const uint8_t* packed[4];
  const uint32_t *rows[4], *esc[4];
  const Word* raw[4];
  void* out[4];
  int n[4], block0[5], count;
};
// Each CTA reads 16 KiB, except at the very end of a fixed matrix.
// A negative tile is a fixed run. For it, stride gives the number of
// uint4 values left. Otherwise stride is the distance between experts.
struct alignas(16) Strip {
  const uint4* ptr;
  int tile, stride;
};
struct alignas(16) LayerRoutes {
  int used;
  int selected[128];
};
struct alignas(16) Routes {
  LayerRoutes layer[kLayers];
};
__global__ void note(LayerRoutes* record, const dgpp::MoeSegment* segs, const dgpp::MoeTile* tiles,
                     const int* count, unsigned* observed) {
  dgpp_pdl_wait();
  int i = threadIdx.x;
  if (*count < 16 || *count > 128) asm volatile("trap;");
  if (i < *count) record->selected[i] = segs[tiles[i].seg].expert;
  if (!i) {
    record->used = *count;
    *observed = *count;
  }
}
__device__ unsigned keep[2];
__global__ void scan(const Strip* strips, const Routes* routes) {
  dgpp_pdl_wait();
  auto block = strips[blockIdx.x];
  auto* ptr = block.ptr;
  if (block.tile >= 0) {
    int group = block.tile / 128, t = block.tile % 128;
    auto& r = routes->layer[group];
    if (t >= r.used) return;
    ptr += size_t(r.selected[t]) * block.stride;
  }
  unsigned hash = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = threadIdx.x + j * 128;
    if (block.tile < 0 && i >= block.stride) break;
    auto x = __ldcg(ptr + i);
    hash ^= x.x ^ x.y ^ x.z ^ x.w;
  }
  if (hash == keep[0] + 0x33dd1199u) atomicXor(keep + 1, hash);
}
// Only the short control suppresses the indexed attention query.
__global__ void check_context(const int64_t* pos, int limit, int rows, unsigned* errors) {
  dgpp_pdl_wait();
  if (threadIdx.x < rows && (pos[threadIdx.x] < 0 || pos[threadIdx.x] >= limit))
    atomicAdd(errors, 1u);
}
struct Span {
  int start, count;
};
}  // namespace
