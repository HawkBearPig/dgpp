#pragma once

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/l2_prefetch.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {
// Fork one read of immutable weights from a single producer. Capture on
// the model stream, then restore its previous dependency so the following
// work runs beside the read. No stream chain connects successive reads.
// Keep the two ordinary edges even when the main path uses early launch.
struct BoundaryRead {
  std::vector<cudaGraphNode_t>& completion;
  cudaGraphNode_t pending = nullptr;

  static cudaGraphNode_t current(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t* nodes = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
    DGPP_CUDA_OK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &edges, &n));
    if (status != cudaStreamCaptureStatusActive || n != 1 ||
        (edges && edges[0].type != cudaGraphDependencyTypeDefault))
      return nullptr;
    return nodes[0];
  }

  void fork(cudaStream_t stream, const void* weights, size_t bytes) {
    if (!weights || !bytes) return;
    fork_read(stream, [&] { launch_l2_prefetch(weights, bytes, PrefetchRate::Light, stream); });
  }
  template <class Read>
  void fork_read(cudaStream_t stream, Read read) {
    auto parent = current(stream);
    if (!parent) return;
    if (pending) throw std::logic_error("Hy4.1: unjoined boundary read");
    read();
    pending = current(stream);
    if (!pending || pending == parent) throw std::logic_error("Hy4.1: missing boundary read");
    completion.push_back(pending);
    DGPP_CUDA_OK(cudaStreamUpdateCaptureDependencies(stream, &parent, nullptr, 1,
                                                     cudaStreamSetCaptureDependencies));
  }
  void join(cudaStream_t stream) {
    if (!pending) return;
    DGPP_CUDA_OK(cudaStreamUpdateCaptureDependencies(stream, &pending, nullptr, 1,
                                                     cudaStreamAddCaptureDependencies));
    pending = nullptr;
  }
};

// The graph owns the dependencies. Only complete, immutable weight
// rows can be read ahead of their producer on the model stream.
struct DecodeOverlap {
  WeightPrefetcher reads;
  cudaStream_t router = nullptr;
  cudaEvent_t ready = nullptr, done = nullptr;

  ~DecodeOverlap() {
    if (done) cudaEventDestroy(done);
    if (ready) cudaEventDestroy(ready);
    if (router) cudaStreamDestroy(router);
  }
  void init() {
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&router, cudaStreamNonBlocking));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  }
  void fork(cudaStream_t stream) const {
    DGPP_CUDA_OK(cudaEventRecord(ready, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(router, ready, 0));
  }
  void join(cudaStream_t stream) const {
    DGPP_CUDA_OK(cudaEventRecord(done, router));
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, done, 0));
  }

  // The low projections use owner rows. The head-local gate can fill the
  // rest of their window while the residual update and gather complete.
  void prefetch(cudaStream_t stream, std::initializer_list<Bf12Matrix> matrices, int rank,
                Bf12Matrix gate = {}) {
    if (!reads.enabled()) return;
    const size_t cap = l2_prefetch_settings().boundary_window_bytes;
    const size_t budget = gate.packed ? 12u << 20 : 4u << 20;
    reads.open_window(stream, std::min(cap ? cap : reads.default_window_bytes(), budget),
                      reads.boundary_rate());
    for (auto m : matrices) {
      if (!m.packed) continue;
      const size_t bytes = bf12_packed_bytes(m.n / 4, m.k);
      reads.add_isolated(m.packed + rank * bytes, bytes);
    }
    if (gate.packed) reads.add_isolated(gate.packed, bf12_packed_bytes(gate.n, gate.k));
  }
};

}  // namespace dgpp::hy41
