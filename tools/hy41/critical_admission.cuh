// Reserve the transfer as soon as the low projection has launched.
// Its dependency wait still precedes all generation and payload reads.
// Keep the gate and all original readers independent of the transfer.
#include "replay_edge.cuh"

template<class Map>
int admit_gathers(GraphHandle g, Graph& a, Map mapped, const std::vector<Node>& bus,
                  int rows, int arm) {
  int words = 0, target = 0, draft = 0;
  for (int m = 0; m < kMessages; ++m) {
    auto n = bus[m];
    if (!a.has(n, "BusTokenGraphView")) continue;
    auto h = params(n);
    const bool tail = m >= 216;
    const int quarter = argument<unsigned>(h, 4);
    if (tail ? quarter != 1200 : (quarter != rows*400 && quarter != rows*432)) continue;
    if (tail) ++draft;
    else ++target;
    CHECK_REPLAY(a.from.at(n).size() == 1);
    auto parent = a.from.at(n)[0];
    CHECK_REPLAY(a.has(parent, "packed_narrow_kernel"));
    if (arm & (tail ? 2 : 1))
      change_edge(g, mapped(parent), mapped(n), mapped(parent), cudaGraphKernelNodePortLaunchCompletion);
    int size = 4*quarter;
    CHECK_REPLAY(words+size <= kMaxWords);
    if (audit) {
      // Observe the four quarters together after delivery. A send-side
      // observer would serialize the very fork we want to validate.
      auto* input = argument<const Word*>(h, 3);
      auto* saved = scratch + words;
      void* args[] = {&input, &saved, &size};
      Params q{};
      q.func = reinterpret_cast<void*>(capture_words);
      q.gridDim = dim3((size+255)/256);
      q.blockDim = dim3(256);
      q.kernelParams = args;
      Node src = mapped(n), observer;
      CUDA_CHECK(cudaGraphAddKernelNode(&observer, g, &src, 1, &q));
      CHECK_REPLAY(!a.to.at(n).empty());
      for (auto next : a.to.at(n)) {
        Node dst = mapped(next);
        CUDA_CHECK(cudaGraphAddDependencies(g, &observer, &dst, nullptr, 1));
      }
    }
    words += size;
  }
  CHECK_REPLAY(target == 42 && draft == 5);
  return words;
}
