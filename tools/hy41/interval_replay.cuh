// Counterfactual only. Record 6 real product outputs per interval on
// the second conditioning reply. Replay them at identical positions
// within the same graph. The other kernels, including all five bus
// nodes, still have real inputs. Never report these passes as inference.
const bool by_product = std::getenv("DGPP_HY41_INTERVAL_GROUPS") != nullptr;
const bool one_attention = std::getenv("DGPP_HY41_INTERVAL_ATTENTION") != nullptr;
const bool replay_all = std::getenv("DGPP_HY41_INTERVAL_REPLAY") != nullptr;
const bool substitute = by_product || one_attention || replay_all;
constexpr int kProductWords = 13200;
constexpr int kProductStride = 4*kSliding*kProductWords;
constexpr int kGrid = 192;
Word* recording = nullptr;
unsigned* folds = nullptr;

struct ProductReplay {
  Word *out, *gold;
  const uint4* weights[3];
  int vectors[3], count, words, n;
  unsigned* sums;
};

__global__ void record_product(ProductReplay task) {
  if (interval_call < task.n) return;
  const int i = blockDim.x*blockIdx.x + threadIdx.x;
  if (i < task.words) task.gold[(interval_call%task.n)*kProductStride + i] = task.out[i];
}

template <bool Read, bool Early>
__global__ void play_product(const __grid_constant__ ProductReplay task) {
  dgpp_pdl_preamble();
  if constexpr (!Early) dgpp_pdl_wait();
  unsigned digest = 0;
  if constexpr (Read) {
    for (int m = 0; m < task.count; ++m) {
      auto* x = task.weights[m];
      const int size = task.vectors[m];
      for (int start = 1024*blockIdx.x; start < size; start += 1024*gridDim.x) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int a = start+128*j+threadIdx.x;
          if (a < size) {
            auto v = __ldcg(x+a);
            digest ^= v.x ^ v.y ^ v.z ^ v.w;
          }
        }
      }
    }
  }
  if constexpr (Early) dgpp_pdl_wait();
  if constexpr (Read) {
    digest = __reduce_xor_sync(0xffffffff, digest);
    if (!(threadIdx.x%32)) task.sums[4*blockIdx.x+threadIdx.x/32] = digest;
  }
  const int i = blockDim.x*blockIdx.x + threadIdx.x;
  if (i < task.words) task.out[i] = task.gold[(interval_call%task.n)*kProductStride+i];
}

template <class Mapper>
void replace_products(GraphHandle t, Graph& a, Mapper mapped, const Interval& w, int layer,
                      int arm, int rows) {
  constexpr int words[] = {768, 400, 4096, 4096, 3072, 768};
  int offset = 0;
  for (int k = 0; k < 6; ++k) {
    Node orig = w.product[k], node = mapped(orig);
    auto group = argument<Group>(params(orig), 0);
    ProductReplay task{};
    task.out = static_cast<Word*>(group.p[0].out);
    task.gold = recording + 4*layer*kProductWords + offset;
    task.words = rows*words[k];
    task.n = scalar_burst_steps();
    task.count = group.count;
    task.sums = folds + (6*layer+k)*4*kGrid;
    CHECK_REPLAY(task.out && task.words <= kGrid*128 && task.count >= 1 && task.count <= 3);
    if (k == 1) CHECK_REPLAY(group.p[1].out == task.out + 256*rows);
    for (int j = 0; j < group.count; ++j) {
      const auto& mat = group.p[j].w;
      task.weights[j] = reinterpret_cast<const uint4*>(mat.packed);
      task.vectors[j] = mat.n*mat.k*3/32;
    }
    offset += task.words;
    // A 2x2 control. Change the small distributed products (bit 0)
    // independently of the large attention products (bit 1). Always
    // record all outputs with the same scratch layout on the seed pass.
    const bool small = k == 0 || k == 1 || k == 5;
    if (by_product && arm != 4 && !(arm & (small ? 1 : 2))) continue;
    if (one_attention && arm != 4 && k != arm+1) continue;
    Params h{};
    void* args[] = {&task};
    h.kernelParams = args;
    h.blockDim = dim3(128);
    if (arm == 4) {
      h.gridDim = dim3((task.words+127)/128);
      h.func = reinterpret_cast<void*>(record_product);
      Node observer;
      CUDA_CHECK(cudaGraphAddKernelNode(&observer, t, &node, 1, &h));
      for (auto child : a.to.at(orig)) {
        auto dst = mapped(child);
        CUDA_CHECK(cudaGraphAddDependencies(t, &observer, &dst, nullptr, 1));
      }
    } else {
      h.gridDim = dim3(kGrid);
      const bool early = (replay_all && arm == 2) || k == 0 || k == 5;
      h.func = replay_all && arm == 3 ? reinterpret_cast<void*>(play_product<false, false>)
               : early ? reinterpret_cast<void*>(play_product<true, true>)
                       : reinterpret_cast<void*>(play_product<true, false>);
      CUDA_CHECK(cudaGraphKernelNodeSetParams(node, &h));
    }
  }
  CHECK_REPLAY(offset == rows*kProductWords);
}
