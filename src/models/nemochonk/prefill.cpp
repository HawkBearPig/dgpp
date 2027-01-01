#include "models/nemochonk/prefill.hpp"

#include <array>
#include <cublasLt.h>

#include "common/cuda_check.hpp"
#ifdef DGPP_NEMOCHONK_WY
#include <cuda.h>
#include "nemochonk_wy.hpp"
#endif

namespace dgpp::nemo {
namespace {
constexpr int shapes = Prefill::limit / Prefill::step;

struct Free {
  void operator()(uint8_t* ptr) const { cudaFree(ptr); }
};
using Buffer = std::unique_ptr<uint8_t, Free>;
Buffer allocate(size_t bytes) {
  uint8_t* ptr;
  DGPP_CUDA_OK(cudaMalloc(&ptr, bytes));
  return Buffer(ptr);
}

constexpr size_t packed_bytes(int rows, int width) { return size_t(rows) * width / 32 * 33; }
MxRows view(const Buffer& b, int rows, int width) { return {b.get(), b.get() + size_t(rows) * width}; }

// The first product consumes the normalized rows emitted by wide_transition.
// The FFN second product consumes the result of the fused activation. Other
// inputs need a conversion, with separate storage for the concurrent shortcut.
enum class Input { normalized, activated, convert, shortcut };

template <class F>
void projections(int layer, F visit) {
  switch (pattern[layer]) {
    case 'M':
      // Joined Q/K/V and output gate. Beta and decay stay BF16.
      visit("attention.wq.weight", heads * 768, hidden, Input::normalized);
      visit("attention.wo.weight", hidden, heads * 64, Input::convert);
      break;
    case '*':
      // Stop just before the index key in the packed BF16 matrix.
      visit("attention.wq.weight", sparse_heads * 256 + 512, hidden, Input::normalized);
      visit("attention.indexer.wq_b.weight", flash.index_heads * 128, hidden, Input::convert);
      visit("attention.wo.weight", hidden, sparse_heads * 256, Input::convert);
      break;
    case '-':
      visit("ffn.ffn.w1.weight", flash.dense_width(), hidden, Input::normalized);
      visit("ffn.ffn.w2.weight", hidden, flash.dense_width(), Input::activated);
      break;
    case 'E':
      visit("shared_experts.w1.weight", inner, hidden, Input::normalized);
      visit("shared_experts.w2.weight", hidden, inner, Input::activated);
      visit("routed_expert_down_proj.weight", latent, hidden, Input::shortcut);
      visit("routed_expert_up_proj.weight", hidden, latent, Input::convert);
      break;
  }
}

// Index in the supported cuBLASLt heuristics, measured on GB10 with a
// 64 MiB workspace. Keep the library default on other shapes or a miss.
int preferred(int m, int n, int k) {
  if (m != 8192 && m != 16384) return 0;
  if (n == heads * 768) return 4;
  if (n == latent) return m == 8192 ? 1 : 3;
  if (n == sparse_heads * 256 + 512) return m == 8192 ? 1 : 0;
  if (n != hidden) return 0;
  if (k == heads * 64) return 1;
  if (k == sparse_heads * 256) return 3;
  if (k == inner) return m == 8192 ? 4 : 3;
  if (k == latent || k == hidden) return m == 8192 ? 3 : 4;
  return 0;
}

struct Matmul {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algorithm{};
  ~Matmul() {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (op) cublasLtMatmulDescDestroy(op);
  }

  void init(cublasLtHandle_t handle, cublasLtMatmulPreference_t prefs, int m, int n, int k,
            uint8_t* weights, uint8_t* activations) {
    DGPP_CUBLAS_OK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MXFP8 descriptor");
    auto set = [&](cublasLtMatmulDescAttributes_t key, auto value) {
      DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(op, key, &value, sizeof(value)), "MXFP8 attribute");
    };
    set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, weights);
    set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, activations);
    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, n, k), "MXFP8 weight");
    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, m, k), "MXFP8 input");
    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n), "MXFP8 output");
    cublasLtMatmulHeuristicResult_t candidates[12];
    int count;
    DGPP_CUBLAS_OK(cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, c, c, prefs, 12, candidates, &count),
                   "MXFP8 prefill algorithms");
    const int pick = preferred(m, n, k);
    if (pick < count && candidates[pick].state == CUBLAS_STATUS_SUCCESS) algorithm = candidates[pick].algo;
    else if (count && candidates[0].state == CUBLAS_STATUS_SUCCESS) algorithm = candidates[0].algo;
    else throw std::runtime_error("NemoChonk: no cuBLASLt MXFP8 prefill algorithm");
  }
};

struct Projection {
  Buffer packed;
  MxRows x;
  int n, k;
  Input input;
  Matmul ops[shapes];
};

#ifdef DGPP_NEMOCHONK_WY
void check(CUresult result) {
  if (result == CUDA_SUCCESS) return;
  const char* text = nullptr;
  cuGetErrorString(result, &text);
  throw std::runtime_error(std::string("NemoChonk WY kernel: ") + (text ? text : "driver failure"));
}

struct Kernel {
  CUmodule module = nullptr;
  CUfunction fn = nullptr;
  ~Kernel() { if (module) cuModuleUnload(module); }

  void load(const unsigned char* image, const char* name) {
    check(cuModuleLoadData(&module, image));
    check(cuModuleGetFunction(&fn, module, name));
  }
  template <typename... Args>
  void launch(int x, int y, int threads, int bytes, cudaStream_t stream, Args... values) const {
    void* params[] = {&values...};
    check(cuLaunchKernel(fn, x, y, 1, threads, 1, 1, bytes, stream, params, nullptr));
  }
};

// One sequence, in-place recurrent state (slot 0), optional checkpoint
// (slot 1). Precompute the b12x prologue's tile and window tables for
// each supported length and cut so there is no host copy during prefill.
constexpr int tile = 16, tiles = Prefill::limit / tile, window = 32, windows = tiles / window;
constexpr int prepared_bytes = 21760;
constexpr int shared_bytes = 256 + 3 * (prepared_bytes + 16 * 96 + 16);
static_assert(heads == 10 && Prefill::step * heads * 512 * sizeof(B) >= window * heads * prepared_bytes);
struct Sequence {
  int ends[2], bands[tiles + 2], zero[tiles], local[tiles], table[windows * 2], one, cut;
};
struct Wy {
  Kernel prepare, recur;
  Buffer tables;
  void init() {
    prepare.load(wy::prepare, wy::prepare_name);
    recur.load(wy::recurrence, wy::recurrence_name);
    check(cuFuncSetAttribute(recur.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes));
    std::array<Sequence, shapes * 2> host{};
    for (int j = 0; j < shapes * 2; ++j) {
      auto& seq = host[j];
      const int rows = (j / 2 + 1) * Prefill::step;
      seq.ends[1] = rows;
      seq.one = 1;
      seq.cut = (j % 2) * (rows - Prefill::step);
      for (int i = 0; i < tiles + 2; ++i) seq.bands[i] = std::min(i, rows / tile);
      for (int i = 0; i < tiles; ++i) seq.local[i] = i;
      for (int i = 0; i < windows; ++i) seq.table[2 * i] = i * window;
    }
    tables = allocate(sizeof(host));
    DGPP_CUDA_OK(cudaMemcpy(tables.get(), host.data(), sizeof(host), cudaMemcpyHostToDevice));
  }
};
#endif
}  // namespace

struct Prefill::Impl {
  int rows;
  size_t scratch;
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulPreference_t prefs = nullptr;
  Buffer main, side;
  std::unordered_map<const B*, Projection> matrices;
#ifdef DGPP_NEMOCHONK_WY
  Wy wy;
#endif
  ~Impl() {
    matrices.clear();
    if (prefs) cublasLtMatmulPreferenceDestroy(prefs);
    if (handle) cublasLtDestroy(handle);
  }
};

bool Prefill::wy_available() {
#ifdef DGPP_NEMOCHONK_WY
  return true;
#else
  return false;
#endif
}

size_t Prefill::bytes(PrefillOptions options, const Config& cfg, int rows) {
  if (!options.mxfp8 && !options.wy) return 0;
  if (cfg.nano || cfg.ranks != 4 || rows < step)
    throw std::invalid_argument("NemoChonk: WY and MXFP8 prefill require Flash TP4 and at least 4096 rows");
  size_t total = 0;
  if (options.wy) {
#ifdef DGPP_NEMOCHONK_WY
    total += sizeof(Sequence) * 2 * shapes;
#else
    throw std::invalid_argument("engine.nemochonk_prefill_wy requires a build with DGPP_NEMOCHONK_WY_HEADER");
#endif
  }
  if (options.mxfp8) {
    total += 2 * packed_bytes(std::min(rows, limit), hidden);
    for (int layer = 0; layer < layers; ++layer)
      projections(layer, [&](const char*, int n, int k, Input) { total += packed_bytes(n, k); });
  }
  return total;
}

Prefill::Prefill(PrefillOptions opts, int rows, size_t workspace_bytes)
    : options(opts), impl_(std::make_unique<Impl>()) {
  (void)bytes(opts, flash, rows);
  auto& p = *impl_;
  p.rows = std::min(rows, limit);
  p.scratch = workspace_bytes;
  if (opts.mxfp8) {
    p.main = allocate(packed_bytes(p.rows, hidden));
    p.side = allocate(packed_bytes(p.rows, hidden));
    DGPP_CUBLAS_OK(cublasLtCreate(&p.handle), "MXFP8 handle");
    DGPP_CUBLAS_OK(cublasLtMatmulPreferenceCreate(&p.prefs), "MXFP8 preferences");
    DGPP_CUBLAS_OK(cublasLtMatmulPreferenceSetAttribute(p.prefs, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &p.scratch, sizeof(p.scratch)), "MXFP8 scratch");
  }
#ifdef DGPP_NEMOCHONK_WY
  if (opts.wy) p.wy.init();
#endif
}

Prefill::~Prefill() = default;

MxRows Prefill::activations() const {
  return view(impl_->main, impl_->rows, hidden);
}

void Prefill::pack(int layer, const std::unordered_map<std::string, const B*>& weights, cudaStream_t stream) {
  if (!options.mxfp8 || layer >= layers) return;
  auto& p = *impl_;
  projections(layer, [&](const char* name, int n, int k, Input input) {
    const auto* weight = weights.at(name);
    auto& entry = p.matrices[weight];
    entry.packed = allocate(packed_bytes(n, k));
    entry.n = n;
    entry.k = k;
    entry.input = input;
    entry.x = input == Input::shortcut ? view(p.side, p.rows, hidden) : activations();
    const auto w = view(entry.packed, n, k);
    encode_mx(weight, n, k, w, stream);
    for (int m = step; m <= p.rows; m += step)
      entry.ops[m / step - 1].init(p.handle, p.prefs, m, n, k, w.scales, entry.x.scales);
  });
}

bool Prefill::multiply(const B* x, const B* weight, B* out, int m, int n, int k, void* workspace, cudaStream_t s) {
  auto& p = *impl_;
  const auto it = p.matrices.find(weight);
  if (it == p.matrices.end()) return false;
  const auto& entry = it->second;
  if (entry.n != n || entry.k != k || !eligible(m) || m > p.rows)
    throw std::logic_error("NemoChonk: wrong MXFP8 prefill shape");
  if (entry.input == Input::convert || entry.input == Input::shortcut) encode_mx(x, m, k, entry.x, s);
  const auto& op = entry.ops[m / step - 1];
  const float alpha = 1.f, beta = 0.f;
  DGPP_CUBLAS_OK(cublasLtMatmul(p.handle, op.op, &alpha, entry.packed.get(), op.a, entry.x.codes, op.b,
                               &beta, out, op.c, out, op.c, &op.algorithm, workspace, p.scratch, s),
                 "MXFP8 prefill");
  return true;
}

void Prefill::recurrence(Batch batch, const Gdp& g, B* out, int slot, cudaStream_t stream) {
#ifdef DGPP_NEMOCHONK_WY
  const int n = batch.rows;
  if (!options.wy || !eligible(n) || n > impl_->rows || slot < 0 || batch.count != 1 || batch.save ||
      !g.packed_projection || !g.beta_decay || (g.checkpoint_rows && g.checkpoint_rows != n - step))
    throw std::logic_error("NemoChonk: unsupported WY prefill batch");
  auto& plan = impl_->wy;
  auto* d = reinterpret_cast<Sequence*>(plan.tables.get()) + 2 * (n / step - 1) + (g.checkpoint_rows != 0);
  // Reuse the second half of the FP32 QK allocation for one window.
  auto* q = reinterpret_cast<B*>(g.qk);
  auto* work = q + n * heads * 512;
  auto* state = static_cast<GdpState*>(g.state) + slot * recurrent_layers;
  const int64_t stride = (intptr_t(g.saved) - intptr_t(state)) / int(sizeof(float));
  if (stride < heads * 64 * 128) throw std::logic_error("NemoChonk: overlapping WY states");
  wy_conv(batch, g, stream);
  // CuTe eliminates unused arguments of the unfused convolution variant.
  // The two launches use the same prepared tiles, then advance the live state.
  for (int i = 0; i < n / (tile * window); ++i) {
    plan.prepare.launch(heads, window, 128, 24576, stream, q, q + 1280, g.beta_decay + 30 * n,
                        g.beta_decay, g.a_log, g.bias, d->ends, d->zero, d->local, work, work,
                        5120LL, 5120LL, 10LL, 30LL, 0.08838834764831845f, 1.e-6f, 1, -20.f, i);
    plan.recur.launch(heads * 4, 1, 64, shared_bytes, stream, g.filtered_v, d->ends, d->bands,
                      d->zero, d->table, d->zero, d->zero, &d->one, &d->cut, &d->one, work, state,
                      out, 1920LL, 640LL, stride, 1LL, 1LL, 1LL, i, 1);
  }
  wy_gate(batch, g, out, stream);
#else
  (void)batch;
  (void)g;
  (void)out;
  (void)slot;
  (void)stream;
  throw std::logic_error("NemoChonk: WY kernels unavailable");
#endif
}
}  // namespace dgpp::nemo
