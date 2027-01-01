#include "models/nemochonk/forward.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <utility>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "common/resident_image_dir.hpp"
#include "kernels/add_rmsnorm.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/draft_head.hpp"
#include "kernels/dsa.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/kernels.hpp"
#include "kernels/l2_prefetch.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_a8w4.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_route_tables.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/qsa.hpp"
#include "models/nemochonk/attention.hpp"
#include "models/nemochonk/linear.hpp"
#include "models/nemochonk/vision.hpp"

namespace dgpp::nemo {
namespace {
constexpr int splits = 16;
constexpr size_t gemm_bytes = 64u << 20;
constexpr int view_count = experts * 3;
struct Free {
  void operator()(void* p) const { cudaFree(p); }
};
using Storage = std::unique_ptr<uint8_t, Free>;
Storage allocate_bytes(size_t bytes) {
  uint8_t* p;
  DGPP_CUDA_OK(cudaMalloc(&p, bytes));
  return Storage(p);
}

// These matrices feed GEMM, including the sharded LM head. A lossless
// companion reconstructs the very same BF16 weights on the decode path.
template <class Fn>
void dense_matrices(const Layout& l, const Config& cfg, const Fn& fn) {
  for (const auto& b : l.tensors) {
    if (b.mxfp8 || b.dtype != DType::BF16 || b.cols < 64 || b.name == "tok_embeddings.weight") continue;
    const int n = b.local_rows(), k = b.local_cols();
    // Decode folds the two adjacent GDP coefficient matrices into
    // the gate. The same extent sizes the plan and the packed copy.
    if (n >= 128) fn(b, b.name == "attention.wo_gate.weight" ? cfg.heads * 68 : n, k);
  }
}

// On four-rank Flash the sparse Q buffer is wide enough for both
// recurrent Q and the output gate. K and V use the same total space.
constexpr bool packed_gdp(const Config& cfg) {
  return !cfg.nano && cfg.ranks == 4 && cfg.sparse_heads * 256 >= cfg.heads * (128 + 64);
}

struct Weights {
  Storage data, views;
  bool packed_sparse = false;
  std::unordered_map<std::string, const B*> by_name;
  const B* operator[](const std::string& name) const { return by_name.at(name); }
  void upload(int layer, const Layout& layout, const void* src, const Config& cfg) {
    const int heads = cfg.heads, hidden = cfg.hidden, inner = cfg.inner, latent = cfg.latent;
    data = allocate_bytes(layout.bytes);
    // Keep the checkpoint and resident image layout. Make the four
    // large input matrices consecutive on device without an extra copy.
    const bool recurrent = packed_gdp(cfg) && layer < cfg.layers && cfg.pattern[layer] == 'M';
    packed_sparse = !cfg.nano && cfg.ranks == 4 && layer < cfg.layers && cfg.pattern[layer] == '*';
    if (recurrent || packed_sparse) {
      size_t offset = 0;
      for (bool first : {true, false}) {
        for (const auto& b : layout.tensors) {
          // Moving the filters before QKV keeps gate, beta and decay
          // adjacent. In sparse layers put the index key just after V.
          const bool front = recurrent ? b.name.ends_with("_conv1d.weight") :
              b.name == "attention.wq.weight" || b.name == "attention.wk.weight" ||
              b.name == "attention.wv.weight" || b.name == "attention.indexer.wk.weight";
          if (front != first) continue;
          if (offset + b.bytes() > layout.bytes) throw std::logic_error("NemoChonk: invalid projection layout");
          DGPP_CUDA_OK(cudaMemcpy(data.get() + offset, static_cast<const uint8_t*>(src) + b.offset,
                                  b.bytes(), cudaMemcpyHostToDevice));
          by_name.emplace(b.name, reinterpret_cast<const B*>(data.get() + offset));
          offset = (offset + b.bytes() + 15) & ~size_t(15);
        }
      }
      const auto* q = by_name.at("attention.wq.weight");
      const int nq = recurrent ? heads * 128 : cfg.sparse_heads * 256;
      const int nk = recurrent ? heads * 384 : 256;
      const int nv = recurrent ? heads * 192 : 256;
      if (q + nq * hidden != by_name.at("attention.wk.weight") ||
          q + (nq + nk) * hidden != by_name.at("attention.wv.weight") ||
          q + (nq + nk + nv) * hidden != by_name.at(recurrent ? "attention.wo_gate.weight" :
                                                               "attention.indexer.wk.weight"))
        throw std::logic_error("NemoChonk: noncontiguous input matrices");
    } else {
      DGPP_CUDA_OK(cudaMemcpy(data.get(), src, layout.bytes, cudaMemcpyHostToDevice));
      for (const auto& b : layout.tensors)
        if (!b.name.starts_with("experts.") || b.name.starts_with("experts.0."))
          by_name.emplace(b.name, reinterpret_cast<const B*>(data.get() + b.offset));
    }
    if (layer < cfg.layers && cfg.pattern[layer] == 'M' &&
        (by_name.at("attention.w_beta.weight") != by_name.at("attention.wo_gate.weight") + heads * 64 * hidden ||
         by_name.at("attention.w_decay.weight") != by_name.at("attention.w_beta.weight") + 3 * heads * hidden))
      throw std::logic_error("NemoChonk: noncontiguous GDP coefficient matrices");
    if (layer != cfg.draft && (layer >= cfg.layers || cfg.pattern[layer] != 'E')) return;
    std::vector<MoeExpertView> table(view_count);
    for (int w = 0; w < 2; ++w) {
      const auto key = "experts.0.w" + std::to_string(w + 1) + ".weight";
      const auto* codes = reinterpret_cast<const uint8_t*>(by_name.at(key));
      const auto* scales = reinterpret_cast<const uint8_t*>(by_name.at(key + "_scale"));
      for (int e = 0; e < experts; ++e) {
        auto& v = table[e * 3 + w];
        v.payload = codes + size_t(e) * inner * latent / 2;
        v.fp4_scales = scales + size_t(e) * inner * latent / 32;
      }
    }
    views = allocate_bytes(view_count * sizeof(MoeExpertView));
    DGPP_CUDA_OK(cudaMemcpy(views.get(), table.data(), view_count * sizeof(MoeExpertView), cudaMemcpyHostToDevice));
    launch_mxfp4_retile_latent(reinterpret_cast<const MoeExpertView*>(views.get()), experts, nullptr, latent, inner);
  }
};

// Counting and allocation pass over the same list. Only the state and
// cache survive a walk. Projection output scratch is reused across layers.
struct Work {
  size_t bytes = 0;
  uint8_t* base;
  template <class T>
  T* take(size_t n) {
    T* p = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
    bytes = (bytes + sizeof(T) * n + 255) & ~size_t(255);
    return p;
  }
  const Config cfg;
  uint8_t *state, *saved;
  MxWorkspace mx;
  uint8_t* state_at(int slot) const { return state + cfg.state_bytes() * slot; }
  uint8_t* saved_at(int row) const { return saved + cfg.state_bytes() * row; }
  int64_t* draft_pos;
  B *residual, *x, *y, *extra, *shortcut, *a, *q, *k, *v, *gate, *attn;
  float *qk, *m, *l, *c, *context_out, *folded;
  size_t c_floats;
  uint8_t* q8;
  B *idx_q, *idx_k, *idx_w;
  int32_t *selected, *counts, *counter;
  void *selector, *gemm;
  B* down;
  float *fc2, *logits, *weights;
  uint8_t *codes, *scales;
  int32_t *ids, *order, *gather, *tile_count;
  MoeSegment* segments;
  MoeTile* tiles;
  Work(uint8_t* data, size_t n, int64_t tokens, int slots, int decode, const Config& config)
      : base(data), cfg(config) {
    const int hidden = cfg.hidden, heads = cfg.heads, sparse_heads = cfg.sparse_heads;
    const int latent = cfg.latent, inner = cfg.inner, dense = cfg.dense_width();
    const size_t max_decode = std::max({kDecodeRows, slots, decode});
    state = take<uint8_t>(slots * cfg.state_bytes());
    draft_pos = take<int64_t>(slots);
    saved = take<uint8_t>(max_decode * cfg.state_bytes());
    residual = take<B>(n * 3 * hidden);
    x = take<B>(n * hidden);
    y = take<B>(n * (hidden + latent));
    extra = take<B>(n * std::max(hidden, heads * 192));
    shortcut = take<B>(n * hidden);
    a = take<B>(n * dense);
    const size_t mx_size = cfg.nano ? n * std::max(dense, sparse_heads * 256) : 0;
    mx.codes = take<uint8_t>(mx_size);
    mx.scales = take<uint8_t>(mx_size / 32);
    q = take<B>(n * std::max(sparse_heads * 256, heads * 128));
    k = take<B>(n * heads * 384);
    v = take<B>(n * heads * 192);
    gate = take<B>(n * heads * 68);
    // The distributed selector borrows this space for 16-bit token IDs.
    attn = take<B>(n * std::max(topk, sparse_heads * 256));
    qk = take<float>(n * heads * 512);
    m = take<float>(n * splits * sparse_heads);
    l = take<float>(n * splits * sparse_heads);
    // Long spans use warp attention. Each coalesced short span needs
    // at most 127 split rows per slot plus any mixed decode rows.
    const size_t split_rows = std::min(n, std::max<size_t>(4096, 127 * size_t(slots) + max_decode));
    c_floats = std::max({split_rows * splits * sparse_heads * 256,
                         max_decode * cfg.vocab_slice(0).size, n * heads * 4});
    c = take<float>(c_floats);
    context_out = take<float>(n * sparse_heads * 256);
    q8 = take<uint8_t>(n * 8 * 128);
    folded = take<float>(n * 8);
    idx_q = take<B>(n * cfg.index_heads * 128);
    idx_k = take<B>(n * 128);
    idx_w = take<B>(n * cfg.index_heads);
    selected = take<int32_t>(n * topk);
    counts = take<int32_t>(n);
    counter = take<int32_t>(2);
    selector = take<uint8_t>(dsa_select_workspace_bytes(96, tokens, 8));
    gemm = take<uint8_t>(gemm_bytes);
    down = take<B>(n * latent);
    fc2 = take<float>(n * routes * latent);
    logits = take<float>(n * experts);
    weights = take<float>(n * routes);
    codes = take<uint8_t>(n * routes * inner);
    scales = take<uint8_t>(n * routes * inner / 32);
    ids = take<int32_t>(n * routes);
    order = take<int32_t>(n * routes);
    gather = take<int32_t>(n * (routes + 1));
    tile_count = take<int32_t>(1);
    segments = take<MoeSegment>(experts + 1);
    tiles = take<MoeTile>(moe_tile_list_capacity(experts, int(n * routes), kMoeA8w4LatentRows));
  }
};
}  // namespace

void Pool::allocate(int slots, int64_t tokens, bool mtp, const Config& cfg) {
  planes_ = cfg.sparse_layers + mtp;
  init(slots, block, tokens / block);
  DGPP_CUDA_OK(cudaMalloc(&data_, size_t(tokens) * planes_ * cache_bytes));
}

SparseCache Pool::view(int layer) const {
  const size_t n = token_slots();
  auto* k = data_ + n * cache_bytes * layer;
  auto* v = k + n * 256;
  auto* ks = reinterpret_cast<float*>(v + n * 256);
  auto* vs = ks + n * 2;
  auto* index = k + n * kv_bytes;
  return {k, v, index, ks, vs, reinterpret_cast<float*>(index + n * 128), device_tables(), int(total_blocks())};
}

std::vector<CachePlane> Pool::planes() const {
  std::vector<CachePlane> list;
  for (int i = 0; i < planes_; ++i) {
    const auto p = view(i);
    for (auto* data : {p.k, p.v}) list.push_back({data, block * 256});
    for (auto* scale : {p.ks, p.vs}) list.push_back({reinterpret_cast<uint8_t*>(scale), block * 8});
    list.push_back({p.index, block * 128});
    list.push_back({reinterpret_cast<uint8_t*>(p.scales), block * 4});
  }
  return list;
}

void Pool::copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream) {
  for (const auto& p : planes())
    DGPP_CUDA_OK(cudaMemcpyAsync(p.base + dst * p.block_bytes, p.base + src * p.block_bytes,
                                 p.block_bytes, cudaMemcpyDeviceToDevice, stream));
}

struct Model::Impl {
  std::vector<Weights> weights;
  Vision vision;
  std::unique_ptr<Prefill> prefill;
  const std::vector<ImageInput>* images = nullptr;
  CublasLtGemm gemm;
  Bf12Companions packed;
  // A padded column slice keeps its physical pitch on the BF16 path.
  // Its shorter BF12 view belongs only to the unsplit decode launch.
  struct Prefix {
    int pitch;
    Bf12Matrix matrix;
  };
  std::unordered_map<const B*, Prefix> unpadded;
  const Bf12Matrix* prefix(const B* weight, int n, int k) const {
    if (unpadded.empty() || n != w.cfg.hidden) return nullptr;
    const auto it = unpadded.find(weight);
    if (it == unpadded.end() || it->second.matrix.n != n || it->second.pitch != k) return nullptr;
    return &it->second.matrix;
  }
  void project(const B* x, const B* weight, void* out, int rows, int n, int k, GemmOut type, cudaStream_t s) {
    if (rows <= projection_rows) {
      if (const auto* m = prefix(weight, n, k); m && mma_gemv_bf12_multi_accepts(*m, x, k, rows)) {
        const MmaBf12Problem p{x, *m, out};
        launch_mma_gemv_bf12_multi(&p, 1, type == GemmOut::F32, k, rows, m->k, s);
        return;
      }
    }
    gemm.matmul(x, weight, out, rows, n, k, DType::BF16, type, k, w.gemm, gemm_bytes, s);
  }
  DraftHead draft_head;
  WeightPrefetcher reads;

  // Profiling only. The routed product has one tile per distinct expert
  // through 32 rows. Draft walks have zero spans, target walks have one
  // per verification slot. The device accumulates across graph replays.
  static constexpr int shapes = 33;
  using Counts = std::array<RouteCounts, shapes * shapes>;
  Storage counters;
  RouteCounts* counts(const Batch& batch, bool capture) const {
    if (!capture || !counters || batch.count >= shapes || batch.rows >= shapes) return nullptr;
    return reinterpret_cast<RouteCounts*>(counters.get()) + batch.count * shapes + batch.rows;
  }

  // Stage the beginning of a known projection while the graph waits
  // for a collective or computes the mixer. A companion can have its
  // own allocation. A quarter projection can be a slice of the original.
  void prefetch(cudaStream_t s, const B* weight, int rows, int cols, int width, bool boundary) {
    if (!reads.enabled()) return;
    const void* ptr;
    size_t bytes;
    const size_t size = size_t(cols) * width * sizeof(B);
    if (const auto* m = prefix(weight, cols, width); m && rows <= projection_rows) {
      ptr = m->packed;
      bytes = bf12_packed_bytes(m->n, m->k);
    } else {
      gemm.resident_view(weight, size, rows, &ptr, &bytes);
    }
    // Short collectives have time for only a few MiB at the light rate.
    const size_t limit = size_t(3 + rows / 4) << 20;
    const size_t configured = l2_prefetch_settings().boundary_window_bytes;
    const size_t budget = boundary ? std::min(limit, configured ? configured : reads.default_window_bytes()) : 0;
    reads.open_window(s, budget, boundary ? reads.boundary_rate() : reads.layer_rate());
    reads.add_view(weight, ptr, std::min(size, bytes));
  }
  HeadMatrix head(int vocab_count) const {
    const B* weight = weights[w.cfg.layers]["output.weight"];
    return {.bf16 = weight, .bf12 = gemm.bf12_lookup(weight), .n = vocab_count, .k = w.cfg.hidden};
  }
  cudaEvent_t mixer_ready = nullptr, experts_ready = nullptr;
  cudaStream_t experts_stream = nullptr;
  void fork(cudaStream_t s) const {
    DGPP_CUDA_OK(cudaEventRecord(mixer_ready, s));
    DGPP_CUDA_OK(cudaStreamWaitEvent(experts_stream, mixer_ready));
  }
  void join(cudaStream_t s) const {
    DGPP_CUDA_OK(cudaEventRecord(experts_ready, experts_stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(s, experts_ready));
  }
  ~Impl() {
    if (counters) {
      Counts host;
      if (cudaMemcpy(host.data(), counters.get(), sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess) {
        for (int i = 0; i < shapes * shapes; ++i)
          if (host[i].calls)
            DGPP_LOG_INFO("NemoChonk routes slots={} rows={} calls={} experts={}", i / shapes, i % shapes,
                          host[i].calls, host[i].experts);
      }
    }
    cudaStreamDestroy(experts_stream);
    cudaEventDestroy(experts_ready);
    cudaEventDestroy(mixer_ready);
  }
  Storage scratch;
  Work w;
  Impl(int rows, int64_t tokens, int slots, int decode, const Config& cfg)
      : weights(cfg.vision_global + 1), vision(cfg),
        scratch(allocate_bytes(Work(nullptr, rows, tokens, slots, decode, cfg).bytes)),
        w(scratch.get(), rows, tokens, slots, decode, cfg) {
    DGPP_CUDA_OK(cudaMemset(scratch.get(), 0, w.bytes));
    gemm.set_decode_rows(std::max({kDecodeRows, slots, decode}));
    gemm.set_decode_mma(true, 1, projection_rows);
    // The cuBLASLt heuristic can change reduction order with M. Keep
    // the original prefill plan even when scratch allows larger chunks.
    gemm.set_pinned_rows(2048);
    gemm.set_bf12_mma_multi(Bf12Companions::enabled());
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&mixer_ready, cudaEventDisableTiming));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&experts_ready, cudaEventDisableTiming));
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&experts_stream, cudaStreamNonBlocking));
  }
};

MemoryPlan Model::plan_memory(int rows, int64_t tokens, int slots, int decode, bool mtp,
                              const Config& cfg, PrefillOptions options) {
  const int hidden = cfg.hidden, vocab_count = cfg.vocab_slice(0).size;
  if (tokens < rows || tokens % block || rows <= 0 || slots <= 0)
    throw std::invalid_argument("NemoChonk: invalid workspace or pool size");
  MemoryPlan p;
  p.context_tokens = std::min<int64_t>(context, tokens);
  p.add(cfg.nano ? "BF16 / MXFP8 trunk and packed MXFP4 experts" : "BF16 trunk and packed MXFP4 experts",
        resident_bytes(cfg) + cfg.moe_layers * view_count * sizeof(MoeExpertView));
  if (mtp) p.add("MTP", layout(cfg.draft, cfg).bytes + view_count * sizeof(MoeExpertView));
  if (mtp && draft_head_settings().blocks)
    p.add("MTP draft head screen", DraftHead::plan_bytes(vocab_count, hidden, std::max({kDecodeRows, slots, decode})));
  p.add("Pixtral encoder and adapter", vision_bytes(cfg));
  p.add("Pixtral tiled attention and projection buffers", Vision::scratch_bytes(cfg));
  if (Bf12Companions::packed_only())
    throw std::invalid_argument("NemoChonk supports bf16_weights checkpoint or bf12+bf16");
  if (Bf12Companions::enabled()) {
    size_t bytes = 0;
    for (int i = 0; i <= cfg.layers + mtp; ++i)
      dense_matrices(layout(i, cfg), cfg, [&](const auto&, int n, int k) { bytes += Bf12Companions::planned_bytes(n, k); });
    p.add("lossless BF16 decode copies", bytes, size_t(vocab_count) * hidden * 4);
  }
  if (const auto bytes = Prefill::bytes(options, cfg, rows)) p.add("optional Flash prefill", bytes);
  p.add("checkpoint staging", 0, staging_bytes(cfg));
  p.add("FP8 K/V and index", size_t(tokens) * (cfg.sparse_layers + mtp) * cache_bytes + Pool::table_bytes(slots, tokens / block));
  p.add("GDP states, rollback and scratch", Work(nullptr, rows, tokens, slots, decode, cfg).bytes);
  size_t dev, pin;
  session_core_plan_bytes(rows, slots, hidden, vocab_count, mtp, mtp ? hidden : 0, &dev, &pin, decode, true);
  p.add("session core", dev, pin);
  return p;
}

Model::Model(const std::string& checkpoint, int rank, BoundaryReducer* reducer, int rows,
             int64_t tokens, int slots, int decode, bool mtp, const Config& cfg, PrefillOptions options) : cfg_(cfg) {
  const int hidden = cfg.hidden, ranks = cfg.ranks;
  (void)plan_memory(rows, tokens, slots, decode, mtp, cfg, options);
  SessionParams sp;
  sp.max_tokens = rows;
  sp.max_cache_tokens = tokens;
  sp.max_requests = slots;
  sp.decode_rows = decode;
  sp.logits_rows = compact_logits_rows(true, decode, slots);
  sp.rank = rank;
  sp.world = ranks;
  sp.boundary = reducer;
  sp.vocab_size = vocab;
  sp.hidden = hidden;
  const auto slice = cfg.vocab_slice(rank);
  sp.lm_vocab_count = slice.size;
  sp.lm_vocab_begin = slice.begin;
  sp.max_position_embeddings = context;
  sp.block_tokens = block;
  sp.mtp = mtp;
  sp.draft_width = mtp ? hidden : 0;
  sp.eos = 2;
  init_session(sp);
  if (reducer) reducer->bind_stream(stream_);
  impl_ = std::make_unique<Impl>(rows, tokens, slots, decode, cfg);
  if (options.wy || options.mxfp8) impl_->prefill = std::make_unique<Prefill>(options, rows, gemm_bytes);
  if (const char* trace = std::getenv("DGPP_NEMO_ROUTE_COUNTS"); !rank && trace && *trace == '1') {
    impl_->counters = allocate_bytes(sizeof(Impl::Counts));
    DGPP_CUDA_OK(cudaMemset(impl_->counters.get(), 0, sizeof(Impl::Counts)));
  }
  pool_.allocate(slots, tokens, mtp, cfg);
  double pack_seconds = 0;
  load(checkpoint, rank, resident_image_dir(), [&](int layer, const Layout& l, const void* data) {
    auto& r = impl_->weights[layer];
    r.upload(layer, l, data, cfg);
    if (impl_->prefill) impl_->prefill->pack(layer, r.by_name, stream_);
    if (layer <= cfg.draft && Bf12Companions::enabled()) {
      const auto start = std::chrono::steady_clock::now();
      dense_matrices(l, cfg, [&](const Binding& b, int n, int k) {
        const B* weight = r[b.name];
        // On the last rank the loader zeros 128 or 256 trailing columns.
        // Encoding those zeros as exponent escapes forces every row raw.
        const int live = b.placement == Split::Columns ? std::min(k, b.cols - b.slice.begin) : k;
        if (cfg.ranks == 3 && live < k && n == cfg.hidden) {
          const auto m = impl_->packed.pack_single(weight, n, live, stream_, k);
          if (m.packed) impl_->unpadded.emplace(weight, Impl::Prefix{k, m});
        } else {
          impl_->packed.pack(weight, n, k, impl_->gemm, stream_);
        }
      });
      pack_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
  }, mtp, true, cfg);
  if (Bf12Companions::enabled()) {
    impl_->packed.finish(impl_->gemm, 1);
    impl_->packed.log_summary(rank, pack_seconds);
  }
  // The FFN input is dead at the draft head. Borrow it to keep even the
  // auxiliary vocabulary search in BF16 without another allocation.
  if (mtp) impl_->draft_head.init(impl_->head(lm_vocab_count_), max_decode_rows_, rank, stream_, false, impl_->w.x);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
}
Model::~Model() = default;

namespace {
// The engine interleaves chunks on a single model stream. Bind the
// current chunk's images only during its walk, also on an exception.
struct Images {
  const std::vector<ImageInput>*& current;
  Images(const std::vector<ImageInput>*& current, const std::vector<ImageInput>* value) : current(current) {
    current = value;
  }
  ~Images() { current = nullptr; }
};
void check_images(const std::vector<int64_t>& ids, const std::vector<ImageInput>& images, int64_t offset) {
  validate_image_inputs(images, offset + ids.size());
  for (const auto& im : images) {
    if (!im.pixtral) throw std::invalid_argument("NemoChonk requires Pixtral patches");
    const int stride = im.width / im.grid + 1, length = stride * (im.height / im.grid);
    for (int i = 0; i < length; ++i) {
      const int64_t pos = im.offset + i - offset;
      const int64_t expected = i + 1 == length ? 13 : (i + 1) % stride == 0 ? 12 : 10;
      if (pos >= 0 && ids[pos] != expected) throw std::invalid_argument("NemoChonk: invalid Pixtral token span");
    }
  }
}
}  // namespace

Model::Outputs Model::session_prefill_images(int req, const std::vector<int64_t>& ids,
    const std::vector<ImageInput>& images, const std::vector<int64_t>& boundaries, SnapshotRequest* snap) {
  check_images(ids, images, 0);
  Images scope(impl_->images, &images);
  return Base::session_prefill(req, ids, boundaries, snap);
}
Model::Outputs Model::session_prefill_resume_images(int req, const std::vector<int64_t>& ids,
    const std::vector<ImageInput>& images, const std::vector<int64_t>& boundaries, SnapshotRequest* snap) {
  check_req(req, "NemoChonk image prefill");
  check_images(ids, images, session_pos_[req]);
  Images scope(impl_->images, &images);
  return Base::session_prefill_resume(req, ids, boundaries, snap);
}
Model::PrefillCursor Model::session_prefill_begin(int req, const std::vector<int64_t>& ids, int64_t reserve,
    int64_t chunk, const std::vector<int64_t>& boundaries, SnapshotRequest* snap, int64_t attach,
    const std::vector<ImageInput>* images) {
  if (images) check_images(ids, *images, 0);
  return {Base::session_prefill_begin(req, ids, reserve, chunk, boundaries, snap, attach), images};
}
bool Model::session_prefill_advance(PrefillCursor& cursor, int64_t chunk) {
  Images scope(impl_->images, cursor.images);
  const int64_t budget = chunk ? chunk : cursor.budget_tokens;
  if (!prefill_checkpoint_ || cfg_.nano || cfg_.ranks != 4 || !can_checkpoint(cursor, budget))
    return Base::session_prefill_advance(cursor, chunk);

  // A single request owns this walk. The final chunk fits the current
  // budget, including the last cache interval. Keep the original cut
  // for the cache and take its recurrent state inside the GDP kernels.
  const int64_t cut = cursor.span_end();
  const int prefix = static_cast<int>(cut - cursor.next);
  ++cursor.cut_index;
  checkpoint_rows_ = prefix;
  try {
    Base::session_prefill_advance(cursor, chunk);
  } catch (...) {
    checkpoint_rows_ = 0;
    --cursor.cut_index;
    throw;
  }
  checkpoint_rows_ = 0;
  for (auto* snap = cursor.snap; snap; snap = snap->next) {
    if (snap->taken || snap->position != cut) continue;
    PrefillBatch<Base>::take_snapshot(*this, cursor.req, *snap, 4096, prefix - 1);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  return true;
}

void Model::write_prefill_snapshot(int req, const SnapshotRequest& snap, int suffix, int last_prefix_row) {
  if (!prefill_checkpoint_ || suffix != 4096 || last_prefix_row < 0 || last_prefix_row >= max_tokens_)
    throw std::logic_error("NemoChonk: invalid prefill checkpoint");
  auto* dst = static_cast<uint8_t*>(snap.dst);
  write_state_snapshot(req, dst, 0);
  // The MTP ring now holds the end of the prompt. The normalized
  // target hidden rows are still intact, including the one at the cut.
  if (mtp_)
    DGPP_CUDA_OK(cudaMemcpyAsync(dst + cfg_.state_bytes(), h_ + size_t(last_prefix_row) * cfg_.hidden,
                                cfg_.hidden * sizeof(B), cudaMemcpyDeviceToDevice, stream_));
}

void Model::apply_images(B* dst, int64_t start, int n) {
  if (!impl_->images) return;
  const int hidden = cfg_.hidden;
  for (const auto& im : *impl_->images) {
    const int cols = im.width / im.grid;
    const B* rows = nullptr;
    for (int y = 0; y < im.height / im.grid; ++y) {
      const int64_t row = im.offset + y * (cols + 1);
      const auto first = std::max(row, start), end = std::min(row + cols, start + n);
      if (first >= end) continue;
      if (!rows)
        rows = impl_->vision.encode(im, [&](int i, const char* name) { return impl_->weights[i][name]; }, stream_);
      copy_rows_bf16(dst + (first - start) * hidden, rows + (y * cols + first - row) * hidden, end - first, hidden,
                     stream_);
    }
  }
}
Model::Outputs Model::resume_prompt_logits(int req) {
  const int64_t pos = session_position(req);
  if (!supports_prompt_endpoint() || pos <= 0 || mtp_pos_[req] != pos - 1)
    throw std::logic_error("NemoChonk: invalid prompt endpoint");
  // write_snapshot saves precisely the normalized row used for the
  // original head. Preserve the one-row lag until the new first pick.
  const auto* source = mtp_window(req) + ((pos - 1) % max_decode_rows_) * cfg_.hidden;
  DGPP_CUDA_OK(cudaMemcpyAsync(h_, source, cfg_.hidden * sizeof(B), cudaMemcpyDeviceToDevice, stream_));
  impl_->gemm.matmul(h_, impl_->weights[cfg_.layers]["output.weight"], logits_, 1, lm_vocab_count_,
                     cfg_.hidden, DType::BF16, GemmOut::F32, cfg_.hidden, impl_->w.gemm, gemm_bytes, stream_);
  RowRun row{};
  row.req = req;
  row.T = 1;
  row.pos0 = pos - 1;
  return finish_run(row, Outputs{});
}

void Model::graph_prepare() { dsa_prepare_kernel_smem(); }
void Model::reset_slot_state(int req) {
  pool_.release_request_blocks(req, stream_);
  DGPP_CUDA_OK(cudaMemsetAsync(impl_->w.state_at(req), 0, cfg_.state_bytes(), stream_));
}

SpecSegments Model::spec_segments(int req, int row) const {
  SpecSegments result;
  result.seg[result.count++] = {impl_->w.state_at(req), impl_->w.saved_at(row), cfg_.state_bytes(), cfg_.state_bytes(), cfg_.state_bytes()};
  return result;
}

void Model::write_state_snapshot(int req, uint8_t* dst, int row) {
  const auto& w = impl_->w;
  DGPP_CUDA_OK(cudaMemcpyAsync(dst, row < 0 ? w.state_at(req) : w.saved_at(row), cfg_.state_bytes(),
                               cudaMemcpyDeviceToDevice, stream_));
}
void Model::read_state_snapshot(int req, const uint8_t* src) {
  DGPP_CUDA_OK(cudaMemcpyAsync(impl_->w.state_at(req), src, cfg_.state_bytes(), cudaMemcpyDeviceToDevice, stream_));
}

namespace {
void routed(const Weights& layer, const Work& w, const Batch& b, B* out, cudaStream_t s,
            const B* columns = nullptr, RouteCounts* counts = nullptr) {
  const int latent = w.cfg.latent, inner = w.cfg.inner;
  const auto* views = reinterpret_cast<const MoeExpertView*>(layer.views.get());
  const int n = b.rows * routes;
  // Keep the per-token input separate from the per-route output.
  // The second product consumes only the latter, so its FP32 destination
  // can hold the first product's input codes and scales until then.
  static_assert(routes * sizeof(float) >= 2);
  auto* input = reinterpret_cast<uint8_t*>(w.fc2);
  auto* scales = input + b.rows * latent;
  const auto* bias = reinterpret_cast<const float*>(layer["router_biases"]);
  if (columns) route_columns(columns, bias, w.ids, w.weights, input, scales, b.rows, s, w.cfg.nano, w.cfg.ranks);
  else route(w.logits, bias, w.ids, w.weights, b.rows, s, w.cfg.nano);
  // Large prefill spans have enough repeated experts to amortize the
  // extra padding. The list and both products must use the same height.
  const bool wide = b.rows >= (w.cfg.nano ? 1024 : 2048);
  const int tile_rows = wide ? kMoeA8w4TileRows : kMoeA8w4LatentRows;
  build_moe_route_tiles(w.ids, b.rows, routes, experts, b.pos, w.gather, w.order, w.segments,
                        tile_rows, w.tiles, w.tile_count, s);
  const int cap = std::min(n, moe_tile_list_capacity(experts, n, tile_rows));
  if (!columns) launch_mxfp8_quantize_rows(w.down, latent, b.rows, latent, input, scales, s);
  launch_nemochonk_moe_relu2(input, scales, w.gather, w.segments, views, w.tiles, w.tile_count, cap,
                              w.codes, w.scales, s, latent, inner, tile_rows);
  launch_moe_grouped_a8w4_f32(w.codes, inner, w.scales, inner / 32, nullptr, w.segments, experts, b.rows,
                              views, 1, w.fc2, latent, latent, inner, s, w.tiles, w.tile_count, cap, true, tile_rows);
  combine(w.fc2, w.weights, w.order, b.pos, out, b.rows, s, counts, w.tile_count, latent);
}

template <class Matmul>
void sparse(const Weights& r, const Work& w, Batch b, const SparseCache& p, IGemm& gemm, const Matmul& matmul,
            bool select, bool fill_only, RowRun run, cudaStream_t s, int draft_groups = 0,
            const IndexPlan& plan = {}, bool mx = false) {
  const int n = b.rows, hidden = w.cfg.hidden, sparse_heads = w.cfg.sparse_heads;
  // The three narrow K/V and index projections share the query launch.
  // Keep the per-span dispatch for mixed prefill and skip Q on cache fills.
  const GemmProduct projections[] = {
      {w.x, r["attention.wq.weight"], w.q, sparse_heads * 256},
      {w.x, r["attention.wk.weight"], w.k, 256},
      {w.x, r["attention.wv.weight"], w.v, 256},
      {w.x, r["attention.indexer.wk.weight"], w.idx_k, 128}};
  if (draft_groups) {
    // Cache all valid keys and values. Only the last accepted hidden state
    // of each prefix feeds either query, the index weights or the residual.
    gather_draft_inputs(b, w.shortcut, w.x, w.ids, w.draft_pos, w.residual, w.extra, draft_groups, s, hidden);
  }
  // The packed rows extend into the adjacent K scratch. The append
  // reads K and V in place, and the index norm still writes dense rows.
  const bool joined = r.packed_sparse && !run.decode && !run.num_spans && n >= 2048;
  const int q_cols = sparse_heads * 256;
  const int pitch = joined ? q_cols + 512 + (mx ? 0 : 128) : q_cols;
  if (joined) {
    matmul(w.x, projections[0].weight, w.q, pitch);
    if (mx) matmul(w.x, projections[3].weight, w.idx_k, 128);
  } else if (w.cfg.nano) {
    // The sparse Q/K/V share one dynamic activation conversion. The
    // index key is a separate BF16 product, even in an MXFP8 layer.
    launch_mxfp8_quantize_rows(w.x, hidden, n, hidden, w.mx.codes, w.mx.scales, s);
    for (int i = (fill_only || draft_groups) ? 1 : 0; i < 3; ++i) {
      const auto& proj = projections[i];
      w.mx.project(proj.weight, static_cast<B*>(proj.out), n, proj.n, hidden, s);
    }
    if (draft_groups)
      w.mx.linear(w.extra, projections[0].weight, w.q, draft_groups, sparse_heads * 256, hidden, s);
    matmul(w.x, projections[3].weight, w.idx_k, 128);
  } else if (draft_groups) {
    gemm.matmul_group(projections + 1, 3, n, hidden, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
    gemm.matmul(w.extra, projections[0].weight, w.q, draft_groups, sparse_heads * 256, hidden,
                DType::BF16, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
  } else if (run.decode && !fill_only) {
    gemm.matmul_group(projections, 4, n, hidden, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
  } else {
    for (int i = fill_only ? 1 : 0; i < 4; ++i) {
      const auto& proj = projections[i];
      matmul(proj.act, proj.weight, static_cast<B*>(proj.out), proj.n);
    }
  }
  normalize(joined && !mx ? w.q + q_cols + 512 : w.idx_k, r["attention.indexer.k_norm.weight"],
            r["attention.indexer.k_norm.bias"], w.idx_k, n, 128, s, joined && !mx ? pitch : 128);
  const int queries = draft_groups ? draft_groups : n;
  if (draft_groups > 32) throw std::logic_error("NemoChonk draft exceeds the compact query limit");
  if (select && !fill_only && w.cfg.nano) {
    const auto* x = draft_groups ? w.extra : w.x;
    normalize(x, r["attention.indexer.q_input_norm.weight"], r["attention.indexer.q_input_norm.bias"],
              w.a, queries, hidden, s);
    w.mx.linear(w.a, r["attention.indexer.wq_b.weight"], w.idx_q, queries, w.cfg.index_heads * 128, hidden, s);
    if (draft_groups) {
      gemm.matmul(x, r["attention.indexer.weights_proj.weight"], w.idx_w, queries, w.cfg.index_heads, hidden,
                  DType::BF16, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
    } else {
      matmul(x, r["attention.indexer.weights_proj.weight"], w.idx_w, w.cfg.index_heads);
    }
  } else if (select && !fill_only && run.decode && queries <= 32) {
    // The positions change on every replay. The index norm publishes a
    // gate in selector scratch, consumed before the selector resets it.
    const auto* x = draft_groups ? w.extra : w.x;
    normalize_index(x, r["attention.indexer.q_input_norm.weight"], r["attention.indexer.q_input_norm.bias"],
                    w.a, queries, draft_groups ? w.draft_pos : b.pos, w.counter, s);
    launch_mma_gemv_bf16_bf16_gated(w.a, hidden, r["attention.indexer.wq_b.weight"], w.idx_q, queries,
                                     1024, hidden, 1024, w.counter, s);
    launch_mma_gemv_bf16_bf16_gated(x, hidden, r["attention.indexer.weights_proj.weight"], w.idx_w, queries,
                                     8, hidden, 8, w.counter, s);
  } else if (select && !fill_only) {
    normalize(w.x, r["attention.indexer.q_input_norm.weight"], r["attention.indexer.q_input_norm.bias"],
              w.a, n, hidden, s);
    matmul(w.a, r["attention.indexer.wq_b.weight"], w.idx_q, 1024);
    matmul(w.x, r["attention.indexer.weights_proj.weight"], w.idx_w, 8);
  }
  const int stride = draft_groups ? n / draft_groups : 1;
  append(b, p, {joined ? w.q + q_cols : w.k, joined ? w.q + q_cols + 256 : w.v,
                w.idx_k, w.idx_q, w.idx_w, w.q8, w.folded, stride, w.cfg.index_heads,
                joined ? pitch : 256}, select && !fill_only, s);
  if (fill_only) return;
  if (draft_groups) {
    b = {w.ids, w.draft_pos, nullptr, 0, draft_groups, 0};
    run.T = draft_groups;
  }
  if (select) {
    const auto score = [&](int first, int rows) {
      for (int t = first; t < first + rows; t += 96) {
        dsa_select_decode(w.q8 + t * 8 * 128, w.folded + t * 8, b.ids + t, b.pos + t,
                          std::min(first + rows - t, 96), p.table, p.blocks, p.index, p.scales,
                          block, 8, 128, topk, 1, topk, w.selected + t * topk, w.counts + t,
                          w.selector, int64_t(p.blocks) * block, w.counter, 0, s, true,
                          w.cfg.index_heads == 4 && !run.decode);
      }
    };
    int next = 0;
    for (const auto& shard : plan.shards) {
      score(next, shard.first - next);
      // The attention output is dead until cast_rows below. Borrow it
      // for short IDs and exchange longer IDs directly in place.
      const bool narrow = shard.words == topk;
      for (const auto& span : shard.owned) {
        score(span.first, span.rows);
        if (narrow) pack_selected(w.selected + span.first * topk, w.attn + span.first * topk, span.rows, s);
      }
      auto* dest = w.selected + shard.first * topk;
      auto* wire = narrow ? w.attn + shard.first * topk : reinterpret_cast<uint16_t*>(dest);
      plan.boundary->settle();
      DGPP_CUDA_OK(cudaStreamSynchronize(s));
      if (!plan.bus->all_gather(wire, shard.rows, shard.words))
        throw std::runtime_error("NemoChonk: bulk index gather unavailable after dealing rows");
      finish_selected(narrow ? wire : nullptr, dest, w.counts + shard.first, shard.rows, s);
      next = shard.first + shard.rows;
    }
    score(next, b.rows - next);
  } else {
    causal_list(b, w.selected, w.counts, s);
  }
  attention_groups(w.cfg, run, w.c_floats, [&](int first, int rows, bool warp, int visible) {
    const int width = sparse_heads * 256;
    const auto* q = w.q + first * pitch;
    const auto* k = reinterpret_cast<const B*>(p.k);
    const auto* v = reinterpret_cast<const B*>(p.v);
    const auto* selected = w.selected + first * topk;
    const auto* counts = w.counts + first;
    auto* output = w.context_out + first * width;
    if (visible) {
      // The previous group's combine has already consumed its split
      // partials on this stream. Borrow that space for this prefix.
      staged_prefill(p, b.ids + first, visible, q, selected, counts, rows, sparse_heads, w.c, output, s, pitch);
    } else if (warp) {
      qsa_attn_prefill_warp(q, pitch, k, v, b.ids + first, selected, topk, counts, rows,
                            sparse_heads, 1, block, p.table, p.blocks, 1.f / 16.f, output, s, p.ks, p.vs, true);
    } else {
      qsa_attn_partial_gather(q, pitch, k, v, b.ids + first, selected, topk, counts, rows, splits,
                              sparse_heads, 1, 256, block, p.table, p.blocks, 1.f / 16.f, w.m, w.l, w.c,
                              s, 0, gather_heads_per_block(sparse_heads), 1, p.ks, p.vs, true);
      dsa_attn_combine(w.m, w.l, w.c, rows, splits, sparse_heads, 256, output, s);
    }
  });
  cast_rows(w.context_out, w.attn, b.rows * sparse_heads * 256, s);
}

template <class Matmul>
void experts_partial(const Weights& r, const Work& w, const Batch& batch, const B* x, B* partial,
                     const Matmul& matmul, cudaStream_t s, RouteCounts* counts = nullptr) {
  matmul(x, r["gate.weight"], w.logits, experts);
  matmul(x, r["routed_expert_down_proj.weight"], w.down, w.cfg.latent);
  routed(r, w, batch, partial, s, nullptr, counts);
}

// For a short graph the replicated MoE projections cost more to read
// than a gather of their output columns. Every dot product still sees
// all its inputs. The two input products share one gather.
struct Columns {
  BoundaryReducer *bus, *bulk;
  bool graph;
  int rank, rows;
  const Config& cfg;
  Columns(BoundaryReducer* reducer, int rank, int rows, bool graph, const Config& cfg)
      : bus(graph && reducer && ((cfg.ranks == 4 && rows <= 32 && reducer->can_gather_quarters()) ||
                                 (cfg.ranks == 3 && rows <= 32 && reducer->can_gather_thirds()))
                ? reducer : nullptr),
        bulk(!graph && rows >= 512 ? reducer : nullptr), graph(graph), rank(rank), rows(rows), cfg(cfg) {}
  int gate_width() const { return cfg.ranks == 3 ? third_gate : experts / cfg.ranks; }
  int up_width() const { return cfg.ranks == 3 ? third_up : cfg.hidden / cfg.ranks; }
  // The output gather stops earlier than the inputs on Nano and TP4 Flash.
  bool gather_output() const {
    return bus && (cfg.nano ? rows < 16 : rows * cfg.hidden < 32 * 5120);
  }
  void project(const Weights& r, const Work& w, const B* x, cudaStream_t s) const {
    const int g = gate_width(), l = cfg.latent / cfg.ranks, hidden = cfg.hidden;
    auto* slot = w.a + rank * rows * (2 * g + l);
    const int start = std::min(rank * g, experts - g);
    launch_mma_gemv_bf16_mixed_pair(x, r["gate.weight"] + start * hidden, reinterpret_cast<float*>(slot), g,
                                   r["routed_expert_down_proj.weight"] + rank * l * hidden, slot + rows * 2 * g,
                                   l, rows, hidden, s);
  }
  void gather(const Work& w, bool input) const {
    const int width = input ? 2 * gate_width() + cfg.latent / cfg.ranks : up_width();
    if (!bus->token_partition(w.a, cfg.ranks, rows * width, true))
      throw std::logic_error("NemoChonk: projection gather exceeds latency slot");
  }
};

template <class Matmul, class Stage, class Fold>
B* ffn(const Weights& r, auto& model, const Batch& batch, const B* routed_input, const Matmul& matmul,
       const Stage& stage, const Fold& fold, cudaStream_t s, Columns columns, const B* prepared = nullptr,
       int next_mixer = -1, bool* deferred_update = nullptr, MxRows mx = {}) {
  // When requested, leave the final reduction for the caller to
  // interleave with the residual update. mixer_ready fences the
  // complete buffer in that case. A combined fold finishes here.
  // Decode carries the two TP partials in one message. Bulk prefill
  // can start the latent sum while the shared expert is still running.
  const auto& w = model.w;
  const int hidden = w.cfg.hidden, latent = w.cfg.latent;
  const int message = hidden + (routed_input ? latent : 0);
  B* update = stage(message);
  B* partial = update + batch.rows * hidden;
  const bool split = routed_input && columns.bus;
  if (split) {
    // In the trunk the mixer already projected the shortcut during its
    // fold. The draft consumes its post-attention state directly.
    if (!prepared) columns.project(r, w, routed_input, s);
    model.fork(s);
    columns.gather(w, true);
    routed(r, w, batch, partial, s, w.a, model.counts(batch, columns.graph));
  } else if (prepared) {
    if (prepared != partial)
      copy_rows_bf16(partial, prepared, batch.rows, latent, s);
  } else if (routed_input) {
    experts_partial(r, w, batch, routed_input, partial, matmul, s, model.counts(batch, columns.graph));
  }
  if (routed_input && columns.bulk) DGPP_CUDA_OK(cudaEventRecord(model.experts_ready, s));
  // Run the shared expert beside the gather and routed branch. The
  // gather owns w.a, so borrow the completed mixer's key buffer. Only
  // this branch uses the GEMM workspace. Its output ends at partial.
  const auto stream = split ? model.experts_stream : s;
  B* mid = split ? w.k : w.a;
  const std::string prefix = routed_input ? "shared_experts." : "ffn.ffn.";
  const int width = routed_input ? w.cfg.inner : w.cfg.dense_width();
  if (w.cfg.nano) {
    w.mx.ffn(w.x, r[prefix + "w1.weight"], r[prefix + "w2.weight"], mid, update,
             batch.rows, hidden, width, stream);
  } else {
    matmul(w.x, r[prefix + "w1.weight"], mid, width, hidden, stream);
    if (mx.codes) encode_mx(mid, batch.rows, width, mx, stream, true);
    else activate(mid, batch.rows * width, stream);
    matmul(mid, r[prefix + "w2.weight"], update, hidden, width, stream);
  }
  if (split) model.join(s);
  if (!routed_input) {
    if (deferred_update) {
      DGPP_CUDA_OK(cudaEventRecord(model.mixer_ready, s));
      *deferred_update = true;
    } else {
      fold(update, message);
    }
    return update;
  }
  const int cols = columns.gather_output() ? columns.up_width() : hidden;
  const int offset = columns.gather_output() ? std::min(columns.rank * cols, hidden - cols) : 0;
  const auto* up = r["routed_expert_up_proj.weight"] + offset * latent;
  if (columns.graph) model.prefetch(s, up, batch.rows, cols, latent, true);
  // The event fences only the producer of the buffer being reduced.
  // Submit each reduction with the other branch's GEMMs already queued.
  // Only one transfer is outstanding, and the buffers are disjoint.
  if (columns.bulk) DGPP_CUDA_OK(cudaEventRecord(model.mixer_ready, s));
  const bool overlap = columns.bulk &&
      columns.bulk->begin_async_after(partial, batch.rows, latent, model.experts_ready);
  if (overlap) columns.bulk->end_async();
  else fold(update, message);
  normalize(partial, r["routed_expert_norm.weight"], nullptr, w.down, batch.rows, latent, s);
  matmul(w.down, up, columns.gather_output() ? w.a + columns.rank * cols * batch.rows : w.extra, cols, latent);
  if (overlap && deferred_update) {
    *deferred_update = true;
  } else if (overlap) {
    if (columns.bulk->begin_async_after(update, batch.rows, hidden, model.mixer_ready)) columns.bulk->end_async();
    else fold(update, hidden);
  }
  if (columns.gather_output()) {
    if (next_mixer >= 0 && (!w.cfg.nano || w.cfg.pattern[next_mixer] == 'M')) {
      const int q_cols = w.cfg.pattern[next_mixer] == 'M' ? w.cfg.heads * 128 : w.cfg.sparse_heads * 256;
      model.prefetch(s, model.weights[next_mixer]["attention.wq.weight"], batch.rows, q_cols, hidden, true);
    }
    // Leave the slices in rank order for the residual update.
    columns.gather(w, false);
  }
  return update;
}
}  // namespace

Model::Outputs Model::run_rows(const RowRun& run) {
  // The wide graph needs kernel-only lowering. Never let its storage
  // ceiling change the prefill algorithm for a short prompt.
  impl_->gemm.set_decode_rows(run.decode ? max_decode_rows_ : std::min(max_decode_rows_, projection_rows));
  const auto input = begin_run(run);
  const int n = run.T;
  const int hidden = cfg_.hidden, latent = cfg_.latent, layers = cfg_.layers;
  const int heads = cfg_.heads, sparse_heads = cfg_.sparse_heads;
  const auto* pattern = cfg_.pattern;
  const Batch batch{input.req_ids, input.pos, input.spans, input.num_requests, n,
                    run.decode ? (run.snapshots ? n : 0) : run.decode_rows()};
  const auto& w = impl_->w;
  const auto& globals = impl_->weights[layers];
  auto& gemm = impl_->gemm;
  auto s = stream_;
  bool select = run.decode;
  if (!run.num_spans) select |= run.pos0 + n > nemo::topk;
  for (int i = 0; i < run.num_spans; ++i) select |= run.span_pos0[i] + run.span_lens[i] > nemo::topk;
  const ProjectionGroups groups(run, cfg_);
  auto* prefill = impl_->prefill.get();
  if (run.decode || run.capture || run.num_spans || run.req < 0 || !Prefill::eligible(n) ||
      batch.count != 1 || batch.save || (impl_->images && !impl_->images->empty())) prefill = nullptr;
  const bool mx = prefill && prefill->options.mxfp8;
  const auto inputs = mx ? prefill->activations() : MxRows{};
  const auto matmul_on = [&](cudaStream_t stream, const B* x, const B* weight, auto* out, int cols, int width) {
    using Dst = std::remove_pointer_t<decltype(out)>;
    constexpr auto type = std::is_same_v<Dst, float> ? GemmOut::F32 : GemmOut::BF16;
    if constexpr (type == GemmOut::BF16) {
      if (mx && prefill->multiply(x, weight, out, n, cols, width, w.gemm, stream)) return;
    }
    // Split-attention scratch is idle during these projections. Avoid
    // packing the small coefficient products and the FP32 router.
    const bool pack = type == GemmOut::BF16 && groups.split() && cols >= 128 &&
                      size_t(groups.rows) * (width + cols) <= 2 * w.c_floats;
    if (pack) {
      auto* input_rows = reinterpret_cast<B*>(w.c);
      auto* output_rows = input_rows + groups.rows * width;
      for (auto r : groups.wide)
        copy_rows_bf16(input_rows + r.packed * width, x + r.first * width, r.count, width, stream);
      impl_->project(input_rows, weight, output_rows, groups.rows, cols, width, type, stream);
      for (auto r : groups.wide)
        copy_rows_bf16(out + r.first * cols, output_rows + r.packed * cols, r.count, cols, stream);
    }
    run.for_each_kernel_group(merge_projection_spans,
      [&](int start, int rows, bool, int) {
        if (pack && rows > projection_rows) return;
        impl_->project(x + start * width, weight, out + start * cols, rows, cols, width, type, stream);
      });
  };
  const auto matmul = [&](const B* x, const B* weight, auto* out, int cols, int width = 0,
                          cudaStream_t stream = nullptr) {
    matmul_on(stream ? stream : s, x, weight, out, cols, width ? width : hidden);
  };
  const auto stage = [&](int width) {
    if (!boundary_) return w.y;
    auto* buffer = boundary_->stage(n, width);
    if (!buffer && run.capture) throw std::runtime_error("NemoChonk: graph fold exceeds staging capacity");
    return buffer ? buffer : w.y;
  };
  const auto fold = [&](B* buffer, int width) {
    if (!boundary_) return;
    if (!run.capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(s));
    boundary_->reduce(buffer, n, width);
  };

  embed_gather_bf16(globals["tok_embeddings.weight"], input.tokens, w.residual, n, hidden, s);
  if (!run.decode) apply_images(w.residual, run.pos0, n);
  const size_t row_bytes = size_t(n) * hidden * 2;
  for (int i = 1; i < 3; ++i)
    copy_rows_bf16(w.residual + i * n * hidden, w.residual, n, hidden, s);

  Outputs out;
  int rec = 0, idx = 0;
  B* prepared = nullptr;
  const Columns columns(boundary_, rank_, n, run.capture, cfg_);
  const IndexPlan index_plan(run, boundary_, rank_, cfg_.ranks);
  // At prefill widths one block per token is enough to retain all
  // three streams through the next read. Decode needs the wider grid.
  const bool fuse = n >= 128;
  const bool pipeline = boundary_ && !cfg_.nano && cfg_.ranks == 4 && !run.decode &&
                        !run.capture && n >= 4096 && boundary_->prefill_shards();
  const auto readers = [&](int i) -> std::pair<WideRead, WideRead> {
    if (i == layers) return {{globals["wide_residual_readout.read_logit"], globals["norm.weight"], h_}, {}};
    const auto& r = impl_->weights[i];
    const std::string branch = pattern[i] == 'M' || pattern[i] == '*' ? "attention" : "ffn";
    WideRead shortcut{};
    if (pattern[i + 1] == 'E') {
      const auto& moe = impl_->weights[i + 1];
      shortcut = {moe["shortcut_moe_reader.read_logit"], moe["shortcut_moe_pre_norm.weight"], w.shortcut};
    }
    return {{r[branch + "_connection.reader.read_logit"], r[branch + "_norm.weight"], w.x}, shortcut};
  };
  const auto read = [&](int i) {
    const auto [a, b] = readers(i);
    wide_read(w.residual, a.read, a.weight, a.out, n, s, b.read, b.weight, b.out, hidden);
  };
  read(0);
  if (mx) encode_mx(w.x, n, hidden, inputs, s);
  for (int i = 0; i < layers; ++i) {
    const auto& r = impl_->weights[i];
    const char kind = pattern[i];
    const bool mixer = kind == 'M' || kind == '*';
    const std::string branch = mixer ? "attention" : "ffn";
    B* update = nullptr;
    B* extra = nullptr;
    bool deferred = false;
    // The shortcut reads the previous layer. On a long single span
    // its two products can run beside the recurrence. GDP needs the
    // start of w.c for coefficients. Reserve a separate aligned
    // workspace so the mixer output can use w.gemm concurrently.
    const bool project_early = pipeline && kind == 'M' && pattern[i + 1] == 'E' && !run.num_spans &&
                               n * heads * sizeof(float4) <= gemm_bytes &&
                               w.c_floats * sizeof(float) >= 2 * gemm_bytes;
    if (mixer) {
      if (kind == 'M') {
        const bool joined = packed_gdp(cfg_) && !run.decode && !run.num_spans && n >= 512;
        // For a single long prefill the four projections share one BF16
        // GEMM. The packed rows span the adjacent Q, K and V scratch.
        // Keep beta and decay separate to preserve their reduction order.
        B* k = joined ? w.q + heads * 128 : w.k;
        B* v = joined ? w.q + heads * 512 : w.v;
        B* gate = joined ? w.q + heads * 704 : w.gate;
        B* coefficients = run.decode ? nullptr : w.gate + n * heads * 64;
        const bool overlap = joined && w.c_floats * sizeof(float) >= gemm_bytes;
        if (joined) {
          // The small products and the packed projection only share
          // their input. Reuse split-attention space as a second GEMM
          // workspace until GDP writes its update coefficients.
          if (overlap) {
            impl_->fork(s);
            auto project = [&](const char* name, B* out, int cols) {
              gemm.matmul(w.x, r[name], out, n, cols, hidden, DType::BF16, GemmOut::BF16,
                          hidden, w.c, gemm_bytes, impl_->experts_stream);
            };
            project("attention.w_decay.weight", coefficients + n * heads * 3, heads);
            project("attention.w_beta.weight", coefficients, heads * 3);
          }
          matmul(w.x, r["attention.wq.weight"], w.q, heads * 768);
          if (overlap) impl_->join(s);
        } else {
          const GemmProduct projections[] = {
              {w.x, r["attention.wq.weight"], w.q, heads * 128},
              {w.x, r["attention.wk.weight"], k, heads * 384},
              {w.x, r["attention.wv.weight"], v, heads * 192},
              {w.x, r["attention.wo_gate.weight"], gate, heads * (run.decode ? 68 : 64)}};
          if (run.decode)
            gemm.matmul_group(projections, 4, n, hidden, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
          else
            for (const auto& p : projections) matmul(p.act, p.weight, static_cast<B*>(p.out), p.n);
        }
        if (coefficients && !overlap) {
          matmul(w.x, r["attention.w_decay.weight"], coefficients + n * heads * 3, heads);
          matmul(w.x, r["attention.w_beta.weight"], coefficients, heads * 3);
        }
        Gdp g{w.q, k, v, gate, coefficients, r["attention.q_conv1d.weight"],
              r["attention.k_conv1d.weight"], r["attention.v_conv1d.weight"], r["attention.decay.A_log"],
              r["attention.decay.dt_bias"], r["attention.o_norm.weight"], w.qk,
              w.state + cfg_.gdp_bytes() * rec, w.saved + cfg_.gdp_bytes() * rec,
              w.extra, reinterpret_cast<float4*>(w.c), joined, checkpoint_rows_};
        if (run.capture) impl_->prefetch(s, r["attention.wo.weight"], n, hidden, heads * 64, false);
        if (project_early) impl_->fork(s);
        if (prefill && prefill->options.wy) prefill->recurrence(batch, g, w.attn, run.req, s);
        else gdp(batch, g, w.attn, s, heads);
        if (project_early) {
          const auto& next = impl_->weights[i + 1];
          auto* tmp = w.c + gemm_bytes / sizeof(float);
          gemm.matmul(w.shortcut, next["gate.weight"], w.logits, n, experts, hidden, DType::BF16,
                      GemmOut::F32, hidden, tmp, gemm_bytes, impl_->experts_stream);
          const auto* down = next["routed_expert_down_proj.weight"];
          if (!mx || !prefill->multiply(w.shortcut, down, w.down, n, latent, hidden, tmp, impl_->experts_stream))
            gemm.matmul(w.shortcut, down, w.down, n, latent, hidden, DType::BF16,
                        GemmOut::BF16, hidden, tmp, gemm_bytes, impl_->experts_stream);
        }
        ++rec;
      } else {
        sparse(r, w, batch, pool_.view(idx++), gemm, matmul, select, false, run, s, 0, index_plan, mx);
      }
      update = stage(hidden);
      if (cfg_.nano && kind == '*')
        w.mx.linear(w.attn, r["attention.wo.weight"], update, n, hidden, sparse_heads * 256, s);
      else matmul(w.attn, r["attention.wo.weight"], update, hidden, kind == 'M' ? heads * 64 : sparse_heads * 256);
      // The shortcut reads the pre-mixer residual. Fork the graph at
      // the mixer projection, so the collective and the experts can run
      // together. They touch disjoint slices of the next FFN's message.
      if (boundary_ && run.capture && pattern[i + 1] == 'E') {
        const auto other = impl_->experts_stream;
        impl_->fork(s);
        fold(update, hidden);
        prepared = stage(hidden + latent) + n * hidden;
        const auto project = [&](const B* x, const B* weight, auto* dst, int cols) {
          matmul_on(other, x, weight, dst, cols, hidden);
        };
        const auto& next = impl_->weights[i + 1];
        if (columns.bus) columns.project(next, w, w.shortcut, other);
        else experts_partial(next, w, batch, w.shortcut, prepared, project, other, impl_->counts(batch, true));
        impl_->join(s);
      } else if (boundary_ && n >= 128 && pattern[i + 1] == 'E') {
        // In prefill the host starts a bulk transfer at the event while
        // the GPU continues with the experts on its original stream.
        DGPP_CUDA_OK(cudaEventRecord(impl_->mixer_ready, s));
        prepared = w.y + n * hidden;
        if (project_early) {
          impl_->join(s);
          routed(impl_->weights[i + 1], w, batch, prepared, s);
        } else {
          experts_partial(impl_->weights[i + 1], w, batch, w.shortcut, prepared, matmul, s);
        }
        if (boundary_->begin_async_after(update, n, hidden, impl_->mixer_ready)) boundary_->end_async();
        else fold(update, hidden);
      } else if (pipeline) {
        DGPP_CUDA_OK(cudaEventRecord(impl_->mixer_ready, s));
        deferred = true;
      } else {
        fold(update, hidden);
      }
    } else {
      update = ffn(r, *impl_, batch, kind == 'E' ? w.shortcut : nullptr, matmul, stage, fold, s, columns,
                   prepared, i + 1, pipeline ? &deferred : nullptr, inputs);
      prepared = nullptr;
      if (kind == 'E') extra = columns.gather_output() ? w.a : w.extra;
    }
    const auto* write = r[branch + "_connection.writer.write_logit"];
    const auto* keep = r[branch + "_connection.writer.discount.retention_logit"];
    if (fuse) {
      const auto [a, b] = readers(i + 1);
      const auto next = i + 1 < layers ? inputs : MxRows{};
      if (deferred) {
        // Only the shared or mixer output travels on the bus. The
        // stream orders any latent projection before the first read.
        // The next transfer can proceed while the previous rows
        // update the residual and produce the next layer's inputs.
        for (int first = 0; first < n;) {
          // The TP4 two-rail bus stages 128 stripes of 256 KiB per
          // segment. Fit a full segment, rounded down to 32 rows.
          // A shared output starts with about half the segments
          // to cover the latent projection. Absorb small tails.
          constexpr int rows = (32 << 20) / (sizeof(B) * flash.hidden) / 32 * 32;
          const int segments = extra && !first ? std::max(1, (n + rows) / (2 * rows)) : 1;
          int count = segments * rows;
          if (n - first < count + 1024) count = n - first;
          auto* part = update + first * hidden;
          if (boundary_->begin_async_after(part, count, hidden, impl_->mixer_ready))
            boundary_->end_async();
          else {
            DGPP_CUDA_OK(cudaStreamSynchronize(s));
            boundary_->reduce(part, count, hidden);
          }
          wide_transition(w.residual, update, extra, write, keep, n, s, a, b, hidden, first, count, next);
          first += count;
        }
      } else {
        wide_transition(w.residual, update, extra, write, keep, n, s, a, b, hidden, 0, n, next);
      }
    } else {
      wide_write(w.residual, update, extra, write, keep, n, s, extra && columns.gather_output(), hidden, cfg_.ranks);
      read(i + 1);
    }
    if (run.capture_layers) {
      auto& snapshot = out.layer_states.emplace_back(size_t(n) * hidden * 3);
      DGPP_CUDA_OK(cudaMemcpyAsync(snapshot.data(), w.residual, 3 * row_bytes, cudaMemcpyDeviceToHost, s));
    }
  }
  store_run_draft_hidden(run, input, h_);
  const bool packed = project_head_rows(run, [&](int from, int to, int count) {
    gemm.matmul(h_ + from * hidden, globals["output.weight"], logits_ + size_t(to) * lm_vocab_count_,
                count, lm_vocab_count_, hidden, DType::BF16, GemmOut::F32, hidden, w.gemm, gemm_bytes, s);
  });
  if (run.capture) impl_->reads.join(s);
  else if (boundary_) boundary_->settle();
  return finish_run(run, std::move(out), packed);
}

const B* Model::draft_hidden_rows() const { return impl_->w.residual; }

void Model::mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int n, bool decode,
                         bool capture, int head_rows, int batch_requests, int hidden_row) {
  if (!mtp_ || n <= 0 || n > max_tokens_ || head_rows < 0 || head_rows > n || head_rows > logits_capacity_rows_)
    throw std::invalid_argument("NemoChonk: invalid MTP walk");
  const auto& w = impl_->w;
  const int hidden = cfg_.hidden, sparse_heads = cfg_.sparse_heads;
  const auto& r = impl_->weights[cfg_.draft];
  const auto& globals = impl_->weights[cfg_.layers];
  const auto s = stream_;
  impl_->gemm.set_decode_rows(decode ? max_decode_rows_ : std::min(max_decode_rows_, projection_rows));
  if (!decode) stage_prefill_meta(req, first_pos, n);
  Batch b{decode ? d_req_ids_ : d_prefill_req_, decode ? d_step_pos_ : d_prefill_pos_, nullptr, 0, n, 0};
  const auto matmul = [&](const B* x, const B* weight, auto* out, int cols, int width = 0,
                          cudaStream_t stream = nullptr) {
    if (!width) width = hidden;
    constexpr auto type = std::is_same_v<decltype(out), float*> ? GemmOut::F32 : GemmOut::BF16;
    impl_->project(x, weight, out, n, cols, width, type, stream ? stream : s);
  };
  const auto stage = [&](int width) {
    if (!boundary_) return w.y;
    auto* buffer = boundary_->stage(n, width);
    if (!buffer && capture) throw std::runtime_error("NemoChonk: draft fold exceeds staging capacity");
    return buffer ? buffer : w.y;
  };
  const auto fold = [&](B* buffer, int width) {
    if (!boundary_) return;
    if (!capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(s));
    boundary_->reduce(buffer, n, width);
  };

  // The input to the row-parallel projection is [norm(embedding),
  // norm(previous hidden)]. TP1 needs both, TP2 takes one per rank,
  // TP3 splits the previous hidden across two ranks and TP4 splits both.
  const auto [begin, fusion_width] = cfg_.fusion_slice(rank_);
  if (begin < hidden) {
    embed_gather_bf16(globals["tok_embeddings.weight"], tokens, w.x, n, hidden, s);
    if (!decode) apply_images(w.x, first_pos + 1, n);
    add_rmsnorm_bf16_one(w.x, nullptr, r["mtp_norm_e.weight"], w.a, n, hidden, 1e-5f, s);
  }
  if (begin + fusion_width > hidden) {
    if (decode) gather_draft_hidden(b.ids, b.pos, w.x, n);
    const auto* source = decode ? w.x : prefill_hidden_span(h_, hidden, hidden_row, n);
    normalize(source, r["mtp_norm_h.weight"], nullptr, cfg_.ranks == 1 ? w.extra : w.a, n, hidden, s);
  }
  B* fused = stage(hidden);
  if (cfg_.ranks == 1) {
    quantize_draft_inputs(w.a, w.extra, w.mx.codes, w.mx.scales, n, s);
    w.mx.project(r["mtp_linear.weight"], fused, n, hidden, fusion_width, s);
  } else if (cfg_.nano) {
    w.mx.linear(w.a + begin % hidden, r["mtp_linear.weight"], fused, n, hidden, fusion_width, s, hidden);
  } else {
    impl_->gemm.matmul(w.a + begin % hidden, r["mtp_linear.weight"], fused, n, hidden, fusion_width,
                       DType::BF16, GemmOut::BF16, hidden, w.gemm, gemm_bytes, s);
  }
  fold(fused, hidden);
  // The draft is single-stream. Keep its residual separate from the
  // normalized result that the next autoregressive proposal will read.
  copy_rows_bf16(w.shortcut, fused, n, hidden, s);
  normalize(w.shortcut, r["attention_norm.weight"], nullptr, w.x, n, hidden, s);
  // A prefill has the target's hidden at every position. Only the draft
  // layer's K/V and index survive, so stop immediately after the append.
  const int groups = std::max(1, batch_requests);
  const bool compact = capture && decode && !decode_tail_mirrors_ && head_rows == n && groups < n && n % groups == 0;
  sparse(r, w, b, pool_.view(cfg_.sparse_layers), impl_->gemm, matmul, decode || first_pos + n > nemo::topk,
         !head_rows, RowRun{.T = n, .pos0 = first_pos, .decode = decode}, s, compact ? groups : 0);
  // A host pick can follow the cache fill immediately. Synchronizing the
  // CUDA stream alone does not retire the fusion fold on the bus worker.
  if (!head_rows) {
    if (!capture && boundary_) boundary_->settle();
    return;
  }
  const int stride = compact ? n / groups : 1;
  B* residual = w.shortcut;
  B* normalized = w.residual;
  float* logits = logits_;
  if (compact) {
    residual = w.residual;
    normalized = w.shortcut;
    // The completed split attention scratch also holds compact logits.
    logits = w.c;
    n = head_rows = groups;
    b = {nullptr, w.draft_pos, nullptr, 0, groups, 0};
  }
  B* attention = stage(hidden);
  if (cfg_.nano) w.mx.linear(w.attn, r["attention.wo.weight"], attention, n, hidden, sparse_heads * 256, s);
  else matmul(w.attn, r["attention.wo.weight"], attention, hidden, sparse_heads * 256);
  fold(attention, hidden);
  // Save the shortcut before the in-place attention residual update.
  if (cfg_.nano) normalize(residual, r["shortcut_moe_pre_norm.weight"], nullptr, w.extra, n, hidden, s);
  add_rmsnorm_bf16_one(residual, attention, r["ffn_norm.weight"], w.x, n, hidden, 1e-5f, s);
  const Columns columns(boundary_, rank_, n, capture, cfg_);
  B* shared = ffn(r, *impl_, b, cfg_.nano ? w.extra : w.x, matmul, stage, fold, s, columns);
  if (columns.gather_output()) add_columns(w.a, shared, w.extra, n, s, hidden, cfg_.ranks);
  else glm_residual_add_bf16(w.extra, shared, int64_t(n) * hidden, s);
  add_rmsnorm_bf16_one(residual, w.extra, r["mtp_norm.weight"], normalized, n, hidden, 1e-5f, s);
  const B* source = normalized + (n - head_rows) * hidden;
  if (!decode || !impl_->draft_head.enabled() ||
      !impl_->draft_head.logits(impl_->head(lm_vocab_count_), source, hidden, head_rows, logits, lm_vocab_count_, s))
    impl_->gemm.matmul(source, globals["output.weight"], logits, head_rows, lm_vocab_count_, hidden,
                       DType::BF16, GemmOut::F32, hidden, w.gemm, gemm_bytes, s);
  if (capture) impl_->reads.join(s);
  else if (boundary_) boundary_->settle();
  if (compact) scatter_draft_outputs(d_step_pos_, normalized, logits, w.residual, logits_, groups, stride, s, hidden, lm_vocab_count_);
  if (decode && (!capture || decode_tail_mirrors_) && head_rows <= max_decode_rows_)
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_, size_t(head_rows) * lm_vocab_count_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, s));
}
}  // namespace dgpp::nemo
