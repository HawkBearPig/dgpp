#include "models/ling/forward.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include "common/resident_image_dir.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/dsa.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/kernels.hpp"
#include "kernels/l2_prefetch.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_launch.hpp"
#include "models/kda_layer.hpp"
#include "models/ling/attention.hpp"
#include "models/ling/dspark.hpp"
#include "models/ling/dspark_kernels.hpp"
#include "models/ling/vision.hpp"
#include "models/moe_layer.hpp"

namespace dgpp::ling {
namespace {
constexpr int latent_width = latent_dim + rope_dim;
constexpr int cache_width = latent_width + head_dim / pool_size;
constexpr int tail_width = 2 * pool_size * head_dim;
constexpr int tile = 96, splits = 8;
constexpr size_t gemm_bytes = 64u << 20;

struct Free {
  void operator()(uint8_t* p) const { cudaFree(p); }
};
using Storage = std::unique_ptr<uint8_t, Free>;
Storage allocate(size_t bytes) {
  uint8_t* p;
  DGPP_CUDA_OK(cudaMalloc(&p, bytes));
  return Storage(p);
}

// These projections benefit from streaming a lossless companion at
// decode widths. The smaller shared experts stay on their raw matrices.
// Use the same list for planning, packing and registering the GEMM views.
template <class F>
void decode_matrices(const Config& c, int layer, F visit) {
  if (layer == c.layers()) {
    visit("lm_head.weight", c.vocab / c.world, c.hidden);
    return;
  }
  if (c.linear[layer]) {
    const auto kg = KdaGeometry::from_config(c.kda());
    // The loader places q, k, v, beta, decay and output gate consecutively.
    // Stream one packed matrix for small rows. Large prefill keeps its three
    // original BF16 views and their cuBLASLt plans.
    visit("attention.q_proj.weight", kg.in_proj_cols + 2 * kg.local_proj, c.hidden);
    visit("attention.o_proj.weight", c.hidden, kg.local_proj);
  } else {
    visit("attention.q_a_proj.weight", c.q_rank + latent_width, c.hidden);
    visit("attention.dense.weight", c.hidden, c.local_heads() * head_dim);
  }
  if (layer < c.first_moe)
    visit("mlp.gate_proj.weight", 2 * (c.dense / c.world), c.hidden);
}

struct Weights {
  Storage data;
  std::unordered_map<std::string, const B*> fields;
  std::vector<Fp4Matrix> experts;
  const B* operator[](const std::string& name) const { return fields.at(name); }
  const float* floats(const std::string& name) const {
    return reinterpret_cast<const float*>(fields.at(name));
  }
  KdaLayerWeights kda() const {
    return {fields.at("attention.q_proj.weight"),
            fields.at("attention.f_proj.weight"),
            fields.at("attention.g_proj.weight"),
            fields.at("attention.q_conv1d.weight"),
            floats("attention.A_log"),
            floats("attention.dt_bias"),
            fields.at("attention.o_norm.weight"),
            fields.at("attention.o_proj.weight")};
  }
  MoeWeights moe() const {
    MoeWeights m;
    m.router_gate = fields.at("mlp.gate.weight");
    m.router_bias = floats("mlp.gate.expert_bias");
    m.experts_fp4 = experts.data();
    m.weight_only_fp4 = true;
    return m;
  }

  void upload(int layer, const Layout& layout, const uint8_t* src, const Config& cfg) {
    data = allocate(layout.bytes);
    DGPP_CUDA_OK(cudaMemcpy(data.get(), src, layout.bytes, cudaMemcpyHostToDevice));
    const auto prefix = layer < cfg.layers() ? "model.layers." + std::to_string(layer) + "." : "";
    for (size_t i = 0; i < layout.tensors.size(); ++i) {
      const auto& b = layout.tensors[i];
      if (b.dtype == DType::U8) {
        // A projection occupies four consecutive bindings. input_scale
        // belongs to the serialized format, activations stay BF16.
        const auto& scale = layout.tensors.at(i + 1);
        const auto& global = layout.tensors.at(i + 2);
        const auto n = b.shape[0] / (b.split == Split::Rows ? cfg.world : 1);
        const auto k = b.shape[1] * 2 / (b.split == Split::Columns ? cfg.world : 1);
        experts.push_back({data.get() + b.offset, data.get() + scale.offset,
                           reinterpret_cast<const float*>(data.get() + global.offset), n, k});
        i += 3;
      } else {
        fields.emplace(b.name.substr(prefix.size()),
                       reinterpret_cast<const B*>(data.get() + b.offset));
      }
    }
  }
};

// A sizing pass and the real allocation share one layout. Each request
// owns all KDA states followed by its nine unfinished index pools.
struct Work {
  uint8_t* base;
  size_t bytes = 0;
  template <class T>
  T* take(size_t n) {
    auto* ptr = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
    bytes = (bytes + n * sizeof(T) + 255) & ~size_t(255);
    return ptr;
  }
  void* gemm;
  uint8_t *live, *saved;
  size_t state;
  uint8_t* slot(int i) const { return live + state * i; }
  uint8_t* snapshot(int i) const { return saved + state * i; }
  B *x, *y, *residual, *gate, *up, *act, *rope;
  B* row_rope;
  int64_t* row_ids;
  int4* offsets;
  B *qkv, *qc, *kv, *kr, *q, *iq, *ik, *ig, *iw, *g, *out, *absorbed;
  float *routed, *m, *l, *partial, *context;
  uint64_t* selector;
  int *selected, *counts, *skip_index;
  int max_pools;
  Work(uint8_t* src, const Config& c, size_t n, int64_t tokens, int slots, int decode) : base(src) {
    const int heads = c.local_heads(), h = c.hidden;
    const int dense = std::max(c.inner, c.dense) / c.world;
    const size_t t = std::min<size_t>(tile, n);
    max_pools = int(tokens / pool_size);
    state = Model::state_bytes(c);
    live = take<uint8_t>(slots * state);
    saved = take<uint8_t>(decode * state);
    gemm = take<uint8_t>(gemm_bytes);
    residual = take<B>(n * h);
    x = take<B>(n * h);
    y = take<B>(n * h);
    routed = take<float>(n * h);
    gate = take<B>(2 * n * dense);
    up = gate ? gate + n * dense : nullptr;
    act = take<B>(n * dense);
    rope = take<B>(tokens * rope_dim);
    row_rope = take<B>(n * rope_dim);
    row_ids = take<int64_t>(n);
    offsets = take<int4>(n);
    qkv = take<B>(n * (c.q_rank + latent_width));
    qc = take<B>(n * c.q_rank);
    kv = take<B>(n * latent_dim);
    kr = take<B>(n * rope_dim);
    q = take<B>(n * heads * query_dim);
    iq = take<B>(n * index_heads * head_dim);
    ik = take<B>(n * head_dim);
    ig = take<B>(n * head_dim);
    iw = take<B>(n * index_heads);
    g = take<B>(n * heads);
    out = take<B>(n * heads * head_dim);
    absorbed = take<B>(t * heads * latent_width);
    selector = take<uint64_t>(
        dsa_select_prefill_workspace_bytes(int(t), max_pools, c.topk / pool_size) / 8);
    selected = take<int>(t * (c.topk + pool_size - 1));
    counts = take<int>(t);
    skip_index = take<int>(1);
    m = take<float>(t * splits * heads);
    l = take<float>(t * splits * heads);
    partial = take<float>(t * splits * heads * latent_dim);
    context = take<float>(t * heads * latent_dim);
  }
};
}  // namespace

size_t Model::state_bytes(const Config& c) {
  return KdaGeometry::from_config(c.kda()).slot_bytes +
         size_t(c.sparse_layers()) * tail_width * sizeof(B);
}

size_t Model::block_bytes(const Config& c) {
  return size_t(c.sparse_layers()) * kv_block * cache_width * sizeof(B) + kv_block * sizeof(int4) +
         (c.dspark_dir.empty() ? 0 : dspark::Layers * kv_block * latent_width * sizeof(B));
}

void Pool::allocate(int slots, int64_t tokens, const Config& cfg) {
  sparse_ = cfg.sparse_layers();
  init(slots, kv_block, tokens / kv_block);
  draft_ = !cfg.dspark_dir.empty();
  const size_t temporary = draft_ ? dspark::Layers * kv_block * latent_width * sizeof(B) : 0;
  DGPP_CUDA_OK(cudaMalloc(&data_, Model::block_bytes(cfg) * total_blocks() + temporary));
}
B* Pool::latent(int layer) const {
  return data_ + token_slots() * cache_width * layer;
}
B* Pool::index(int layer) const {
  return latent(layer) + token_slots() * latent_width;
}
int4* Pool::coordinates() const {
  return reinterpret_cast<int4*>(latent(sparse_));
}
B* Pool::draft_latent(int layer) const {
  auto* first = reinterpret_cast<B*>(coordinates() + token_slots());
  return first + size_t(layer) * (token_slots() + kv_block) * latent_width;
}
std::vector<CachePlane> Pool::planes() const {
  std::vector<CachePlane> list;
  for (int i = 0; i < sparse_; ++i) {
    list.push_back({reinterpret_cast<uint8_t*>(latent(i)), kv_block * latent_width * sizeof(B)});
    list.push_back(
        {reinterpret_cast<uint8_t*>(index(i)), kv_block / pool_size * head_dim * sizeof(B)});
  }
  list.push_back({reinterpret_cast<uint8_t*>(coordinates()), kv_block * sizeof(int4)});
  if (draft_) {
    for (int i = 0; i < dspark::Layers; ++i)
      list.push_back({reinterpret_cast<uint8_t*>(draft_latent(i)), kv_block * latent_width * sizeof(B)});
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
  Storage storage;
  Work w;
  Arena arena;
  CublasLtGemm gemm;
  Bf12Companions packed;
  WeightPrefetcher prefetch;
  KdaGeometry kg;
  std::unique_ptr<KdaLayer> kda;
  std::unique_ptr<MoeLayer> moe;
  std::unique_ptr<Vision> vision;
  std::unique_ptr<dspark::Draft> draft;
  const std::vector<ImageInput>* images = nullptr;

  Impl(const Config& c, int rows, int64_t tokens, int slots, int decode)
      : weights(c.layers() + 1),
        storage(allocate(Work(nullptr, c, rows, tokens, slots, decode).bytes)),
        w(storage.get(), c, rows, tokens, slots, decode),
        kg(KdaGeometry::from_config(c.kda())) {
    // A larger speculative feed must not promote short prompts above
    // the MMA ceiling to the scalar GEMV, whose reduction tree differs
    // from the plain world's prefill. Keep the target lowering fixed.
    gemm.set_decode_rows(std::min(decode, 32));
    gemm.set_decode_mma(true, 1, 32);
    gemm.set_pinned_rows(Model::prefill_chunk_tokens());
    arena.init({.persistent_hot = KdaLayer::persistent_hot_bytes(c.kda(), rows)});
    std::vector<B> table(tokens * rope_dim);
    dsa_rope_table_host(theta, rope_dim, tokens, table.data());
    DGPP_CUDA_OK(
        cudaMemcpy(w.rope, table.data(), table.size() * sizeof(B), cudaMemcpyHostToDevice));
    // On a dense graph replay the unused index query skips its GEMM.
    // Give the in-place rotary pass a defined input even on first use.
    DGPP_CUDA_OK(cudaMemset(w.iq, 0, std::min(rows, 32) * index_heads * head_dim * sizeof(B)));
    dsa_prepare_kernel_smem();
  }
};

MemoryPlan Model::plan_memory(const Config& c, int rows, int64_t tokens, int slots, int decode,
                              bool serving) {
  decode = std::max({decode, slots, kDecodeRows});
  if (tokens < rows || tokens % kv_block || tokens / pool_size >= (int64_t{1} << 21) ||
      rows < decode || slots < 1 || decode > kDecodeRowsMax)
    throw std::invalid_argument("Ling: invalid pool or workspace geometry");
  MemoryPlan p;
  p.context_tokens = std::min<int64_t>(tokens, c.context);
  p.add("BF16 transformer and W4A16 NVFP4 experts", resident_bytes(c));
  if (Bf12Companions::packed_only())
    throw std::invalid_argument("Ling supports engine.bf16_weights=checkpoint or bf12+bf16");
  if (Bf12Companions::enabled()) {
    size_t bytes = 0, peak = 0;
    for (int i = 0; i <= c.layers(); ++i) {
      decode_matrices(c, i, [&](const char*, int n, int k) {
        bytes += Bf12Companions::planned_bytes(n, k);
        peak = std::max(peak, size_t(n) * k * 4);
      });
    }
    p.add("lossless decode copies", bytes, peak);
  }
  p.add("checkpoint staging", 0, std::max(staging_bytes(c), size_t(tokens) * rope_dim * sizeof(B)));
  p.add("CSA latent and index pages",
        block_bytes(c) * (tokens / kv_block) + Pool::table_bytes(slots, tokens / kv_block));
  p.add("KDA projection and recurrent scratch", KdaLayer::persistent_hot_bytes(c.kda(), rows));
  p.add("request states, verification snapshots and transformer scratch",
        Work(nullptr, c, rows, tokens, slots, decode).bytes);
  size_t dev = 0, pin = 0;
  dev = MoeLayer::scratch_bytes(c.moe(), rows, decode, c.layers() - c.first_moe, &pin);
  p.add("routed expert scratch and graph tables", dev, pin);
  session_core_plan_bytes(rows, slots, c.hidden, c.vocab / c.world, false, 0, &dev, &pin, decode,
                          serving);
  p.add("session core", dev, pin);
  if (!c.dspark_dir.empty()) dspark::plan(p, c, rows, slots, decode);
  return p;
}

Model::Model(const std::string& checkpoint, const Config& c, int rank, BoundaryReducer* reducer,
             int rows, int64_t tokens, int slots, int decode, bool serving)
    : cfg_(c) {
  (void)plan_memory(c, rows, tokens, slots, decode, serving);
  SessionParams sp;
  sp.max_tokens = rows;
  sp.max_cache_tokens = tokens;
  sp.max_requests = slots;
  sp.decode_rows = decode;
  sp.logits_rows = compact_logits_rows(serving, decode, slots);
  sp.rank = rank;
  sp.world = c.world;
  sp.boundary = reducer;
  sp.vocab_size = c.vocab;
  sp.hidden = c.hidden;
  sp.lm_vocab_count = c.vocab / c.world;
  sp.lm_vocab_begin = rank * sp.lm_vocab_count;
  sp.max_position_embeddings = c.context;
  sp.block_tokens = kv_block;
  sp.eos = c.eos;
  init_session(sp);
  if (reducer) reducer->bind_stream(stream_);
  pool_.allocate(slots, tokens, c);
  impl_ = std::make_unique<Impl>(c, rows, tokens, slots, max_decode_rows_);
  auto& impl = *impl_;
  double pack_seconds = 0.;
  load(checkpoint, c, rank, resident_image_dir(), [&](int i, const Layout& l, const uint8_t* src) {
    auto& r = impl.weights[i];
    r.upload(i, l, src, c);
    if (Bf12Companions::enabled()) {
      const auto start = std::chrono::steady_clock::now();
      decode_matrices(c, i, [&](const char* name, int n, int k) {
        impl.packed.pack(r[name], n, k, impl.gemm, stream_);
      });
      pack_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    if (i < c.layers() && c.linear[i] && !impl.kda)
      impl.kda = std::make_unique<KdaLayer>(impl.arena, impl.gemm, r.kda(), c.kda(), rows,
                                            impl.w.gemm, gemm_bytes, eps);
    if (i == c.first_moe)
      impl.moe = std::make_unique<MoeLayer>(r.moe(), c.moe(), rows, max_decode_rows_,
                                            c.layers() - c.first_moe);
  });
  if (Bf12Companions::enabled()) {
    impl.packed.finish(impl.gemm, 1);
    impl.packed.log_summary(rank, pack_seconds);
  }
  if (!c.dspark_dir.empty()) {
    DFlash2Host host;
    host.hidden = c.hidden;
    host.num_target_layers = c.layers();
    host.target_vocab = c.vocab;
    host.vocab_count = lm_vocab_count_;
    host.vocab_begin = lm_vocab_begin_;
    host.rank = rank;
    host.world = c.world;
    host.stream = stream_;
    host.max_requests = max_requests_;
    host.max_tokens = max_tokens_;
    host.max_decode_rows = max_decode_rows_;
    host.max_context = max_context();
    host.position_limit = c.context;
    host.session_pos = d_session_pos_;
    host.decode_tokens = d_tokens_;
    host.device_tables = pool_.device_tables();
    host.total_blocks = int(pool_.total_blocks());
    host.block_tokens = kv_block;
    host.ensure_request_blocks = [this](int req, int64_t pos, cudaStream_t st) {
      return pool_.ensure_request_blocks(req, pos, st);
    };
    host.session_position = [this](int req) { return session_position(req); };
    host.embed = impl.weights.back()["model.word_embeddings.weight"];
    host.gemm = &impl.gemm;
    host.gemm_ws = impl.w.gemm;
    host.gemm_ws_bytes = gemm_bytes;
    // Eight draft blocks have 40 queries. Keep their projections on
    // compute during graph capture (Lt may insert split-K memset nodes).
    host.gemm_rows = [this](int rows, bool) {
      if (rows > impl_->gemm.decode_mma_max_rows()) impl_->gemm.set_decode_mma(true, 1, rows);
    };
    host.boundary = [this] { return boundary_; };
    host.head = [this](const B* x, float* y, int n) {
      impl_->gemm.matmul(x, impl_->weights.back()["lm_head.weight"], y, n, lm_vocab_count_, cfg_.hidden,
                         DType::BF16, GemmOut::F32, cfg_.hidden, impl_->w.gemm, gemm_bytes, stream_);
    };
    impl.draft = std::make_unique<dspark::Draft>(c, pool_, impl.w.rope, std::move(host), df_);
  }
  if (c.vision) impl.vision = std::make_unique<Vision>(checkpoint, c.hidden, stream_);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
}

Model::~Model() = default;
bool Model::supports_images() const {
  return bool(impl_->vision);
}
ImageTokens Model::image_tokens() const {
  return Vision::tokens();
}

namespace {
struct Images {
  const std::vector<ImageInput>*& active;
  Images(const std::vector<ImageInput>*& active, const std::vector<ImageInput>* images)
      : active(active) {
    active = images;
  }
  ~Images() { active = nullptr; }
};

void check_images(const std::vector<int64_t>& ids, const std::vector<ImageInput>& images,
                  int64_t offset) {
  validate_image_inputs(images, offset + ids.size(), true);
  for (const auto& im : images) {
    if (im.grid != kQwenImageGrid || im.valid_width || im.valid_height || im.pixtral ||
        (im.is_video() && im.frames != 2))
      throw std::invalid_argument("Ling: unsupported image grid");
    for (int i = 0; i < im.tokens; ++i) {
      const auto p = im.offset + i - offset;
      if (p >= 0 && ids[p] != (im.is_video() ? Vision::video_pad : Vision::tokens().pad))
        throw std::invalid_argument("Ling: invalid image token span");
    }
  }
}
}  // namespace

Model::Outputs Model::session_prefill_images(int req, const std::vector<int64_t>& ids,
                                             const std::vector<ImageInput>& images,
                                             const std::vector<int64_t>& boundaries,
                                             SnapshotRequest* snap) {
  check_images(ids, images, 0);
  Images scope(impl_->images, &images);
  return Base::session_prefill(req, ids, boundaries, snap);
}
Model::Outputs Model::session_prefill_resume_images(int req, const std::vector<int64_t>& ids,
                                                    const std::vector<ImageInput>& images,
                                                    const std::vector<int64_t>& boundaries,
                                                    SnapshotRequest* snap) {
  check_req(req, "Ling image prefill");
  check_images(ids, images, session_pos_[req]);
  Images scope(impl_->images, &images);
  return Base::session_prefill_resume(req, ids, boundaries, snap);
}
Model::PrefillCursor Model::session_prefill_begin(int req, const std::vector<int64_t>& ids,
                                                  int64_t reserve, int64_t chunk,
                                                  const std::vector<int64_t>& boundaries,
                                                  SnapshotRequest* snap, int64_t attach,
                                                  const std::vector<ImageInput>* images) {
  if (images) check_images(ids, *images, 0);
  return {Base::session_prefill_begin(req, ids, reserve, chunk, boundaries, snap, attach), images};
}
bool Model::session_prefill_advance(PrefillCursor& cursor, int64_t chunk) {
  Images scope(impl_->images, cursor.images);
  return Base::session_prefill_advance(cursor, chunk);
}

void Model::graph_prepare() {
  for (int i = cfg_.first_moe; i < cfg_.layers(); ++i) {
    impl_->moe->rebind(impl_->weights[i].moe());
    impl_->moe->prepare_graph_table(i - cfg_.first_moe, stream_);
  }
}
void Model::reset_slot_state(int req) {
  pool_.release_request_blocks(req, stream_);
  DGPP_CUDA_OK(cudaMemsetAsync(impl_->w.slot(req), 0, impl_->w.state, stream_));
}
SpecSegments Model::spec_segments(int req, int row) const {
  const auto& w = impl_->w;
  SpecSegments segments;
  segments.seg[segments.count++] = {w.slot(req), w.snapshot(row), w.state, w.state, w.state};
  return segments;
}
void Model::write_state_snapshot(int req, uint8_t* dst, int row) {
  const auto& w = impl_->w;
  DGPP_CUDA_OK(cudaMemcpyAsync(dst, row < 0 ? w.slot(req) : w.snapshot(row), w.state,
                               cudaMemcpyDeviceToDevice, stream_));
}
void Model::read_state_snapshot(int req, const uint8_t* src) {
  const auto& w = impl_->w;
  DGPP_CUDA_OK(cudaMemcpyAsync(w.slot(req), src, w.state, cudaMemcpyDeviceToDevice, stream_));
}

Model::Outputs Model::forward(const std::vector<int64_t>& ids) {
  if (ids.empty() || ids.size() > size_t(max_tokens_) || ids.size() > size_t(max_context_))
    throw std::invalid_argument("Ling: invalid prompt length");
  for (auto id : ids)
    if (id < 0 || id >= cfg_.vocab) throw std::invalid_argument("Ling: invalid token ID");
  if (session_position(0)) throw std::logic_error("Ling: close slot 0 before forward");
  open_slot(0);
  if (!pool_.ensure_request_blocks(0, ids.size(), stream_))
    throw CachePoolExhausted("Ling: cache pool exhausted");
  auto out =
      run_rows({.ids = ids.data(), .T = int(ids.size()), .all_rows = true, .capture_layers = true});
  session_close(0);
  return out;
}

Model::Outputs Model::run_rows(const RowRun& run) {
  const auto input = begin_run(run);
  const auto& c = cfg_;
  auto& impl = *impl_;
  const auto& w = impl.w;
  const auto& kg = impl.kg;
  const int n = run.T, h = c.hidden, heads = c.local_heads();
  // The fixed-depth fallback may actually verify all 48 rows. Give
  // those target calls the same unsplit MMA order as a scalar step.
  // Wider verifies hide activation loads behind the previous MMA
  // window. The smaller widths favor two warps and ordinary loads.
  impl.gemm.set_bf12_mma_multi(run.decode && n > 16);
  const int mma_rows = run.decode ? std::max(32, n) : 32;
  if (impl.gemm.decode_mma_max_rows() != mma_rows)
    impl.gemm.set_decode_mma(true, 1, mma_rows);
  const auto s = stream_;
  const int snapshot_rows = run.decode ? (run.snapshots ? n : 0) : run.decode_rows();
  const IndexBatch batch{input.req_ids,
                         input.pos,
                         input.spans,
                         pool_.device_tables(),
                         int(pool_.total_blocks()),
                         n,
                         input.num_requests,
                         snapshot_rows,
                         pool_.coordinates()};
  const auto groups = [&](auto visit) {
    run.for_each_kernel_group([](int, int) { return false; }, visit);
  };
  const auto linear = [&](const B* x, const B* weight, B* dst, int cols, int width) {
    groups([&](int start, int rows, bool, int) {
      impl.gemm.matmul(x + start * width, weight, dst + start * cols, rows, cols, width,
                       DType::BF16, GemmOut::BF16, width, w.gemm, gemm_bytes, s);
    });
  };
  const auto stage = [&]() {
    auto* dst = boundary_ ? boundary_->stage(n, h) : nullptr;
    if (!dst && boundary_ && run.capture)
      throw std::runtime_error("Ling: graph fold exceeds staging capacity");
    return dst ? dst : w.y;
  };
  const auto reduce_norm = [&](B* partial, const B* norm, B* dst) {
    if (boundary_) {
      if (!run.capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(s));
      // The register norm reads only its immutable scale before the
      // graph dependency. Limit early launch to small decode grids.
      if (run.capture && h == 4096 && n <= 8)
        boundary_->reduce_with_preload(partial, n, h);
      else
        boundary_->reduce(partial, n, h);
    }
    if (h == 4096)
      glm_residual_add_rmsnorm_4096_bf16(w.residual, partial, norm, dst, n, eps, s);
    else
      glm_residual_add_rmsnorm_bf16(w.residual, partial, norm, dst, n, h, eps, s);
  };
  const auto& globals = impl.weights[c.layers()];
  embed_gather_bf16(globals["model.word_embeddings.weight"], input.tokens, w.residual, n, h, s);
  const int4* offsets = nullptr;
  if (impl.images && !impl.images->empty()) {
    if (!impl.vision || run.decode || run.num_spans)
      throw std::logic_error("Ling: images require the vision tower and a single prefill span");
    impl.vision->apply(w.residual, *impl.images, run.pos0, n, s);
    // Only the second and later tokens of a visual span repeat the prior
    // temporal coordinate. A chunk can begin or end inside the frame.
    std::vector<int4> map(n);
    for (const auto& im : *impl.images) {
      const int width = im.width / im.grid, height = im.height / im.grid;
      const auto first = std::max(im.offset, run.pos0);
      const auto end = std::min(im.offset + im.tokens, run.pos0 + n);
      for (int64_t p = first; p < end; ++p) {
        const int i = int(p - im.offset);
        map[p - run.pos0] = {int(i != 0), i / width - (height - 1) / 2, i % width - (width - 1) / 2,
                             0};
      }
    }
    for (int r = 1; r < n; ++r) map[r].x += map[r - 1].x;
    DGPP_CUDA_OK(
        cudaMemcpyAsync(w.offsets, map.data(), n * sizeof(int4), cudaMemcpyHostToDevice, s));
    DGPP_CUDA_OK(cudaStreamSynchronize(s));
    offsets = w.offsets;
  }
  int* skip_index = run.decode && n <= 32 ? w.skip_index : nullptr;
  place_positions(batch, offsets, w.rope, w.row_rope, w.row_ids, s, skip_index, c.topk);
  // A scalar prefill has a known end. Full groups and the unfinished
  // tail remain visible until the first pool beyond the top-k fills.
  const bool need_index = run.decode || run.num_spans ||
                          (run.pos0 + n) / pool_size > c.topk / pool_size;
  auto& pf = impl.prefetch;
  const bool prefetch = run.decode && boundary_ && pf.enabled();
  const auto& settings = l2_prefetch_settings();
  const size_t cap = settings.boundary_window_bytes ? settings.boundary_window_bytes
                                                    : pf.default_window_bytes();
  glm_rmsnorm_bf16(w.residual, impl.weights[0]["input_layernorm.weight"], w.x, n, h, eps, s);
  Outputs output;
  int recurrent = 0, sparse = 0;
  for (int i = 0; i < c.layers(); ++i) {
    const auto& r = impl.weights[i];
    auto* attention = stage();
    if (c.linear[i]) {
      impl.kda->rebind(r.kda());
      const size_t offset = recurrent++ * (kg.recurrent_bytes + kg.conv_slot_bytes);
      groups([&](int start, int rows, bool decode, int span) {
        const int req = decode ? 0 : run.num_spans ? run.span_reqs[span] : run.req;
        KdaLayerBatch kb;
        KdaSpeculativeSinks sinks;
        if (decode) {
          kb.rows = {input.req_ids, input.pos, input.spans,
                     run.decode ? input.num_requests : run.decode_spans};
          kb.recurrent_request_stride_elems = w.state / sizeof(float);
          kb.conv_request_stride_elems = w.state / sizeof(B);
          if (snapshot_rows) {
            sinks.recurrent = {reinterpret_cast<float*>(w.saved + offset),
                               kb.recurrent_request_stride_elems};
            sinks.conv = {w.saved + offset + kg.recurrent_bytes, kb.conv_request_stride_elems};
          }
        }
        auto* state = w.slot(req) + offset;
        impl.kda->enqueue(w.x + start * h, reinterpret_cast<float*>(state),
                          reinterpret_cast<B*>(state + kg.recurrent_bytes), kg.conv_state_width,
                          attention + start * h, rows, s, prefetch ? &pf : nullptr, sinks, kb);
      });
    } else {
      const int stride = c.q_rank + latent_width;
      linear(w.x, r["attention.q_a_proj.weight"], w.qkv, stride, h);
      dsa_fused_qkv_rmsnorm(w.qkv, w.qc, w.kv, c.q_rank, latent_dim, n,
                            r["attention.q_a_layernorm.weight"],
                            r["attention.kv_a_layernorm.weight"], eps, s, stride);
      linear(w.qc, r["attention.q_b_proj.weight"], w.q, heads * query_dim, c.q_rank);
      if (need_index) {
        const auto* weight = r["attention.indexer.wq_b.weight"];
        if (skip_index)
          launch_mma_gemv_bf16_bf16_gated(w.qc, c.q_rank, weight, w.iq, n, index_heads * head_dim,
                                          c.q_rank, 0, skip_index, s);
        else
          linear(w.qc, weight, w.iq, index_heads * head_dim, c.q_rank);
      }
      linear(w.x, r["attention.indexer.wk.weight"], w.ik, head_dim, h);
      linear(w.x, r["attention.indexer.wk_gate.weight"], w.ig, head_dim, h);
      if (need_index) linear(w.x, r["attention.indexer.weights_proj.weight"], w.iw, index_heads, h);
      linear(w.x, r["attention.g_proj.weight"], w.g, heads, h);
      const DsaRopeSegment segments[] = {
          {w.qkv + c.q_rank + latent_dim, w.kr, stride, 0, rope_dim, 0, 1},
          {w.q + head_dim, w.q + head_dim, heads * query_dim, query_dim, heads * query_dim,
           query_dim, heads},
          {w.iq, w.iq, index_heads * head_dim, head_dim, index_heads * head_dim, head_dim,
           index_heads}};
      dsa_rope_interleave_multi(segments, need_index ? 3 : 2, rope_dim, w.row_ids, w.row_rope, n, n, s);
      dsa_latent_append(w.kv, input.req_ids, input.pos, n, batch.table, batch.blocks, kv_block,
                        pool_.latent(sparse), latent_dim, s, LatentFormat::kBf16, nullptr, w.kr,
                        rope_dim);
      const size_t tail = kg.slot_bytes + sparse * tail_width * sizeof(B);
      update_index(batch, w.ik, w.ig, r["attention.indexer.wk_gate_ape"],
                   r["attention.indexer.k_norm.weight"], r["attention.indexer.k_norm.bias"], w.rope,
                   pool_.index(sparse), reinterpret_cast<B*>(w.live + tail),
                   reinterpret_cast<B*>(w.saved + tail), w.state / sizeof(B), s);

      const B* kv_b = r["attention.w_kc"];
      groups([&](int start, int count, bool decode, int span) {
        const int64_t pos = run.num_spans ? run.span_pos0[span] : run.pos0;
        for (int off = 0; off < count; off += tile) {
          const int j = start + off, rows = std::min(tile, count - off);
          auto part = batch;
          part.positions += j;
          part.requests += j;
          part.rows = rows;
          const int pools = decode ? w.max_pools : std::max(1, int((pos + off + rows) / pool_size));
          select_index(part, w.iq + j * index_heads * head_dim, w.iw + j * index_heads,
                       pool_.index(sparse), c.topk, pools, w.selector, w.selected, w.counts, s);
          dsa_absorb_q(w.q + j * heads * query_dim, kv_b, w.absorbed, rows, heads, head_dim,
                       head_dim, latent_dim, s, rope_dim, !decode);
          if (!dsa_attn_listed(w.absorbed, pool_.latent(sparse), part.requests, w.selected,
                               c.topk + pool_size - 1, w.counts, rows, splits, heads, latent_dim,
                               kv_block, batch.table, batch.blocks,
                               1.f / std::sqrt(float(query_dim)), w.m, w.l, w.partial, s,
                               LatentFormat::kBf16, nullptr, rope_dim))
            throw std::logic_error("Ling: unsupported MLA geometry");
          dsa_attn_combine(w.m, w.l, w.partial, rows, splits, heads, latent_dim, w.context, s);
          dsa_vout_gemm(w.context, kv_b, w.out + j * heads * head_dim, rows, heads, head_dim,
                        head_dim, latent_dim, s, !decode);
        }
      });
      gate_heads(w.out, w.g, n * heads, s);
      linear(w.out, r["attention.dense.weight"], attention, h, heads * head_dim);
      ++sparse;
    }
    const bool routed = i >= c.first_moe;
    const int inner = (routed ? c.inner : c.dense) / c.world;
    const std::string mlp = routed ? "mlp.shared_experts." : "mlp.";
    const B* gate = r[mlp + "gate_proj.weight"];
    if (prefetch) {
      // Stream only the first few MiB beside each TP fold. A larger
      // window competes with the consumer on the shared memory bus.
      pf.open_window(s, std::min(cap, size_t{5} << 20),
                     settings.ffn_rate.value_or(pf.boundary_rate()));
      const void* view;
      size_t bytes;
      impl.gemm.resident_view(gate, size_t(inner) * h * sizeof(B) * 2, n, &view, &bytes);
      pf.add_isolated(view, bytes);
    }
    reduce_norm(attention, r["post_attention_layernorm.weight"], w.x);

    auto* ffn = stage();
    // The resident gate and up matrices are consecutive. The unsplit
    // tensor-core path uses the same K order at double the output width.
    if (n <= 32 && r[mlp + "up_proj.weight"] == gate + size_t(inner) * h) {
      linear(w.x, gate, w.gate, 2 * inner, h);
      paired_swiglu(w.gate, w.act, n, inner, c.limits[i], s);
    } else {
      linear(w.x, gate, w.gate, inner, h);
      linear(w.x, r[mlp + "up_proj.weight"], w.up, inner, h);
      launch_moe_swiglu_clamp(w.gate, w.up, w.act, int64_t(n) * inner, c.limits[i], s);
    }
    linear(w.act, r[mlp + "down_proj.weight"], ffn, h, inner);
    if (routed) {
      impl.moe->rebind(r.moe());
      impl.moe->set_swiglu_limit(c.limits[i]);
      if (run.decode) {
        impl.moe->enqueue_decode_f32(w.x, w.routed, n, nullptr, s,
                                     run.capture ? i - c.first_moe : -1, false, input.pos);
        add_routed(ffn, impl.moe->decode_slot_down(), n, h, s, impl.moe->decode_weights(), input.pos);
      } else if (!run.decode_rows()) {
        impl.moe->enqueue_prefill_add_bf16(w.x, ffn, n, s, input.pos);
      } else {
        impl.moe->enqueue_prefill_f32(w.x, w.routed, n, nullptr, s, MoeExpertKernel::kMma,
                                      run.decode_rows(), input.pos);
        add_routed(ffn, w.routed, n, h, s);
      }
    }
    const bool last = i + 1 == c.layers();
    const auto& next = impl.weights[i + 1];
    if (prefetch && !last) {
      const bool linear_next = c.linear[i + 1];
      const B* weight = next[linear_next ? "attention.q_proj.weight" : "attention.q_a_proj.weight"];
      const int cols = linear_next ? kg.in_proj_cols + 2 * kg.local_proj : c.q_rank + latent_width;
      const void* view;
      size_t bytes;
      impl.gemm.resident_view(weight, size_t(cols) * h * sizeof(B), n, &view, &bytes);
      // Wider reductions can hide another two MiB of the next KDA
      // projection. At one row those reads would overlap its consumer.
      const size_t mib = linear_next && n >= 8 ? 8 : 6;
      pf.open_window(s, std::min(cap, mib << 20), pf.boundary_rate());
      pf.add_isolated(view, bytes);
    }
    reduce_norm(ffn, next[last ? "model.norm.weight" : "input_layernorm.weight"], last ? h_ : w.x);
    if (impl.draft) {
      const int tap = df_.tap(i);
      if (tap >= 0) df_.project_tap(tap, w.residual, n, run.capture);
    }
    if (run.capture_layers) {
      auto& hidden = output.layer_states.emplace_back(size_t(n) * h);
      DGPP_CUDA_OK(cudaMemcpyAsync(hidden.data(), w.residual, hidden.size() * sizeof(B),
                                   cudaMemcpyDeviceToHost, s));
    }
  }

  if (prefetch) pf.join(s);
  // Rejected positions are outside the committed end. Their replacement
  // rows overwrite all draft planes before the next proposal reads them.
  if (impl.draft) impl.draft->store(n, input.req_ids, input.pos);
  const bool packed = project_head_rows(run, [&](int from, int to, int count) {
    impl.gemm.matmul(h_ + from * h, globals["lm_head.weight"],
                     logits_ + size_t(to) * lm_vocab_count_, count, lm_vocab_count_, h, DType::BF16,
                     GemmOut::F32, h, w.gemm, gemm_bytes, s);
  });
  if (!run.capture && boundary_) boundary_->settle();
  return finish_run(run, std::move(output), packed);
}
}  // namespace dgpp::ling
