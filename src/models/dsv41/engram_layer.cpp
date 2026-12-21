#include "models/dsv41/engram_layer.hpp"
#include "kernels/spec_step.hpp"

#include <cstring>

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/act_quant.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/scale_gemm.hpp"

namespace dgpp {

struct Dsv41EngramLayer::StageArgs {
  const Dsv41EngramTables* tables = nullptr;
  // The walk's staging publishes each table's rows as it finishes them
  // (2026-10-20): ready[l] takes the staging's count after table l, the
  // consumer kernel of that layer spins on it (spec_stage_wait) instead of
  // the whole staging's join — the first Engram layer no longer waits for
  // the second's rows. Each callback publishes only its own range.
  uint64_t* ready = nullptr;  // pinned [layers], null: the prestage's (joined by event)
  uint64_t* count = nullptr;  // host [layers]: stagings published per table
  const int32_t* ids = nullptr;
  uint8_t* dst = nullptr;
  size_t layer_bytes = 0;
  int n = 0, entries = 0;
  int first = 0, end = 0;
  bool prefetch = false;
  std::atomic<int> error{0};
  std::string what;
};

void Dsv41EngramLayer::stage_callback(void* user) {
  StageArgs* a = static_cast<StageArgs*>(user);
  try {
    if (a->prefetch) {
      a->tables->tables.front()->prefetch(a->ids, a->entries, a->tables->sel.data(),
                                           a->tables->rows_local(), a->n);
      return;
    }
    const int L = static_cast<int>(a->tables->tables.size());
    for (int l = a->first; l < a->end; ++l) {
      a->tables->tables[static_cast<size_t>(l)]->gather(a->ids + static_cast<size_t>(l) * a->entries,
                                                        static_cast<int64_t>(L) * a->entries, a->tables->sel.data(),
                                                        a->tables->rows_local(), a->n,
                                                        a->dst + static_cast<size_t>(l) * a->layer_bytes);
      if (a->ready != nullptr) {
        ++a->count[l];
        __atomic_store_n(a->ready + l, a->count[l], __ATOMIC_RELEASE);
      }
    }
  } catch (const std::exception& e) {
    a->what = e.what();
    a->error.store(1, std::memory_order_release);
    DGPP_LOG_ERROR("Dsv41EngramLayer: the Engram staging failed: {}", e.what());
  }
}

size_t Dsv41EngramLayer::staging_bytes(const Dsv41TextConfig& cfg, int world, int max_tokens, int max_requests) {
  const size_t L = cfg.engram_layer_ids.size();
  const size_t entries = static_cast<size_t>(cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  const size_t rows_local = static_cast<size_t>(cfg.engram_max_ngram_size - 1) * (cfg.engram_n_heads / world);
  const size_t row_bytes = static_cast<size_t>(cfg.engram_head_dim) + cfg.engram_head_dim / 32;
  // Both channels store only the requested rows. The speculative
  // input also carries an independent prefix per request.
  const size_t input = size_t(max_tokens) + size_t(max_requests) * (cfg.engram_max_ngram_size - 1);
  return 2 * size_t(max_tokens) * L * (entries * 4 + rows_local * row_bytes) + input * sizeof(int64_t);
}

namespace {
bool g_engram_prestage = true;
}
void Dsv41EngramLayer::set_prestage(bool on) { g_engram_prestage = on; }
bool Dsv41EngramLayer::prestage_enabled() { return g_engram_prestage; }
size_t Dsv41EngramLayer::device_bytes(const Dsv41TextConfig& cfg, int world, int max_tokens, int max_requests) {
  const size_t rows_local = static_cast<size_t>(cfg.engram_max_ngram_size - 1) * (cfg.engram_n_heads / world);
  const size_t workspace = cfg.full_exl3() ? exl3_gemm_ws_bytes_for((cfg.hc_mult + 1) * cfg.hidden_size,
                                                                   int(rows_local) * cfg.engram_head_dim) : 0;
  return workspace + static_cast<size_t>(max_tokens) * rows_local * cfg.engram_head_dim * 2 +
         static_cast<size_t>(max_tokens) * (cfg.hc_mult + 1) * cfg.hidden_size * 2 +
         static_cast<size_t>(cfg.vocab_size) * 4 + 4096 +
         (size_t(max_tokens) + size_t(max_requests) * (cfg.engram_max_ngram_size - 1)) * sizeof(int64_t);
}

Dsv41EngramLayer::Dsv41EngramLayer(const Dsv41TextConfig& cfg, const Dsv41EngramTables& tables,
                                   const Dsv41EngramSidecar& sidecar, int max_tokens, int max_requests,
                                   std::span<uint16_t> kv_storage)
    : cfg_(cfg), tables_(tables), max_tokens_(max_tokens) {
  layers_ = static_cast<int>(cfg.engram_layer_ids.size());
  if (layers_ <= 0 || static_cast<int>(tables.tables.size()) != layers_)
    throw std::invalid_argument("Dsv41EngramLayer: the tables must cover every Engram layer");
  if (max_tokens <= 0 || max_requests <= 0) throw std::invalid_argument("Dsv41EngramLayer: shape");
  if (tables.head_dim != cfg.engram_head_dim || tables.heads != cfg.engram_n_heads ||
      tables.ngrams != cfg.engram_max_ngram_size - 1)
    throw std::invalid_argument("Dsv41EngramLayer: the tables' geometry disagrees with the config");
  entries_ = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  // The hash constants.
  const size_t L = static_cast<size_t>(layers_);
  if (sidecar.token_map.size() != static_cast<size_t>(cfg.vocab_size) ||
      sidecar.multipliers.size() != L * cfg.engram_max_ngram_size ||
      sidecar.primes.size() != L * entries_ || sidecar.offsets.size() != L * entries_)
    throw std::invalid_argument("Dsv41EngramLayer: the sidecar's shape disagrees with the config");
  const size_t elements = static_cast<size_t>(max_tokens) * (cfg.hc_mult + 1) * cfg.hidden_size;
  if (!kv_storage.empty() &&
      (kv_storage.size() < elements || reinterpret_cast<uintptr_t>(kv_storage.data()) % 16))
    throw std::invalid_argument("Dsv41EngramLayer: invalid KV storage");
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_token_map_), sidecar.token_map.size() * 4));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_mult_), sidecar.multipliers.size() * 8));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_primes_), sidecar.primes.size() * 8));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_offsets_), sidecar.offsets.size() * 8));
  DGPP_CUDA_OK(cudaMemcpy(d_token_map_, sidecar.token_map.data(), sidecar.token_map.size() * 4, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(d_mult_, sidecar.multipliers.data(), sidecar.multipliers.size() * 8, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(d_primes_, sidecar.primes.data(), sidecar.primes.size() * 8, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(d_offsets_, sidecar.offsets.data(), sidecar.offsets.size() * 8, cudaMemcpyHostToDevice));
  hash_.token_map = d_token_map_;
  hash_.multipliers = d_mult_;
  hash_.primes = d_primes_;
  hash_.offsets = d_offsets_;
  hash_.pad_class = sidecar.pad_class;
  hash_.layers = layers_;
  hash_.max_ngram = cfg.engram_max_ngram_size;
  hash_.heads = cfg.engram_n_heads;
  hash_.vocab = cfg.vocab_size;
  // The pinned ids (device-mapped: the hash kernel writes them, the host
  // callback reads them) and the staged rows.
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), static_cast<size_t>(max_tokens) * L * entries_ * 4,
                             cudaHostAllocMapped));
  staged_layer_bytes_ = static_cast<size_t>(max_tokens) * tables.rows_local() * tables.tables[0]->row_bytes();
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&staged_), L * staged_layer_bytes_, cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&e_), static_cast<size_t>(max_tokens) * width_local() * 2));
  if (cfg.full_exl3()) {
    exl3_ws_bytes_ = exl3_gemm_ws_bytes_for((cfg.hc_mult + 1) * cfg.hidden_size, width_local());
    DGPP_CUDA_OK(cudaMalloc(&exl3_ws_, exl3_ws_bytes_));
    DGPP_CUDA_OK(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_));  // the GEMV's arrival counters start at zero
  }
  if (kv_storage.empty()) {
    DGPP_CUDA_OK(cudaMalloc(&kv_, elements * sizeof(uint16_t)));
    owns_kv_ = true;
  } else {
    kv_ = kv_storage.data();
  }
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
  // The decode walk's staging gathers one table per host callback, each
  // with its own join (2026-10-20): the first Engram layer's consumer waited
  // for every table's rows — on the fabric the gather's page faults put
  // 200-1200 us on one rank at 12 % of the Engram collectives. Two eager
  // slots per table; a capture takes fresh arguments.
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_ready_), static_cast<size_t>(layers_) * 8, cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_late_), static_cast<size_t>(layers_) * 4, cudaHostAllocMapped));
  for (int l = 0; l < layers_; ++l) { h_ready_[l] = 0; h_late_[l] = 0; }
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_ready_), static_cast<size_t>(layers_) * 8));
  DGPP_CUDA_OK(cudaMemset(d_ready_, 0, static_cast<size_t>(layers_) * 8));
  ready_count_.assign(static_cast<size_t>(layers_), 0);
  stage_args_.push_back(std::make_unique<StageArgs>());
  stage_args_.push_back(std::make_unique<StageArgs>());
  // The prestage channel.
  max_pre_spans_ = max_requests;
  const size_t pre_rows = static_cast<size_t>(max_tokens) + size_t(max_requests) * (cfg_.engram_max_ngram_size - 1);
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_pre_tokens_), pre_rows * 8, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_pre_tokens_), pre_rows * 8));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&pre_ids_), size_t(max_tokens) * L * entries_ * 4, cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&pre_staged_), L * staged_layer_bytes_, cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&pre_fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&pre_join_, cudaEventDisableTiming));
  pre_args_ = std::make_unique<StageArgs>();
}

Dsv41EngramLayer::~Dsv41EngramLayer() {
  cudaFree(exl3_ws_);
  if (side_) cudaStreamSynchronize(side_);
  if (fork_) cudaEventDestroy(fork_);
  if (join_) cudaEventDestroy(join_);
  if (h_ready_) cudaFreeHost(h_ready_);
  if (h_late_) cudaFreeHost(h_late_);
  if (d_ready_) cudaFree(d_ready_);
  if (pre_fork_) cudaEventDestroy(pre_fork_);
  if (pre_join_) cudaEventDestroy(pre_join_);
  if (side_) cudaStreamDestroy(side_);
  cudaFreeHost(h_ids_);
  cudaFreeHost(staged_);
  cudaFreeHost(h_pre_tokens_);
  cudaFreeHost(pre_ids_);
  cudaFreeHost(pre_staged_);
  cudaFree(d_pre_tokens_);
  cudaFree(e_);
  if (owns_kv_) cudaFree(kv_);
  cudaFree(d_token_map_);
  cudaFree(d_mult_);
  cudaFree(d_primes_);
  cudaFree(d_offsets_);
}

cudaEvent_t Dsv41EngramLayer::prefetch_next(const int64_t* tokens, int groups, int block, const int32_t* req_ids,
                                            const int32_t* ctx, cudaStream_t stream) {
  if (groups <= 0 || block <= 0 || groups > max_tokens_ / block)
    throw std::invalid_argument("Dsv41EngramLayer: invalid draft shape");
  // The verify walk has joined the gather for its last table. Reuse
  // its pinned ids and side stream. Only the first table is urgent.
  int32_t* d_ids = nullptr;
  DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ids), h_ids_, 0));
  dsv41_engram_hash_pending(tokens, groups, block, req_ids, ctx, hash_, d_ids, stream);
  auto* a = stage_args_.emplace_back(std::make_unique<StageArgs>()).get();
  a->tables = &tables_;
  a->ids = h_ids_;
  a->n = groups;
  a->entries = entries_;
  a->prefetch = true;
  DGPP_CUDA_OK(cudaEventRecord(fork_, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(side_, fork_, 0));
  DGPP_CUDA_OK(cudaLaunchHostFunc(side_, &Dsv41EngramLayer::stage_callback, a));
  DGPP_CUDA_OK(cudaEventRecord(join_, side_));
  return join_;
}

void Dsv41EngramLayer::check_staged() const {
  for (const auto& a : stage_args_)
    if (a->error.load(std::memory_order_acquire))
      throw std::runtime_error("Dsv41EngramLayer: an Engram staging failed on the host: " + a->what);
  if (pre_args_ && pre_args_->error.load(std::memory_order_acquire))
    throw std::runtime_error("Dsv41EngramLayer: an Engram prestage failed on the host: " + pre_args_->what);
}

void Dsv41EngramLayer::stage(const int64_t* tokens, int rows, const int32_t* req_ids, const int64_t* pos,
                             const int32_t* req_spans, int num_requests, const int32_t* ctx, cudaStream_t stream,
                             const int64_t* host_ids, int64_t pos0, int req, bool defer_tail,
                             std::span<const Dsv41EngramChunk> group, const uint8_t* image_mask) {
  image_mask_ = image_mask;
  if (rows <= 0) return;
  if (rows > max_tokens_) throw std::invalid_argument("Dsv41EngramLayer: rows exceed max_tokens");
  if (tail_pending_) throw std::logic_error("Dsv41EngramLayer: missing stage_tail()");
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  DGPP_CUDA_OK(cudaStreamIsCapturing(stream, &cs));
  const bool capture = cs != cudaStreamCaptureStatusNone;
  if (defer_tail && (!capture || layers_ < 2 || host_ids))
    throw std::invalid_argument("Dsv41EngramLayer: deferred gather requires a multi-table decode graph");
  // A new staging may follow a consumed or an abandoned one: the side
  // stream serializes the host gathers, so the pinned buffers are free
  // once the previous callback has run, which the fork below waits for.
  check_staged();
  use_pre_ = false;
  if (pre_pending_) {
    pre_pending_ = false;
    const Dsv41EngramChunk one{host_ids, rows, pos0, req, nullptr};
    if (host_ids && group.empty()) group = {&one, 1};
    if (!image_mask && matches_prestage(group, rows)) {
      use_pre_ = true;
      staged_rows_ = rows;
      ++pre_claims_;
      return;
    }
  }
  int32_t* d_ids = nullptr;
  DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ids), h_ids_, 0));
  auto hash = hash_;
  hash.image_mask = image_mask;
  dsv41_engram_hash_ids_rows(tokens, rows, req_ids, pos, req_spans, num_requests, ctx, hash, d_ids, stream);
  staged_rows_ = rows;
  tail_pending_ = defer_tail;
  enqueue_gather(0, defer_tail ? 1 : layers_, capture, stream);
}

void Dsv41EngramLayer::stage_tail(cudaStream_t stream) {
  if (!tail_pending_) throw std::logic_error("Dsv41EngramLayer: no deferred gather");
  // Both callbacks read the same pinned hash results. The side stream
  // orders them, and the last embed joins the second callback.
  enqueue_gather(1, layers_, true, stream);
  tail_pending_ = false;
}

void Dsv41EngramLayer::enqueue_gather(int first, int end, bool capture, cudaStream_t stream) {
  StageArgs* a = nullptr;
  if (capture) {
    stage_args_.push_back(std::make_unique<StageArgs>());
    a = stage_args_.back().get();
  } else {
    a = stage_args_[static_cast<size_t>(eager_slot_)].get();
    eager_slot_ ^= 1;
  }
  a->tables = &tables_;
  a->ids = h_ids_;
  a->dst = staged_;
  a->layer_bytes = staged_layer_bytes_;
  a->n = staged_rows_;
  a->first = first;
  a->end = end;
  a->entries = entries_;
  a->ready = h_ready_;
  a->count = ready_count_.data();
  DGPP_CUDA_OK(cudaEventRecord(fork_, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(side_, fork_, 0));
  DGPP_CUDA_OK(cudaLaunchHostFunc(side_, &Dsv41EngramLayer::stage_callback, a));
  DGPP_CUDA_OK(cudaEventRecord(join_, side_));
}

void Dsv41EngramLayer::prestage(const int64_t* host_ids, int rows, int64_t pos0, int req, const int64_t* prefix,
                                int n_prefix, cudaStream_t stream) {
  if (n_prefix != cfg_.engram_max_ngram_size - 1) return;
  const Dsv41EngramChunk chunk{host_ids, rows, pos0, req, prefix};
  prestage({&chunk, 1}, stream);
}

bool Dsv41EngramLayer::matches_prestage(std::span<const Dsv41EngramChunk> chunks, int rows) const {
  if (chunks.empty() || chunks.size() != pre_key_.size()) return false;
  const int prefix = cfg_.engram_max_ngram_size - 1;
  const auto* stored = h_pre_tokens_;
  for (size_t i = 0; i < chunks.size(); ++i) {
    const auto& now = chunks[i];
    const auto& key = pre_key_[i];
    if (now.req != key.req || now.pos0 != key.pos0 || now.rows != key.rows || now.ids != key.ids ||
        (chunks.size() > 1 && !now.prefix))
      return false;
    if (now.prefix && std::memcmp(now.prefix, stored, prefix * sizeof(int64_t))) return false;
    stored += prefix;
    if (std::memcmp(now.ids, stored, now.rows * sizeof(int64_t))) return false;
    stored += now.rows;
    rows -= now.rows;
  }
  return rows == 0;
}

void Dsv41EngramLayer::prestage(std::span<const Dsv41EngramChunk> chunks, cudaStream_t stream) {
  if (!prestage_enabled() || chunks.empty() || chunks.size() > size_t(max_pre_spans_)) return;
  const int n_prefix = cfg_.engram_max_ngram_size - 1;
  int rows = 0;
  for (const auto& c : chunks) {
    if (!c.ids || !c.prefix || c.req < 0 || c.rows <= 0 || c.rows > max_tokens_ - rows) return;
    rows += c.rows;
  }
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  DGPP_CUDA_OK(cudaStreamIsCapturing(stream, &cs));
  if (cs != cudaStreamCaptureStatusNone) return;  // the decode graphs stage on the main channel only
  check_staged();
  // The previous prestage, claimed or dropped: its gather ran or runs to
  // completion on the side stream; the hash below (and the host copies it
  // reads) wait for it before reusing the channel's buffers.
  pre_pending_ = false;
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream, pre_join_, 0));
  size_t offset = 0;
  for (const auto& c : chunks) {
    std::memcpy(h_pre_tokens_ + offset, c.prefix, n_prefix * sizeof(int64_t));
    offset += n_prefix;
    std::memcpy(h_pre_tokens_ + offset, c.ids, c.rows * sizeof(int64_t));
    offset += c.rows;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d_pre_tokens_, h_pre_tokens_, offset * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  int32_t* d_ids = nullptr;
  DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ids), pre_ids_, 0));
  offset = 0;
  for (const auto& c : chunks) {
    dsv41_engram_hash_prefixed(d_pre_tokens_ + offset, c.rows, hash_, d_ids, stream);
    offset += n_prefix + c.rows;
    d_ids += size_t(c.rows) * layers_ * entries_;
  }
  StageArgs* a = pre_args_.get();
  a->end = layers_;
  a->ready = nullptr;  // the prestage's channel joins by event
  a->tables = &tables_;
  a->ids = pre_ids_;
  a->dst = pre_staged_;
  a->layer_bytes = staged_layer_bytes_;
  a->n = rows;
  a->entries = entries_;
  DGPP_CUDA_OK(cudaEventRecord(pre_fork_, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(side_, pre_fork_, 0));
  DGPP_CUDA_OK(cudaLaunchHostFunc(side_, &Dsv41EngramLayer::stage_callback, a));
  DGPP_CUDA_OK(cudaEventRecord(pre_join_, side_));
  pre_key_.assign(chunks.begin(), chunks.end());
  pre_pending_ = true;
  ++pre_publishes_;
}

void Dsv41EngramLayer::context_rows(const int64_t* tokens, int rows, const int32_t* req_ids, const int64_t* pos,
                                    const int32_t* req_spans, int num_requests, int32_t* ctx, int32_t* ctx_rows,
                                    cudaStream_t stream) {
  dsv41_engram_context_rows(tokens, rows, req_ids, pos, req_spans, num_requests, d_token_map_, cfg_.engram_max_ngram_size,
                            ctx, ctx_rows, stream, image_mask_);
}

void Dsv41EngramLayer::embed(int table_index, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  if (table_index < 0 || table_index >= layers_) throw std::invalid_argument("Dsv41EngramLayer: table index");
  if (staged_rows_ != rows) throw std::logic_error("Dsv41EngramLayer: embed() without a matching stage()");
  if (tail_pending_ && table_index > 0) throw std::logic_error("Dsv41EngramLayer: embed() before stage_tail()");
  if (use_pre_) {
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, pre_join_, 0));
  } else if (table_index + 1 < layers_) {
    // An earlier table's rows: the wait kernel bumps the device's count of
    // stagings consumed for the table and spins until the host published
    // that many (the gather's own pace; 30 s is a failure).
    spec_stage_wait(h_ready_ + table_index, d_ready_ + table_index, h_late_ + table_index, 30'000'000'000ll, stream);
  } else {
    // The last table's consumer joins the staging's side stream (its
    // gather is the callback's last work; a capture needs the fork joined).
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, join_, 0));
  }
  uint8_t* d_staged = nullptr;
  DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_staged), use_pre_ ? pre_staged_ : staged_, 0));
  dsv41_engram_gather_staged_bf16(d_staged + static_cast<size_t>(table_index) * staged_layer_bytes_, rows,
                                  tables_.rows_local(), cfg_.engram_head_dim, e_, stream);
}

void Dsv41EngramLayer::project(const Dsv41EngramLayerWeights& w, int rows, uint16_t* kv_dst, cudaStream_t stream,
                               bool prefill_tile, int r0, bool act_qdq) {
  if (rows <= 0) return;
  const int K = width_local();
  const int N = (cfg_.hc_mult + 1) * cfg_.hidden_size;
  const bool exl3 = w.wkv_x.tiles != nullptr;
  if (exl3 ? (w.wkv_x.rows != N || w.wkv_x.cols != K) : (w.wkv.payload == nullptr || w.wkv.rows != N || w.wkv.cols != K))
    throw std::invalid_argument("Dsv41EngramLayer: wkv geometry disagrees with the rank's rows");
  if (r0 < 0 || r0 + rows > max_tokens_) throw std::invalid_argument("Dsv41EngramLayer: projection rows out of range");
  uint16_t* dst = (kv_dst ? kv_dst : kv_) + static_cast<size_t>(r0) * N;
  if (exl3) {
    if (exl3_ws_ == nullptr) throw std::logic_error("Dsv41EngramLayer: an EXL3 wkv on a layer built without its workspace");
    launch_exl3_gemm_bf16(e_ + static_cast<size_t>(r0) * K, static_cast<size_t>(K), w.wkv_x, dst, rows, N, K, 0, stream,
                          exl3_ws_, exl3_ws_bytes_);
    return;
  }
  if (act_qdq)
    launch_act_qdq_fp8_block(e_ + static_cast<size_t>(r0) * K, static_cast<size_t>(K), e_ + static_cast<size_t>(r0) * K,
                             static_cast<size_t>(K), rows, K, stream);
  launch_scale_gemm_grid_bf16(e_ + static_cast<size_t>(r0) * K, static_cast<size_t>(K), w.wkv.payload, w.wkv.scales, dst,
                              rows, N, K, stream, 0, 5, 5, dense_mma_, nullptr, 0, prefill_tile);
}

void Dsv41EngramLayer::project_plane(const Dsv41EngramLayerWeights& w, int rows, int plane, cudaStream_t stream,
                                     bool act_qdq) {
  const int H = cfg_.hidden_size, K = width_local();
  if (rows <= 0 || rows > max_tokens_ || plane < 0 || plane > cfg_.hc_mult || H % 32 || K % 32 ||
      !w.wkv.payload || !w.wkv.scales || w.wkv.rows != (cfg_.hc_mult + 1) * H || w.wkv.cols != K)
    throw std::invalid_argument("Dsv41EngramLayer: invalid wkv plane");
  if (act_qdq && !plane) launch_act_qdq_fp8_block(e_, K, e_, K, rows, K, stream);
  // The weights are row major with one scale per 32 x 32 block.
  const size_t first = static_cast<size_t>(plane) * H;
  launch_scale_gemm_grid_bf16(e_, K, w.wkv.payload + first * K, w.wkv.scales + (first / 32) * (K / 32),
                              kv_ + first * rows, rows, H, K, stream, 0, 5, 5, dense_mma_, nullptr, 0, true);
}

void Dsv41EngramLayer::gate(const Dsv41EngramLayerWeights& w, uint16_t* x, const uint16_t* kv, int rows,
                            cudaStream_t stream, int plane_rows, int first) {
  if (rows <= 0) return;
  if (w.q_weight == nullptr || w.k_weight == nullptr) throw std::invalid_argument("Dsv41EngramLayer: null gate weights");
  dsv41_engram_gate_rows(x, kv, w.q_weight, w.k_weight, rows, cfg_.hc_mult, cfg_.hidden_size, cfg_.rms_norm_eps, stream,
                         plane_rows, image_mask_ ? image_mask_ + first : nullptr);
}

}  // namespace dgpp
