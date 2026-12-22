#include "kernels/gemm.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <mutex>
#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/bf12_gemv.hpp"
#include "kernels/bf16_gemv.hpp"
#include "kernels/gemv_batch.hpp"
#include "kernels/gemv_wide.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/mxfp8_gemm.hpp"

namespace dgpp {

namespace {
constexpr size_t kRecommendedWorkspace = 64ull << 20;

// Full plan identity: shapes, dtypes, and activation leading dimension. The
// old packed uint64 key had no room for the row stride, and a hash-fold risks
// silently aliasing two plans — determinism beats cleverness here.
struct PlanKey {
  int m, n, k;
  DType io;
  GemmOut od;
  size_t act_row_stride;
  int batch = 1;
  int64_t act_batch_stride = 0, weight_batch_stride = 0, out_batch_stride = 0;
  bool bias = false;
  bool weight_kn = false;
  bool fp32_reductions = false;
  int out_ld = 0;  // the output's leading dimension (0: n) — a weight-row block of a wider matrix
  bool act_km = false;
  bool mxfp8 = false;

  bool operator<(const PlanKey& o) const {
    return std::tie(m, n, k, io, od, act_row_stride, batch, act_batch_stride, weight_batch_stride,
                    out_batch_stride, bias, weight_kn, fp32_reductions, out_ld, act_km, mxfp8) <
           std::tie(o.m, o.n, o.k, o.io, o.od, o.act_row_stride, o.batch, o.act_batch_stride,
                    o.weight_batch_stride, o.out_batch_stride, o.bias, o.weight_kn,
                    o.fp32_reductions, o.out_ld, o.act_km, o.mxfp8);
  }
};
}  // namespace

struct CublasLtGemm::Impl {
  int decode_rows = kGemmDecodeRowsDefault;  // the decode lowering bound (set_decode_rows)
  int kernel_only_min_rows = 0, kernel_only_max_rows = 0;
  bool decode_mma = false;                   // the lowering's tensor-core form (set_decode_mma)
  int decode_mma_min_rows = 1;               // narrower calls keep their dispatch (set_decode_mma)
  int decode_mma_max_rows = 0;               // its bound (0: every row count)
  int plan_rows = 0;                         // the Lt algorithm's row count (set_plan_rows)
  int pinned_rows = 0;                       // the prefill-shaped calls' algorithm row count (set_pinned_rows)
  bool warned_pinned_algo = false;
  bool bf12_wide = false;                    // companions take 5..8-row calls too (set_bf12_wide)
  bool mma_split_k = false;                  // the tensor-core form's split-K (set_decode_split_k)
  bool bf12_mma_multi = false;               // mid-size companions on the packed multi form (set_bf12_mma_multi)
  cublasLtHandle_t lt{};
  float* dev_unit_scale{};  // fp8 tensor-wise scale == 1.0f
  struct Plan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t la{}, lb{}, ld{};
    cublasLtMatmulAlgo_t algo{};
    size_t ws_bytes = 0;
    bool supported = true;
  };
  std::map<PlanKey, Plan> plans;

  // bf16 weight -> its packed companion (register_bf12); `released`: the
  // weight's own bytes are gone (bf12_release_raw) and its address is only
  // the key.
  struct Bf12Entry {
    Bf12Matrix m;
    bool released = false;
  };
  std::unordered_map<const void*, Bf12Entry> bf12;
  // The expansion scratch of the released weights' Lt calls
  // (bf12_reserve_expand): `key` names the matrix a slot holds whole.
  struct ExpandSlot {
    uint16_t* mem = nullptr;
    const void* key = nullptr;
    cudaStream_t stream = nullptr;  // the stream the key's expansion ran on
    uint64_t stamp = 0;
  };
  std::vector<ExpandSlot> slots;
  size_t slot_bytes = 0;
  // lt_released's short-call blocks: a third of the 24 MB L2 for the scratch
  // block (its packed source and the call's output share the rest).
  static constexpr size_t kL2BlockBytes = size_t{8} << 20;
  static constexpr int kL2BlockMaxRows = 256;
  uint64_t slot_clock = 0;
  uint64_t expansions = 0;
  bool warned_block_algo = false;

  // The companion of an [n, k] weight, or null.
  const Bf12Entry* bf12_for(const void* weight, int n, int k) const {
    if (bf12.empty()) return nullptr;
    const auto it = bf12.find(weight);
    if (it == bf12.end()) return nullptr;
    if (it->second.m.n != n || it->second.m.k != k || !bf12_gemv_accepts(it->second.m, 1)) {
      if (it->second.released)
        throw std::logic_error(std::format(
            "matmul [{} x {}] against a released bf16 weight packed as [{} x {}] — only the whole "
            "matrix survives bf12-only residency",
            n, k, it->second.m.n, it->second.m.k));
      return nullptr;
    }
    return &it->second;
  }
  // The widest bf16 call the GEMV lowering takes: the decode rows — and,
  // for a companion while the caller says its rows are a decode batch
  // (set_bf12_wide), at least one packed launch's rows: bf12_gemv.hpp's
  // wide form reads 0.75 of the bytes once where an Lt algorithm reads them
  // all. A short PREFILL chunk of five to eight rows keeps its Lt algorithm
  // (and the transcripts that went through it).
  int gemv_rows(const Bf12Entry* packed) const {
    return packed != nullptr && bf12_wide ? std::max(decode_rows, kBf12MaxRows) : decode_rows;
  }

  // An Lt call against a RELEASED weight (gemm.hpp, bf12_release_raw): the
  // rows' exact bf16 bits go through the scratch. `p`/`algo`: the whole
  // call's plan and the algorithm the resident path would run.
  void lt_released(const void* act, const void* weight, const Bf12Entry& e, void* out, int m,
                   GemmOut od, size_t act_row_stride, void* workspace, size_t ws_bytes,
                   cudaStream_t stream, Plan& p, const cublasLtMatmulAlgo_t& algo) {
    if (slots.empty())
      throw std::logic_error("matmul against a released bf16 weight without an expansion scratch "
                             "(CublasLtGemm::bf12_reserve_expand)");
    const int n = e.m.n, k = e.m.k;
    const float alpha = 1.f, beta = 0.f;
    // A SHORT call (a prefix-cache header chunk, a short prompt, a busy
    // scheduler's 256-row chunk) is a bandwidth call: the algorithm reads
    // the weights about once. Whole-matrix expansion then triples the DRAM
    // traffic (0.75 read + 1 written + 1 read back); in weight-row blocks
    // that fit the part's L2 the scratch is written and read back in cache
    // and only the packed bytes cross DRAM — measured on a KDA in_proj (52.6
    // MB, cold): the expansion's cost 345 -> 132 us at eight rows, 380 ->
    // 154 at 64, 358 -> 190 at 239; from ~512 rows the two are level, and a
    // wide chunk's row blocks (the fold overlap) want the whole matrix kept
    // for their second call.
    const bool l2_blocks = m <= kL2BlockMaxRows;
    const size_t span = l2_blocks ? std::min(slot_bytes, kL2BlockBytes) : slot_bytes;
    const size_t fit = span / (static_cast<size_t>(k) * 2);
    if (fit >= static_cast<size_t>(n)) {
      // Whole: a prefill walk finds the matrix still expanded when it calls
      // it again before the slot is reused. A decode walk never trusts or
      // leaves a key — a capture records launches, it does not run them.
      ExpandSlot* slot = nullptr;
      if (!bf12_wide)
        for (ExpandSlot& s : slots)
          if (s.key == weight && s.stream == stream) slot = &s;  // in order on one stream
      const bool hit = slot != nullptr;
      if (!hit) {
        slot = &slots[0];
        for (ExpandSlot& s : slots)
          if (s.stamp < slot->stamp) slot = &s;
        launch_bf12_expand(e.m, 0, n, slot->mem, stream);
        ++expansions;
      }
      slot->key = bf12_wide ? nullptr : weight;
      slot->stream = stream;
      slot->stamp = ++slot_clock;
      DGPP_CUBLAS_OK(cublasLtMatmul(lt, p.desc, &alpha, slot->mem, p.la, act, p.lb, &beta, out, p.ld,
                                    out, p.ld, &algo, workspace, ws_bytes, stream),
                     std::format("matmul (expanded) m={} n={} k={}", m, n, k));
      return;
    }
    if (fit == 0) throw std::logic_error("bf12 expansion scratch narrower than one weight row");
    // Weight-row blocks through slot 0, the whole call's algorithm pinned.
    // Blocks of a multiple of 64 rows: an algorithm picked for an aligned n
    // refuses a block that is less aligned than the matrix (a 700-row block
    // of 3000 rows at five activation rows; the ragged last block shares
    // the whole matrix's alignment, which the algorithm already took).
    const size_t block = fit >= 64 ? fit / 64 * 64 : (fit >= 8 ? fit / 8 * 8 : fit);
    ExpandSlot& slot = slots[0];
    slot.key = nullptr;
    slot.stamp = ++slot_clock;
    const size_t out_elem = od == GemmOut::F32 ? sizeof(float) : sizeof(uint16_t);
    for (int r0 = 0; r0 < n; r0 += static_cast<int>(block)) {
      const int nb = std::min<int>(static_cast<int>(block), n - r0);
      launch_bf12_expand(e.m, r0, nb, slot.mem, stream);
      ++expansions;
      Plan& pb = get_plan(m, nb, k, DType::BF16, od, act_row_stride, workspace, ws_bytes, 1, 0, 0, 0,
                          nullptr, false, false, /*out_ld=*/n);
      void* ob = static_cast<uint8_t*>(out) + static_cast<size_t>(r0) * out_elem;
      cublasStatus_t st = cublasLtMatmul(lt, pb.desc, &alpha, slot.mem, pb.la, act, pb.lb, &beta, ob,
                                         pb.ld, ob, pb.ld, &algo, workspace, ws_bytes, stream);
      if (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_INVALID_VALUE) {
        // The whole call's algorithm does not take the block's shape: the
        // block's own (correct; its last bits may differ from the whole
        // call's). Not seen on the served shapes — say so once.
        if (!warned_block_algo) {
          warned_block_algo = true;
          DGPP_LOG_WARN("bf12 expansion: the [{} x {} x {}] algorithm refuses a {}-row weight block — "
                        "the blocks run their own",
                        m, n, k, nb);
        }
        st = cublasLtMatmul(lt, pb.desc, &alpha, slot.mem, pb.la, act, pb.lb, &beta, ob, pb.ld, ob,
                            pb.ld, &pb.algo, workspace, ws_bytes, stream);
      }
      DGPP_CUBLAS_OK(st, std::format("matmul (expanded rows {}..{}) m={} n={} k={}", r0, r0 + nb, m, n, k));
    }
  }

  Impl() {
    DGPP_CUBLAS_OK(cublasLtCreate(&lt), "create");
    DGPP_CUDA_OK(cudaMalloc(&dev_unit_scale, sizeof(float)));
    const float one = 1.0f;
    DGPP_CUDA_OK(cudaMemcpy(dev_unit_scale, &one, sizeof(float),
                            cudaMemcpyHostToDevice));
  }

  ~Impl() {
    for (ExpandSlot& s : slots) cudaFree(s.mem);
    for (auto& [key, p] : plans) {
      if (p.desc) cublasLtMatmulDescDestroy(p.desc);
      if (p.la) cublasLtMatrixLayoutDestroy(p.la);
      if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
      if (p.ld) cublasLtMatrixLayoutDestroy(p.ld);
    }
    if (dev_unit_scale) cudaFree(dev_unit_scale);
    if (lt) cublasLtDestroy(lt);
  }

  Plan& get_plan(int m, int n, int k, DType io, GemmOut od, size_t act_row_stride, void* /*ws*/,
                 size_t ws_bytes, int batch = 1, int64_t act_batch_stride = 0,
                 int64_t weight_batch_stride = 0, int64_t out_batch_stride = 0,
                 const uint16_t* bias = nullptr, bool weight_kn = false,
                 bool fp32_reductions = false, int out_ld = 0, bool act_km = false, bool mxfp8 = false) {
    if (io != DType::BF16 && io != DType::F8_E4M3 && io != DType::F32)
      throw std::invalid_argument("CublasLtGemm: unsupported input dtype");
    if (io == DType::F32 && (od != GemmOut::F32 || bias))
      throw std::invalid_argument("CublasLtGemm: FP32 inputs require an unbiased FP32 destination");
    PlanKey key{m,
                n,
                k,
                io,
                od,
                act_row_stride,
                batch,
                act_batch_stride,
                weight_batch_stride,
                out_batch_stride,
                bias != nullptr,
                weight_kn,
                fp32_reductions,
                out_ld,
                act_km,
                mxfp8};
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;

    bool fp8 = io == DType::F8_E4M3;
    bool out_f32 = od == GemmOut::F32;
    cublasComputeType_t comp = CUBLAS_COMPUTE_32F;
    // MiniMax's patch convolution is stored in FP32. Keep both operands
    // in FP32 with ordinary 32F compute (no FAST_TF32 approximation).
    cudaDataType_t ab_type = fp8 ? CUDA_R_8F_E4M3 : io == DType::F32 ? CUDA_R_32F : CUDA_R_16BF;

    // Convention (see benchmarks/micro/gemm_peak.cu): out row-major [M,N] is
    // issued as column-major D(N,M) = op_T(W cm(K,N)) x Act cm(K,M). Weight
    // arrives row-major [N,K] == col-major (K,N) ld=K. Activation rows of
    // stride S == col-major (K,M) ld=S; S==K reads a contiguous [M,K] tensor.
    Plan p{};
    DGPP_CUBLAS_OK(
        cublasLtMatmulDescCreate(&p.desc, comp, CUDA_R_32F), "desc create");
    cublasOperation_t ta = weight_kn ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasOperation_t tb = act_km ? CUBLAS_OP_T : CUBLAS_OP_N;
    DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(
                       p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)),
                   "set transa");
    DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(
                       p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)),
                   "set transb");
    if (fp8) {
      if (mxfp8) {
        const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
          DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, attr, &mode, sizeof(mode)), "MXFP8 scaling");
      }
      DGPP_CUBLAS_OK(
          cublasLtMatmulDescSetAttribute(p.desc,
                                         CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                         &dev_unit_scale, sizeof(void*)),
          "set a scale");
      DGPP_CUBLAS_OK(
          cublasLtMatmulDescSetAttribute(p.desc,
                                         CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                         &dev_unit_scale, sizeof(void*)),
          "set b scale");
    }
    if (bias) {
      const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
      DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                    &epilogue, sizeof(epilogue)),
                     "bias epilogue");
      DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                    &bias, sizeof(bias)),
                     "bias pointer");
    }

    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&p.la, ab_type, weight_kn ? n : k, weight_kn ? k : n,
                                              weight_kn ? n : k),
                   "layout a");
    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&p.lb, ab_type, act_km ? m : k, act_km ? k : m,
                                              act_row_stride),
                   "layout b");
    DGPP_CUBLAS_OK(cublasLtMatrixLayoutCreate(&p.ld, out_f32 ? CUDA_R_32F
                                                             : CUDA_R_16BF,
                                              n, m, out_ld > 0 ? out_ld : n),
                   "layout d");

    if (batch > 1) {
      for (auto layout : {p.la, p.lb, p.ld})
        DGPP_CUBLAS_OK(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                        &batch, sizeof(batch)),
                       "layout batch count");
      const auto stride = [](cublasLtMatrixLayout_t layout, int64_t value) {
        DGPP_CUBLAS_OK(
            cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                             &value, sizeof(value)),
            "layout batch stride");
      };
      stride(p.la, weight_batch_stride);
      stride(p.lb, act_batch_stride);
      stride(p.ld, out_batch_stride);
    }

    cublasLtMatmulPreference_t pref{};
    DGPP_CUBLAS_OK(cublasLtMatmulPreferenceCreate(&pref), "pref create");
    DGPP_CUBLAS_OK(cublasLtMatmulPreferenceSetAttribute(
                       pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)),
                   "pref ws");
    if (fp32_reductions) {
      const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
      DGPP_CUBLAS_OK(
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                               &reduction, sizeof(reduction)),
          "FP32 reductions");
    }

    cublasLtMatmulHeuristicResult_t heur{};
    int nres = 0;
    cublasStatus_t st =
        cublasLtMatmulAlgoGetHeuristic(lt, p.desc, p.la, p.lb, p.ld, p.ld, pref, 1, &heur, &nres);
    cublasLtMatmulPreferenceDestroy(pref);
    if (mxfp8 && (st == CUBLAS_STATUS_NOT_SUPPORTED || (st == CUBLAS_STATUS_SUCCESS && nres == 0))) {
      p.supported = false;
      return plans.emplace(key, p).first->second;
    }
    if (st != CUBLAS_STATUS_SUCCESS || nres == 0)
      throw std::runtime_error(std::format(
          "cublasLt no heuristic for m={} n={} k={} dtype={}", m, n, k,
          dtype_name(io)));
    p.algo = heur.algo;
    p.ws_bytes = heur.workspaceSize;
    if (mxfp8) {
      // Keep the native kernel's ordered K32 accumulation. Even a
      // full-precision split changes some of the final BF16 bits.
      uint32_t splits = 0;
      size_t written = 0;
      DGPP_CUBLAS_OK(cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                          &splits, sizeof(splits), &written), "MXFP8 split K");
      p.supported = splits <= 1 && p.ws_bytes == 0;
    }

    auto [ins, ok] = plans.emplace(key, p);
    return ins->second;
  }
};

int dense_gemv_rows() {
  static const int rows = [] {
    const char* v = std::getenv("DGPP_DENSE_GEMV_ROWS");
    if (!v || !*v) return 4;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < 1 || x > 4096)
      throw std::invalid_argument("DGPP_DENSE_GEMV_ROWS: an integer in [1, 4096]");
    return static_cast<int>(x);
  }();
  return rows;
}

CublasLtGemm::CublasLtGemm() : impl_(new Impl()) {
  // The wide GEMV chunk's shared-memory opt-in (gemv_wide.hpp): once per
  // process, here — every model builds its GEMM before any capture.
  (void)gemv::enable_wide_rows();
}
CublasLtGemm::~CublasLtGemm() { delete impl_; }

void CublasLtGemm::set_decode_rows(int rows) {
  if (rows < 1 || rows > kGemmDecodeLoweringRows)
    throw std::invalid_argument("CublasLtGemm::set_decode_rows: rows outside [1, " +
                                std::to_string(kGemmDecodeLoweringRows) + "]");
  impl_->decode_rows = rows;
}

int CublasLtGemm::decode_rows() const { return impl_->decode_rows; }
void CublasLtGemm::set_kernel_only_rows(int min_rows, int max_rows) {
  if (!((min_rows == 0 && max_rows == 0) ||
        (min_rows >= 1 && min_rows <= max_rows && max_rows <= kGemmDecodeLoweringRows)))
    throw std::invalid_argument("CublasLtGemm::set_kernel_only_rows: invalid min_rows/max_rows");
  impl_->kernel_only_min_rows = min_rows;
  impl_->kernel_only_max_rows = max_rows;
}

void CublasLtGemm::set_decode_mma(bool on, int min_rows, int max_rows) {
  if (min_rows < 1) throw std::invalid_argument("CublasLtGemm::set_decode_mma: min_rows < 1");
  if (max_rows < 0) throw std::invalid_argument("CublasLtGemm::set_decode_mma: negative bound");
  if (max_rows > 0 && min_rows > max_rows)
    throw std::invalid_argument("CublasLtGemm::set_decode_mma: min_rows above max_rows");
  if (on)
    for (const auto& [weight, e] : impl_->bf12)
      if (e.released)
        throw std::logic_error("CublasLtGemm::set_decode_mma: a released bf16 weight cannot take the tensor-core form");
  impl_->decode_mma = on;
  impl_->decode_mma_min_rows = min_rows;
  impl_->decode_mma_max_rows = max_rows;
}
bool CublasLtGemm::decode_mma() const { return impl_->decode_mma; }
int CublasLtGemm::decode_mma_max_rows() const { return impl_->decode_mma_max_rows; }

namespace {
// The rows the next GEMV chunk of a `left`-row call takes (at most four,
// fewer when k's staged rows would pass the smem bound).
int gemv_chunk_rows(const void* weight, int left, int k) {
  int rows = std::min(gemv::kWideRows, left);  // the wide chunk (gemv_wide.hpp)
  while (!bf16_gemv_accepts(weight, rows, k)) --rows;
  return rows;
}
}  // namespace

void CublasLtGemm::set_pinned_rows(int rows) {
  if (rows < 0) throw std::invalid_argument("CublasLtGemm::set_pinned_rows: negative rows");
  impl_->pinned_rows = rows;
}

void CublasLtGemm::set_plan_rows(int rows) {
  if (rows < 0) throw std::invalid_argument("CublasLtGemm::set_plan_rows: negative rows");
  impl_->plan_rows = rows;
}

void CublasLtGemm::set_bf12_wide(bool on) { impl_->bf12_wide = on; }
void CublasLtGemm::set_decode_split_k(bool on) { impl_->mma_split_k = on; }
void CublasLtGemm::set_bf12_mma_multi(bool on) { impl_->bf12_mma_multi = on; }

void CublasLtGemm::register_bf12(const void* weight, const Bf12Matrix& packed) {
  if (weight == nullptr || !bf12_gemv_accepts(packed, 1))
    throw std::invalid_argument("CublasLtGemm::register_bf12: not a packed decode matrix");
  impl_->bf12[weight] = Impl::Bf12Entry{packed, false};
}
size_t CublasLtGemm::bf12_registered() const { return impl_->bf12.size(); }

const Bf12Matrix* CublasLtGemm::bf12_lookup(const void* weight) const {
  if (impl_->bf12.empty()) return nullptr;
  const auto it = impl_->bf12.find(weight);
  return it == impl_->bf12.end() ? nullptr : &it->second.m;
}

void CublasLtGemm::bf12_release_raw(const void* weight) {
  const auto it = impl_->bf12.find(weight);
  if (it == impl_->bf12.end())
    throw std::invalid_argument("CublasLtGemm::bf12_release_raw: no companion registered for the weight");
  if (impl_->decode_mma)
    throw std::logic_error("CublasLtGemm::bf12_release_raw: the tensor-core decode form reads the bf16 bytes");
  it->second.released = true;
}

bool CublasLtGemm::bf12_raw_released(const void* weight) const {
  const auto it = impl_->bf12.find(weight);
  return it != impl_->bf12.end() && it->second.released;
}

void CublasLtGemm::bf12_reserve_expand(int slots, size_t bytes) {
  if (slots < 0 || (slots > 0 && bytes == 0))
    throw std::invalid_argument("CublasLtGemm::bf12_reserve_expand: slots >= 0 of bytes > 0");
  for (Impl::ExpandSlot& s : impl_->slots) cudaFree(s.mem);
  impl_->slots.clear();
  impl_->slot_bytes = (bytes + 255) / 256 * 256;
  for (int i = 0; i < slots; ++i) {
    Impl::ExpandSlot s;
    DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&s.mem), impl_->slot_bytes));
    impl_->slots.push_back(s);
  }
}

size_t CublasLtGemm::bf12_expand_bytes() const { return impl_->slots.size() * impl_->slot_bytes; }
uint64_t CublasLtGemm::bf12_expansions() const { return impl_->expansions; }

void CublasLtGemm::resident_view(const void* weight, size_t bytes, int m, const void** ptr,
                                 size_t* view_bytes) const {
  *ptr = weight;
  *view_bytes = bytes;
  const auto it = impl_->bf12.find(weight);
  if (it == impl_->bf12.end()) return;
  const Bf12Matrix& p = it->second.m;
  // The dispatch rule of matmul: the GEMV lowering's rows — every call of a
  // released weight (its own bytes are gone; an Lt call expands these) —
  // or, under the tensor-core form, the decode widths its bf12 form takes.
  if (impl_->decode_mma) {
    if (it->second.released || m < 1 || m > kMmaGemvMaxRows ||
        bytes != static_cast<size_t>(p.n) * p.k * sizeof(uint16_t))
      return;
    // The unsplit multi form also serves individual matrices with a
    // 256-column tail. Prefetch its packed allocation, just as matmul
    // does for aligned decode inputs. Partial row slices stay BF16.
    const bool multi = impl_->bf12_mma_multi && !impl_->mma_split_k && m >= impl_->decode_mma_min_rows &&
                       (!impl_->decode_mma_max_rows || m <= impl_->decode_mma_max_rows) &&
                       mma_gemv_bf12_multi_pays(bf12_packed_bytes(p.n, p.k)) &&
                       mma_gemv_bf12_multi_accepts(p, weight, p.k, m);
    if (!multi && !mma_gemv_bf12_accepts(p, m)) return;
  } else if (!it->second.released &&
             (m < 1 || m > impl_->gemv_rows(&it->second) ||
              !bf16_gemv_accepts(weight, 1, p.k) || !bf12_gemv_accepts(p, 1))) {
    return;
  }
  *ptr = p.packed;
  *view_bytes = bf12_packed_bytes(p.n, p.k);
}

void CublasLtGemm::matmul(const void* act, const void* weight, void* out,
                          int m, int n, int k, DType io_dtype, GemmOut out_dtype,
                          size_t act_row_stride, void* workspace,
                          size_t ws_bytes, cudaStream_t stream) {
  const bool kernel_only = io_dtype == DType::BF16 && impl_->kernel_only_min_rows > 0 &&
                           m >= impl_->kernel_only_min_rows && m <= impl_->kernel_only_max_rows;
  if (kernel_only && !bf16_gemv_accepts(weight, 1, k))
    throw std::invalid_argument(
        "CublasLtGemm::matmul: kernel-only BF16 decode requires aligned weights and a supported k; "
        "refusing cuBLASLt fallback for m=" +
        std::to_string(m) + ", k=" + std::to_string(k));
  // Decode-shaped bf16 calls take the bandwidth GEMV (bf16_gemv.hpp):
  // cuBLASLt's m=1 kernel sits at ~128 GB/s on this part. Each GEMV row has
  // the scalar reduction order regardless of the rows sharing its launch.
  // The serving ceiling is the model's decode rows (set_decode_rows: its
  // fixed batch, 8 unless it says otherwise), while one launch is capped by
  // both register pressure and the 48-KiB default dynamic-smem limit. Split a wider decode into the
  // largest legal chunks instead of falling through to an Lt algorithm
  // with shape-dependent reduction order. This is the numerical interface that
  // lets a live request move between scalar and batched graph variants
  // without changing its transcript (each chunk past the first re-reads
  // the weights: the batch's byte cost).
  // The tensor-core form takes EVERY row count of an opted-in instance
  // (128-row groups above one launch): a row's chain then never depends on
  // the rows sharing its launch, prefill included — the group prefill's
  // spans are bitwise their prefills alone (an Lt algorithm's split
  // changes with m). Long prefills pay a little on the small bf16 sites.
  if (io_dtype == DType::BF16 && m >= impl_->decode_mma_min_rows && impl_->decode_mma &&
      (impl_->decode_mma_max_rows == 0 || m <= impl_->decode_mma_max_rows) &&
      mma_gemv_shape_ok(static_cast<const uint16_t*>(weight), static_cast<const uint16_t*>(act),
                        act_row_stride, m, k)) {
    const auto* x = static_cast<const uint16_t*>(act);
    const auto* w = static_cast<const uint16_t*>(weight);
    auto* y = static_cast<uint8_t*>(out);
    const bool split = impl_->mma_split_k && m <= kMmaGemvMaxRows;
    void* split_ws = split ? workspace : nullptr;
    const size_t split_bytes = split ? ws_bytes : 0;
    // A registered companion feeds the decode forms (mma_gemv.hpp's bf12
    // form, 2026-10-20: the chain of the bf16 launch at three quarters of
    // its bytes — the lm head, read twice a pass); a shape or width the
    // form declines runs the bf16 launch below.
    // The interface's own rule (mma_gemv_bf12_accepts): whole super-blocks.
    // The launches also take a tailed matrix, for a caller that picks the
    // form for a matrix of its own.
    // A mid-size companion on the multi form (2026-11-29): the same chain with the activations
    // staged asynchronously, where the launch is unsplit (a split BF16 launch has another chain)
    // and large enough to pay.
    if (impl_->bf12_mma_multi && split_ws == nullptr && m <= kMmaGemvMaxRows) {
      const Impl::Bf12Entry* mid = impl_->bf12_for(weight, n, k);
      if (mid != nullptr && mma_gemv_bf12_multi_accepts(mid->m, x, act_row_stride, m) &&
          mma_gemv_bf12_multi_pays(bf12_packed_bytes(n, k))) {
        const MmaBf12Problem one{x, mid->m, y};
        launch_mma_gemv_bf12_multi(&one, 1, out_dtype == GemmOut::F32, act_row_stride, m, k, stream);
        return;
      }
    }
    if (const Impl::Bf12Entry* packed12 = m <= kMmaGemvMaxRows ? impl_->bf12_for(weight, n, k) : nullptr;
        packed12 != nullptr && mma_gemv_bf12_accepts(packed12->m, m)) {
      const bool took = out_dtype == GemmOut::F32
                            ? launch_mma_gemv_bf12_f32(x, act_row_stride, packed12->m, reinterpret_cast<float*>(y), m, n, k,
                                                       static_cast<size_t>(n), stream, split_ws, split_bytes)
                            : launch_mma_gemv_bf12_bf16(x, act_row_stride, packed12->m, reinterpret_cast<uint16_t*>(y), m, n,
                                                        k, static_cast<size_t>(n), stream, split_ws, split_bytes);
      if (took) return;
    }
    if (out_dtype == GemmOut::F32)
      launch_mma_gemv_bf16_f32(x, act_row_stride, w, reinterpret_cast<float*>(y), m, n, k,
                               static_cast<size_t>(n), stream, split_ws, split_bytes);
    else
      launch_mma_gemv_bf16_bf16(x, act_row_stride, w, reinterpret_cast<uint16_t*>(y), m, n, k,
                                static_cast<size_t>(n), stream, split_ws, split_bytes);
    return;
  }
  // A registered companion (bf12_gemv.hpp) takes the lowering's launches —
  // bitwise the bf16 GEMV's rows, 0.75 of the bytes — eight rows a launch,
  // so a five-to-eight-row batch reads the packed bytes once instead of
  // falling to an Lt algorithm over the bf16 ones (its rows then carry the
  // scalar chain too).
  const Impl::Bf12Entry* packed =
      io_dtype == DType::BF16 && m >= 1 ? impl_->bf12_for(weight, n, k) : nullptr;
  // A released weight's decode batch takes the packed launches at any width
  // (gemm.hpp, bf12_release_raw): a capture never sees the scratch.
  const bool released = packed != nullptr && packed->released;
  if (io_dtype == DType::BF16 && m >= 1 &&
      (kernel_only || m <= impl_->gemv_rows(packed) || (released && impl_->bf12_wide)) &&
      bf16_gemv_accepts(weight, /*m=*/1, k)) {
    const auto* x = static_cast<const uint16_t*>(act);
    const auto* w = static_cast<const uint16_t*>(weight);
    const size_t out_elem = out_dtype == GemmOut::F32 ? sizeof(float)
                                                       : sizeof(uint16_t);
    auto* y = static_cast<uint8_t*>(out);
    // A full tile reads the activations directly. Schedule the complete
    // tiles in one grid and preserve the staged kernel for any tail.
    int row0 = 0;
    if ((kernel_only || released) && m >= 2 * gemv::kBatchRows && m <= kGemmDecodeLoweringRows &&
        gemv::direct_rows(x, act_row_stride, k)) {
      const int batches = m / gemv::kBatchRows;
      gemv::launch_batches(x, w, packed ? &packed->m : nullptr, y, out_dtype == GemmOut::F32,
                           batches, n, k, stream);
      row0 = batches * gemv::kBatchRows;
    }
    const auto chunk = [&](int remaining) {
      return packed ? std::min(kBf12MaxRows, remaining) : gemv_chunk_rows(weight, remaining, k);
    };
    static int trace_left = -1;  // the DGPP_MMA_TRACE budget, read once
    if (trace_left < 0) {
      const char* e = std::getenv("DGPP_MMA_TRACE");
      trace_left = (e && *e && *e != '0') ? (std::atoi(e) > 0 ? std::atoi(e) : 64) : 0;
    }
    if (trace_left > 0) {
      --trace_left;
      int n_chunks = row0 ? 1 : 0;
      for (int r = row0; r < m; r += chunk(m - r)) ++n_chunks;
      std::fprintf(stderr, "gemm_chunk m=%d n=%d k=%d rows=%d chunks=%d packed=%d\n", m, n, k,
                   row0 ? row0 : chunk(m), n_chunks, static_cast<int>(packed != nullptr));
      std::fflush(stderr);
    }
    while (row0 < m) {
      const int rows = chunk(m - row0);
      const uint16_t* xr = x + static_cast<size_t>(row0) * act_row_stride;
      uint8_t* yr = y + static_cast<size_t>(row0) * n * out_elem;
      if (packed != nullptr)
        launch_bf12_gemv(xr, act_row_stride, packed->m, yr, out_dtype == GemmOut::F32, rows,
                         stream);
      else
        launch_bf16_gemv(xr, act_row_stride, w, yr, out_dtype == GemmOut::F32, rows, n, k,
                         stream);
      row0 += rows;
    }
    return;
  }
  Impl::Plan& p = impl_->get_plan(m, n, k, io_dtype, out_dtype,
                                  act_row_stride, workspace, ws_bytes);
  // A row block of a wider chunk takes the chunk's algorithm (set_plan_rows).
  // bf16 calls only: the fp8 dot GEMMs already run in context-sized tiles
  // and keep their own algorithm either way.
  // The pinned prefill algorithm (set_pinned_rows): every bf16 call above
  // the decode lowering takes the heuristic's choice for pinned_rows, so a
  // prompt's reduction is the same alone, in a group walk and in a chunk.
  const bool pinned = impl_->pinned_rows > 0 && m > impl_->decode_rows && m != impl_->pinned_rows &&
                      io_dtype == DType::BF16 && impl_->plan_rows == 0;
  const Impl::Plan& chosen =
      pinned ? impl_->get_plan(impl_->pinned_rows, n, k, io_dtype, out_dtype, act_row_stride, workspace, ws_bytes)
      : impl_->plan_rows > m && io_dtype == DType::BF16
          ? impl_->get_plan(impl_->plan_rows, n, k, io_dtype, out_dtype, act_row_stride,
                            workspace, ws_bytes)
          : p;
  if (released) {
    impl_->lt_released(act, weight, *packed, out, m, out_dtype, act_row_stride, workspace, ws_bytes,
                       stream, p, chosen.algo);
    return;
  }
  {
    static int trace_left = -1;  // the DGPP_MMA_TRACE budget, read once
    if (trace_left < 0) {
      const char* e = std::getenv("DGPP_MMA_TRACE");
      trace_left = (e && *e && *e != '0') ? (std::atoi(e) > 0 ? std::atoi(e) : 64) : 0;
    }
    if (trace_left > 0) {
      --trace_left;
      std::fprintf(stderr, "gemm_lt m=%d n=%d k=%d dtype=%d\n", m, n, k,
                   static_cast<int>(io_dtype));
      std::fflush(stderr);
    }
  }
  float alpha = 1.f, beta = 0.f;
  // Heuristic-selected algo + fixed layouts keep replays bitwise-stable in
  // process (graph-capture determinism requirement, DESIGN §11).
  cublasStatus_t st = cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out, p.ld,
                                     out, p.ld, &chosen.algo, workspace, ws_bytes, stream);
  if (st != CUBLAS_STATUS_SUCCESS && pinned) {
    // The pinned algorithm does not take this shape: the call's own (its
    // reduction then depends on its row count — logged once).
    if (!impl_->warned_pinned_algo) {
      impl_->warned_pinned_algo = true;
      std::fprintf(stderr, "cublasLt: the pinned prefill algorithm (rows %d) refused m=%d n=%d k=%d; the call's own\n",
                   impl_->pinned_rows, m, n, k);
    }
    st = cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out, p.ld, out, p.ld,
                        &p.algo, workspace, ws_bytes, stream);
  }
  DGPP_CUBLAS_OK(st, std::format("matmul m={} n={} k={} lda={} dtype={}", m, n, k, act_row_stride,
                                 dtype_name(io_dtype)));
}

size_t CublasLtGemm::query_workspace_bytes(int, int, int, DType) {
  return kRecommendedWorkspace;
}

void CublasLtGemm::matmul_group(const GemmProduct* products, int count, int m, int k, GemmOut out_dtype,
                                size_t act_row_stride, void* workspace, size_t ws_bytes, cudaStream_t stream) {
  if (count <= 0) return;
  if (products == nullptr) throw std::invalid_argument("CublasLtGemm::matmul_group: null products");
  const auto separate = [&] {
    for (int i = 0; i < count; ++i)
      matmul(products[i].act, products[i].weight, products[i].out, m, products[i].n, k, DType::BF16, out_dtype,
             act_row_stride, workspace, ws_bytes, stream);
  };
  // matmul()'s own dispatch, product by product: the tensor-core form's row
  // range comes first there, then the packed GEMV of a single launch.
  const bool mma = impl_->decode_mma && m >= impl_->decode_mma_min_rows &&
                   (impl_->decode_mma_max_rows == 0 || m <= impl_->decode_mma_max_rows);
  if (mma) {
    // The tensor-core row range: the packed products in one launch of the multi form where it
    // takes every one of them, each would take the tensor-core branch unsplit, and the launch pays.
    if (!impl_->bf12_mma_multi || count < 2 || count > kMmaBf12MaxProblems || m > kMmaGemvMaxRows ||
        (impl_->mma_split_k && workspace != nullptr))
      return separate();
    MmaBf12Problem group[kMmaBf12MaxProblems];
    size_t bytes = 0;
    for (int i = 0; i < count; ++i) {
      const GemmProduct& p = products[i];
      const Impl::Bf12Entry* packed = impl_->bf12_for(p.weight, p.n, k);
      if (packed == nullptr || p.act == nullptr || p.out == nullptr ||
          !mma_gemv_shape_ok(p.weight, p.act, act_row_stride, m, k) ||
          !mma_gemv_bf12_multi_accepts(packed->m, p.act, act_row_stride, m))
        return separate();
      group[i] = MmaBf12Problem{p.act, packed->m, p.out};
      bytes += bf12_packed_bytes(p.n, k);
    }
    if (!mma_gemv_bf12_multi_pays(bytes)) return separate();
    launch_mma_gemv_bf12_multi(group, count, out_dtype == GemmOut::F32, act_row_stride, m, k, stream);
    return;
  }
  if (count < 2 || count > kBf12GemvMaxProblems || count > kBf16GemvMaxProblems || m < 1 || m > kBf12MaxRows)
    return separate();
  const bool kernel_only = impl_->kernel_only_min_rows > 0 && m >= impl_->kernel_only_min_rows &&
                           m <= impl_->kernel_only_max_rows;
  // Unpacked matrices on the GEMV chain (a rank-wide product such as the
  // controllers' gains): the bf16 multi launch, rows in groups of four,
  // each row the chunked single launches' chain.
  bool unpacked = true;
  for (int i = 0; i < count; ++i) unpacked = unpacked && impl_->bf12_for(products[i].weight, products[i].n, k) == nullptr;
  if (unpacked) {
    if (!(kernel_only || m <= impl_->gemv_rows(nullptr))) return separate();
    Bf16GemvProblem plain[kBf16GemvMaxProblems];
    for (int i = 0; i < count; ++i) {
      const GemmProduct& p = products[i];
      if (p.act == nullptr || p.weight == nullptr || p.out == nullptr || p.n <= 0 ||
          !bf16_gemv_accepts(p.weight, std::min(m, 4), k) || !bf16_gemv_accepts(p.weight, /*m=*/1, k))
        return separate();
      plain[i].act = p.act;
      plain[i].act_row_stride = act_row_stride;
      plain[i].weight = p.weight;
      plain[i].out = p.out;
      plain[i].n = p.n;
    }
    launch_bf16_gemv_multi_rows(plain, count, out_dtype == GemmOut::F32, m, k, stream);
    return;
  }
  Bf12GemvProblem problems[kBf12GemvMaxProblems];
  for (int i = 0; i < count; ++i) {
    const GemmProduct& p = products[i];
    const Impl::Bf12Entry* packed = impl_->bf12_for(p.weight, p.n, k);
    if (packed == nullptr || p.act == nullptr || p.out == nullptr) return separate();
    const bool released = packed->released;
    if (!(kernel_only || m <= impl_->gemv_rows(packed) || (released && impl_->bf12_wide)) ||
        !bf16_gemv_accepts(p.weight, /*m=*/1, k) || !bf12_gemv_accepts(packed->m, m))
      return separate();
    problems[i].act = p.act;
    problems[i].act_row_stride = act_row_stride;
    problems[i].packed = packed->m;
    problems[i].weight = p.weight;
    problems[i].out = p.out;
    problems[i].n = p.n;
  }
  launch_bf12_gemv_multi(problems, count, out_dtype == GemmOut::F32, m, k, stream);
}

void CublasLtGemm::matmul_batched_bf16(const uint16_t* act, const uint16_t* weight, float* out,
                                       int m, int n, int k, int batch, int64_t act_stride,
                                       int64_t weight_stride, int64_t out_stride, void* workspace,
                                       size_t ws_bytes, cudaStream_t stream, int plan_rows,
                                       bool weight_kn) {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0 || (plan_rows != 0 && plan_rows < m) ||
      act_stride < static_cast<int64_t>(m) * k || weight_stride < static_cast<int64_t>(n) * k ||
      out_stride < static_cast<int64_t>(m) * n)
    throw std::invalid_argument("batched BF16 matmul: invalid shape or overlapping batch stride");
  auto& p = impl_->get_plan(m, n, k, DType::BF16, GemmOut::F32, k, workspace, ws_bytes, batch,
                            act_stride, weight_stride, out_stride, nullptr, weight_kn);
  const auto& chosen =
      plan_rows > m
          ? impl_->get_plan(plan_rows, n, k, DType::BF16, GemmOut::F32, k, workspace, ws_bytes,
                            batch, static_cast<int64_t>(plan_rows) * k, weight_stride,
                            static_cast<int64_t>(plan_rows) * n, nullptr, weight_kn)
          : p;
  const float alpha = 1.f, beta = 0.f;
  DGPP_CUBLAS_OK(cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out,
                                p.ld, out, p.ld, &chosen.algo, workspace, ws_bytes, stream),
                 "batched BF16 matmul");
}

void CublasLtGemm::matmul_linear_bf16(const uint16_t* act, const uint16_t* weight,
                                      const uint16_t* bias, uint16_t* out, int m, int n, int k,
                                      void* workspace, size_t ws_bytes, cudaStream_t stream,
                                      Bf16LinearOptions options) {
  if (m <= 0 || n <= 0 || k <= 0) throw std::invalid_argument("BF16 linear: invalid shape");
  auto& p = impl_->get_plan(m, n, k, DType::BF16, GemmOut::BF16, options.act_km ? m : k,
                            workspace, ws_bytes, 1, 0, 0, 0, bias, false, options.fp32_reductions,
                            0, options.act_km);
  if (bias)
    DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                                  sizeof(bias)),
                   "bias pointer");
  const float alpha = 1.f, beta = 0.f;
  DGPP_CUBLAS_OK(cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out,
                                p.ld, out, p.ld, &p.algo, workspace, ws_bytes, stream),
                 "BF16 linear");
}

void CublasLtGemm::matmul_fp8_scaled(const uint8_t* act, const uint8_t* weight,
                                     const float* act_scale, const float* weight_scale,
                                     uint16_t* out, int m, int n, int k, void* workspace,
                                     size_t ws_bytes, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) throw std::invalid_argument("FP8 scaled matmul: invalid shape");
  if (!act || !weight || !act_scale || !weight_scale || !out)
    throw std::invalid_argument("FP8 scaled matmul: null pointer");
  auto& p = impl_->get_plan(m, n, k, DType::F8_E4M3, GemmOut::BF16, k, workspace, ws_bytes);
  // Per-call scales overwrite the plan-cached unit pointers (the
  // matmul_linear_bf16 bias-pointer precedent): the heuristic's validity
  // does not depend on the pointed-to values.
  DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                &weight_scale, sizeof(weight_scale)),
                 "FP8 weight scale");
  DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                &act_scale, sizeof(act_scale)),
                 "FP8 act scale");
  const float alpha = 1.f, beta = 0.f;
  DGPP_CUBLAS_OK(cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out,
                                p.ld, out, p.ld, &p.algo, workspace, ws_bytes, stream),
                 "FP8 scaled matmul");
}

bool CublasLtGemm::try_mxfp8_bf16(const uint8_t* act, size_t act_stride, const uint8_t* scales, size_t scale_stride,
                                  const uint8_t* weight, const float* weight_scales, uint16_t* out, size_t out_stride,
                                  int m, int n, int k, void* workspace, size_t ws_bytes, cudaStream_t stream) {
  if (!workspace || !act || !scales || !weight || !weight_scales || !out ||
      m <= 0 || n <= 0 || k <= 0 || n % 64 || k % 128 || act_stride < size_t(k) ||
      out_stride < size_t(n) || out_stride > INT32_MAX || scale_stride < size_t(k / 32) ||
      act_stride % 16 || out_stride % 8 || scale_stride % 4 ||
      reinterpret_cast<uintptr_t>(scales) % 4 || reinterpret_cast<uintptr_t>(weight_scales) % 16 ||
      (reinterpret_cast<uintptr_t>(workspace) | reinterpret_cast<uintptr_t>(act) |
       reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(out)) % 256)
    return false;
  const size_t a_bytes = ((size_t(m) + 127) / 128) * k * 4;
  const size_t w_bytes = ((size_t(n) + 127) / 128) * k * 4;
  if (ws_bytes < a_bytes + w_bytes) return false;
  auto& p = impl_->get_plan(m, n, k, DType::F8_E4M3, GemmOut::BF16, act_stride, nullptr, 0,
                            1, 0, 0, 0, nullptr, false, false, int(out_stride), false, /*mxfp8=*/true);
  if (!p.supported) return false;
  auto* a = static_cast<uint8_t*>(workspace);
  auto* w = a + a_bytes;
  launch_mxfp8_lt_scales(scales, scale_stride, weight_scales, m, n, k, a, w, stream);
  DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                &w, sizeof(w)), "MXFP8 weight scales");
  DGPP_CUBLAS_OK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                &a, sizeof(a)), "MXFP8 activation scales");
  const float alpha = 1.f, beta = 0.f;
  const auto status = cublasLtMatmul(impl_->lt, p.desc, &alpha, weight, p.la, act, p.lb, &beta, out, p.ld,
                                     out, p.ld, &p.algo, nullptr, 0, stream);
  if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
  DGPP_CUBLAS_OK(status, "MXFP8 matmul");
  return true;
}

bool CublasLtGemm::ensure_plan(int m, int n, int k, DType io_dtype, GemmOut out_dtype,
                               size_t act_row_stride) {
  // Callers must hand a workspace sized by query_workspace_bytes(); pass our
  // recommended cap via a scratchless probe — heuristic query alone does not
  // touch the workspace pointer.
  try {
    impl_->get_plan(m, n, k, io_dtype, out_dtype, act_row_stride, nullptr,
                    kRecommendedWorkspace);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace dgpp
