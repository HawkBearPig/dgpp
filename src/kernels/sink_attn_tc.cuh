#pragma once
// What the sink-attention family's tensor-core kernels share
// (kernels/sink_attn_prefill.cu, kernels/sink_attn_rows.cu): the tile
// geometry, the bf16 mma, the fragment packing and the fp8 cache's decode.
#include <bit>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/dtypes.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/sink_attn.hpp"

namespace dgpp {
namespace sink_tc {

constexpr int DV = kSinkAttnVDim;
constexpr int kTile = kSinkAttnTile;
constexpr int kVStride = DV + 8;         // a staged V row: 136 bf16 = 68 words, as a K row at qk 128
constexpr int kNTilesS = kTile / 8;      // 4 n-tiles of 8 keys
constexpr int kNTilesO = DV / 8;         // 16 n-tiles of 8 v dims
constexpr int kKStepsO = kTile / 16;     // 2 k-steps over the tile's keys

// The qk-width-dependent strides: DK + 8 bf16 per staged Q / K row — at
// 192 200 bf16 = 100 words, at 128 136 = 68 words: (words g + t) mod 32
// distinct for g < 8, t < 4 either way — and DK / 16 k-steps of S.
template <int DK>
struct PGeo {
  static constexpr int kQStride = DK + 8;
  static constexpr int kKStride = DK + 8;
  static constexpr int kKStepsS = DK / 16;
  static_assert(DK % 16 == 0 && DV % 8 == 0 && kTile % 16 == 0, "the mma tiling");
  static_assert((kQStride * 2) % 16 == 0 && (kKStride * 2) % 16 == 0, "16-byte tile rows");
};

__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  return static_cast<uint32_t>(float_to_bf16_bits(lo)) | (static_cast<uint32_t>(float_to_bf16_bits(hi)) << 16);
}

__device__ __forceinline__ float round_bf16(float v) { return bf16_bits_to_float(float_to_bf16_bits(v)); }

// An fp32 value as three bf16 values whose sum is the value: its top eight
// significant bits, the next eight and the last eight, each a truncation of
// what is left (an fp32 pattern with its low 16 bits clear is a bf16
// pattern, and each remainder is exact). The sum is the value exactly from
// 2^-103 up. Below that the last piece is a subnormal and loses what its
// low 16 bits held.
DGPP_HD inline void split_bf16x3(float x, uint16_t (&piece)[3]) {
  const uint32_t a = std::bit_cast<uint32_t>(x) & 0xFFFF0000u;
  const float r1 = x - std::bit_cast<float>(a);
  const uint32_t b = std::bit_cast<uint32_t>(r1) & 0xFFFF0000u;
  const float r2 = r1 - std::bit_cast<float>(b);
  piece[0] = static_cast<uint16_t>(a >> 16);
  piece[1] = static_cast<uint16_t>(b >> 16);
  piece[2] = static_cast<uint16_t>(std::bit_cast<uint32_t>(r2) >> 16);
}

// Sixteen e4m3 codes decoded with their row's scale into eight bf16 words.
__device__ __forceinline__ void decode_fp8_piece(const uint4 codes, float scale, uint32_t* words) {
  const uint32_t c[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint16_t e0 = latent_fp8_decode_bf16(static_cast<uint8_t>(c[w] & 0xFFu), scale);
    const uint16_t e1 = latent_fp8_decode_bf16(static_cast<uint8_t>((c[w] >> 8) & 0xFFu), scale);
    const uint16_t e2 = latent_fp8_decode_bf16(static_cast<uint8_t>((c[w] >> 16) & 0xFFu), scale);
    const uint16_t e3 = latent_fp8_decode_bf16(static_cast<uint8_t>(c[w] >> 24), scale);
    words[2 * w] = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    words[2 * w + 1] = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16);
  }
}

// Four e4m3 codes (a word of the cache) as two words of bf16 pairs, by the
// normal codes' form: sign | ((exp + 120) << 7) | (man << 4), two codes a
// word at a time. False when a code is not a normal one (a zero, a
// subnormal or the format's NaN): the words are then not the codes' values.
DGPP_HD inline bool fp8_normal_codes_bf16(uint32_t w, uint32_t* words) {
  const uint32_t x0 = (w & 0xFFu) | ((w & 0xFF00u) << 8);               // codes 0 and 1 in the 16-bit fields
  const uint32_t x1 = ((w >> 16) & 0xFFu) | ((w >> 8) & 0xFF0000u);     // codes 2 and 3
  const uint32_t m0 = x0 & 0x007F007Fu, m1 = x1 & 0x007F007Fu;
  words[0] = ((x0 & 0x00800080u) << 8) | ((m0 << 4) + 0x3C003C00u);
  words[1] = ((x1 & 0x00800080u) << 8) | ((m1 << 4) + 0x3C003C00u);
  // A field's bit 7 after + 0x78: its exponent is not zero. After + 1: it is the NaN.
  const uint32_t normal = (m0 + 0x00780078u) & (m1 + 0x00780078u) & 0x00800080u;
  const uint32_t nan = ((m0 + 0x00010001u) | (m1 + 0x00010001u)) & 0x00800080u;
  return normal == 0x00800080u && nan == 0u;
}

// The codes' own values (exact, no scale): the direct form. Sixteen codes
// into eight bf16 words: latent_fp8_code_bf16 of each, by the normal codes'
// word form when every code of the piece is one.
__device__ __forceinline__ void decode_fp8_piece_exact(const uint4 codes, uint32_t* words) {
  const uint32_t c[4] = {codes.x, codes.y, codes.z, codes.w};
  bool normal = true;
#pragma unroll
  for (int w = 0; w < 4; ++w) normal &= fp8_normal_codes_bf16(c[w], words + 2 * w);
  if (normal) return;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint16_t e0 = latent_fp8_code_bf16(static_cast<uint8_t>(c[w] & 0xFFu));
    const uint16_t e1 = latent_fp8_code_bf16(static_cast<uint8_t>((c[w] >> 8) & 0xFFu));
    const uint16_t e2 = latent_fp8_code_bf16(static_cast<uint8_t>((c[w] >> 16) & 0xFFu));
    const uint16_t e3 = latent_fp8_code_bf16(static_cast<uint8_t>(c[w] >> 24));
    words[2 * w] = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    words[2 * w + 1] = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16);
  }
}

// The B fragments of one mma n-tile and k-step from a row-major bf16 tile
// in shared memory: lane l < 16 names row l % 8 of the 8 x 8 matrix l / 8
// (the two halves of the k-step). `row0`: the tile's element (row 0, k 0)
// of the first matrix; rows `row_elems` apart, the second matrix `next`
// elements on. Plain: the rows are the n index (a key's row of K, its
// columns the k index). Transposed: the rows are the k index (a key's row
// of V, its columns the n index).
__device__ __forceinline__ void ldmatrix_b(uint32_t (&r)[2], const uint16_t* row0, int row_elems, int next, int lane) {
  const int l = lane % 16;
  const uint16_t* p = row0 + (l % 8) * row_elems + (l / 8) * next;
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_b_trans(uint32_t (&r)[2], const uint16_t* row0, int row_elems, int next, int lane) {
  const int l = lane % 16;
  const uint16_t* p = row0 + (l % 8) * row_elems + (l / 8) * next;
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

// ---- a tile's staging ------------------------------------------------------------
// The kernels stage a 32-token tile of one kv head's K and V rows into
// shared memory as bf16, row-major (K rows kKStride apart, V rows kVStride),
// with warps that do nothing else: `kStageThreads` threads, each owning kKP
// K pieces and kVP V pieces (16 bytes of the cache each) of every tile. A
// thread reads a tile's pieces into registers (read), stores the tile read
// before it into the buffer the compute warps take next (store), and asks
// the memory for the lines of a tile further on (ask), so a tile's cache
// latency hides under the tile before it and its memory latency under the
// kAhead tiles before that. Rows past the range's end are read as zeros:
// their scores are masked, and the operands must be finite.
constexpr int kStageAhead = 2;  // the tiles a thread asks the memory for ahead of its reads
constexpr int kStageLine = 64;  // bytes a prefetch covers

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// kDirect (an fp8 cache only): the codes' own values, the rows' scales
// beside the tile.
template <int DK, bool kFp8, bool kDirect, int kStageThreads>
struct TileStage {
  static constexpr int kKBytes = kFp8 ? DK : 2 * DK;  // a head's K bytes in the cache
  static constexpr int kVBytes = kFp8 ? DV : 2 * DV;
  static constexpr int kKRow = kKBytes / 16, kVRow = kVBytes / 16;  // pieces a row
  static constexpr int kKP = kTile * kKRow / kStageThreads, kVP = kTile * kVRow / kStageThreads;
  static_assert(kKP * kStageThreads == kTile * kKRow && kVP * kStageThreads == kTile * kVRow, "whole pieces a thread");
  static constexpr int kKStride = PGeo<DK>::kKStride;

  const uint8_t* kc;  // the kv head's K bytes of slot 0
  const uint8_t* vc;
  const float* k_scale;  // the fp8 planes [slots, kv_heads], offset to the kv head
  const float* v_scale;
  const int32_t* bt;  // the request's block table
  int64_t kwidth, vwidth;  // a slot's bytes
  int kv_heads, block_tokens, sidx;
  int64_t t_end;  // the range's end
  int64_t lb;     // the next tile to read: its cache block
  int lo;         //   and its first token's offset in the block
  uint4 pk[kKP], pv[kVP];
  float pks[kKP], pvs[kVP];  // the pieces' row scales (kDirect: [0] is token sidx's)

  __device__ __forceinline__ void begin(int64_t t_begin, int64_t t_end_) {
    t_end = t_end_;
    lb = t_begin / block_tokens;
    lo = static_cast<int>(t_begin - lb * block_tokens);
  }
  // The cache slot of the token `off` past the next tile's first.
  __device__ __forceinline__ int64_t slot_of(int off) const {
    int64_t blk = lb;
    off += lo;
    while (off >= block_tokens) {
      off -= block_tokens;
      ++blk;
    }
    return static_cast<int64_t>(bt[blk]) * block_tokens + off;
  }
  // The lines of the tile at tp, `tiles_on` tiles past the next one to read.
  __device__ __forceinline__ void ask(int64_t tp, int tiles_on) const {
    if (tp >= t_end) return;
    const int np = t_end - tp < kTile ? static_cast<int>(t_end - tp) : kTile;
    constexpr int kKLines = (kKBytes + kStageLine - 1) / kStageLine, kVLines = (kVBytes + kStageLine - 1) / kStageLine;
    for (int i = sidx; i < np * (kKLines + kVLines); i += kStageThreads) {
      const int tt = i / (kKLines + kVLines), part = i - tt * (kKLines + kVLines);
      const int64_t slot = slot_of(tiles_on * kTile + tt);
      if (part < kKLines)
        prefetch_l2(kc + slot * kwidth + part * kStageLine);
      else
        prefetch_l2(vc + slot * vwidth + (part - kKLines) * kStageLine);
    }
    if constexpr (kDirect) {
      if (sidx < np && sidx % 8 == 0) {
        const int64_t slot = slot_of(tiles_on * kTile + sidx);
        prefetch_l2(k_scale + slot * kv_heads);
        prefetch_l2(v_scale + slot * kv_heads);
      }
    }
  }
  // The tile at tl (the next one) into the registers, and the ask ahead.
  __device__ __forceinline__ void read(int64_t tl) {
    const int n = t_end - tl < kTile ? static_cast<int>(t_end - tl) : kTile;
#pragma unroll
    for (int i = 0; i < kKP; ++i) {
      const int idx = sidx + i * kStageThreads;
      const int tt = idx / kKRow, c = idx - tt * kKRow;
      pk[i] = make_uint4(0u, 0u, 0u, 0u);
      pks[i] = 0.f;
      if (tt < n) {
        const int64_t slot = slot_of(tt);
        pk[i] = *reinterpret_cast<const uint4*>(kc + slot * kwidth + c * 16);
        if constexpr (kFp8 && !kDirect) pks[i] = k_scale[slot * kv_heads];
      }
    }
#pragma unroll
    for (int i = 0; i < kVP; ++i) {
      const int idx = sidx + i * kStageThreads;
      const int tt = idx / kVRow, c = idx - tt * kVRow;
      pv[i] = make_uint4(0u, 0u, 0u, 0u);
      pvs[i] = 0.f;
      if (tt < n) {
        const int64_t slot = slot_of(tt);
        pv[i] = *reinterpret_cast<const uint4*>(vc + slot * vwidth + c * 16);
        if constexpr (kFp8 && !kDirect) pvs[i] = v_scale[slot * kv_heads];
      }
    }
    if constexpr (kDirect) {
      if (sidx < n) {
        const int64_t slot = slot_of(sidx);
        pks[0] = k_scale[slot * kv_heads];
        pvs[0] = v_scale[slot * kv_heads];
      }
    }
    ask(tl + kStageAhead * kTile, kStageAhead);
    lo += kTile;
    if (lo >= block_tokens) {
      lo -= block_tokens;
      ++lb;
    }
  }
  // The registers' tile into a buffer: K [kTile][kKStride], V [kTile][kVStride],
  // and (kDirect) the tokens' K and V scales [kTile] each.
  __device__ __forceinline__ void store(uint16_t* kt, uint16_t* vt, float* ksc, float* vsc) const {
#pragma unroll
    for (int i = 0; i < kKP; ++i) {
      const int idx = sidx + i * kStageThreads;
      const int tt = idx / kKRow, c = idx - tt * kKRow;
      if constexpr (kFp8) {
        uint32_t words[8];
        if constexpr (kDirect)
          decode_fp8_piece_exact(pk[i], words);
        else
          decode_fp8_piece(pk[i], pks[i], words);
        uint4* dst = reinterpret_cast<uint4*>(kt + tt * kKStride + c * 16);
        dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
        dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
      } else {
        *reinterpret_cast<uint4*>(kt + tt * kKStride + c * 8) = pk[i];
      }
    }
#pragma unroll
    for (int i = 0; i < kVP; ++i) {
      const int idx = sidx + i * kStageThreads;
      const int tt = idx / kVRow, c = idx - tt * kVRow;
      if constexpr (kFp8) {
        uint32_t words[8];
        if constexpr (kDirect)
          decode_fp8_piece_exact(pv[i], words);
        else
          decode_fp8_piece(pv[i], pvs[i], words);
        uint4* dst = reinterpret_cast<uint4*>(vt + tt * kVStride + c * 16);
        dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
        dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
      } else {
        *reinterpret_cast<uint4*>(vt + tt * kVStride + c * 8) = pv[i];
      }
    }
    if constexpr (kDirect) {
      if (sidx < kTile) {
        ksc[sidx] = pks[0];
        vsc[sidx] = pvs[0];
      }
    }
  }
};

}  // namespace sink_tc
}  // namespace dgpp
