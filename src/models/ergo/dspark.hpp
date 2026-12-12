#pragma once
// Amazon's DSpark draft for Ergo (Amazon-FMR/Ergo-dspark) on the shared
// block-draft executor (models/dflash2/drafter.hpp). Five Qwen3-style
// decoder layers read the target's states after layers 1, 16, 31, 46 and
// 61 through one projection. A block of [anchor, masks] proposes one token
// a row, and a rank-256 Markov head and a confidence head finish each
// proposal. The checkpoint is bf16 and brings no embedding or output head:
// the draft uses the target's.
//
// The layers are sliding_attention layers, which the vendor's reference runs
// as decoder layers: a block's row reads the context before the block and the
// block's rows up to its own (DFlash2Config::block_causal).
//
// block_size in the checkpoint counts proposals. A request verifies at most
// kSpecRows rows, the pending token among them, so the draft proposes at
// most kSpecRows - 1 tokens a pass.
#include <string>

#include "models/dflash2/dflash2.hpp"

namespace dgpp {

DFlash2Config ergo_dspark_config(const minijson::Value& root);
DFlash2Config ergo_dspark_config_file(const std::string& path);
// This rank's device bytes of the draft's weights. fp8: the load-time
// conversion below.
// `rank`: that rank's slices, or the widest rank's when negative.
size_t ergo_dspark_weights_bytes(const DFlash2Config& cfg, int world, bool fp8 = false,
                                 int rank = -1);
// The successor matrix of the Markov head is kept for the rows of this
// rank's served vocabulary only, [vocab_begin, + vocab_count): a step reads
// no others. vocab_count 0: every row.
// The rank's slices: the q, k and v rows of its heads, the o columns, the
// gate and up rows and the down columns of its share of the MLP. The
// projection, the norms, the Markov matrices and the confidence head are
// whole on every rank.
// fp8 (engine.dflash_weights fp8): the layers' five matrices and the
// projection become e4m3 codes with one scale a 128 x 128 block, built from
// the checkpoint's bf16 at load. The norms, the Markov matrices, the
// confidence head and a bf16 copy of each layer's k and v rows (the product
// that writes the context's keys and values) stay bf16.
// A pack whose config names EXL3 widths (config.json "exl3") stores the five
// matrices of a layer and the projection as EXL3, the q, k and v rows as one
// matrix (layers.N.self_attn.qkv_proj). A rank keeps its slices of them as
// stored, and the context's keys and values come from the same k and v rows.
// A pack with its own head (draft_vocab_size rows, "draft_head", "d2t" and a
// successor matrix over the same rows) is served over those rows:
// vocab_begin and vocab_count then name head rows, not target ids.
DFlash2Weights load_ergo_dspark(const DFlash2Config& cfg, const std::string& directory, cudaStream_t stream, int rank,
                                int world, bool fp8 = false, int vocab_begin = 0, int vocab_count = 0);
// Minimal load for an expert-only rank (hybrid EP world): loads only `d2t`
// when the draft pack carries its own head so top-K merges produce target ids;
// zero device bytes otherwise.
size_t ergo_dspark_ep_only_weights_bytes(const DFlash2Config& cfg);
DFlash2Weights load_ergo_dspark_ep_only(const DFlash2Config& cfg, const std::string& directory, cudaStream_t stream);

}  // namespace dgpp
