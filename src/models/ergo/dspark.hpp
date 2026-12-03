#pragma once
// Amazon's DSpark draft for Ergo (Amazon-FMR/Ergo-dspark) on the shared
// block-draft executor (models/dflash2/drafter.hpp). Five Qwen3-style
// decoder layers read the target's states after layers 1, 16, 31, 46 and
// 61 through one projection. A block of [anchor, masks] proposes one token
// a row, and a rank-256 Markov head and a confidence head finish each
// proposal. The checkpoint is bf16 and brings no embedding or output head:
// the draft uses the target's.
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
size_t ergo_dspark_weights_bytes(const DFlash2Config& cfg, int world, bool fp8 = false);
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
DFlash2Weights load_ergo_dspark(const DFlash2Config& cfg, const std::string& directory, cudaStream_t stream, int rank,
                                int world, bool fp8 = false, int vocab_begin = 0, int vocab_count = 0);

}  // namespace dgpp
