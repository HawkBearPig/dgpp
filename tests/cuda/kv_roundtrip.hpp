#pragma once

#include "models/kv_pool.hpp"

namespace kv_quality {

enum class Storage { Bf16, Fp8, RotatedBf16, Seal4 };

// Replace newly eligible BF16 rows of one paged KV plane, request zero.
// Keep the actual attention kernel and accumulation precision fixed.
void roundtrip(dgpp::KvCache cache, int dim, int first, int end, Storage storage, cudaStream_t stream);
int sink_tokens();
int sealed_end(int live);

}  // namespace kv_quality
