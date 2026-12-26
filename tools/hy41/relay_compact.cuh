// Include inside dgpp::hy41, after expand_pairs in the private tile build.
namespace {

// Keep the usual eight-column expansion. As in hybrid_packed_narrow_kernel,
// let the compiler unroll the fragments but keep one sparse scan per fragment.
__device__ __forceinline__ uint4 relay_compact_pairs(
    uint32_t lo, uint32_t hi, uint32_t exp, uint32_t base7, int col,
    const uint32_t* __restrict__ esc, uint32_t eb, uint32_t ee) {
  uint4 v = expand_pairs(lo, hi, exp, base7, col, esc, 0, 0);
  const uint32_t escapes = exp & (exp >> 1) & (exp >> 2) & (exp >> 3) & 0x11111111u;
  if (!escapes || eb >= ee) return v;
#pragma unroll 1
  for (uint32_t u = eb; u < ee; ++u) {
    // Columns are absolute within the row. Unsigned differences below
    // the fragment wrap out of range. Patch only the literal halfword,
    // preserving an earlier escape in the other half of the same pair.
    const uint32_t item = esc[u], d = (item >> 16) - uint32_t(col);
    const uint32_t shift = (d & 1u) * 16, mask = ~(0xffffu << shift);
    const uint32_t bits = (item & 0xffffu) << shift;
    if (d / 2 == 0) v.x = (v.x & mask) | bits;
    if (d / 2 == 1) v.y = (v.y & mask) | bits;
    if (d / 2 == 2) v.z = (v.z & mask) | bits;
    if (d / 2 == 3) v.w = (v.w & mask) | bits;
  }
  return v;
}
}  // namespace
