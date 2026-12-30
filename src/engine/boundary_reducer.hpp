#pragma once
#include <cstddef>
#include <cstdint>

namespace dgpp {

// M5 tensor-parallel block-boundary interface (DESIGN §5.1): folds a partial
// hidden activation [rows, hidden] bf16 into its replicated value, in
// place. Called after the attention output projection and after the
// FFN/MoE — the two row-parallel sites whose local sums are partial —
// always with the producing kernels already quiesced on the model stream.
// world=1 constructs the model without a reducer and the interface is skipped.
struct BoundaryReducer {
  virtual ~BoundaryReducer() = default;

  // Optional staging interface (the §6.3 evolution): hands the producing GEMM
  // a pinned, device-writable destination for the boundary partial so the
  // collective sends it straight from there (no device→slot staging copy).
  // Returns nullptr when the shape does not fit (rows*hidden above the
  // latency slot — prefill-sized boundaries stay on the device path) or
  // when the transport has no pre-stage support. The returned pointer is
  // consumed by the following reduce() call.
  virtual uint16_t* stage(int /*rows*/, int /*hidden*/) { return nullptr; }

  virtual void reduce(uint16_t* partial, int rows, int hidden) = 0;

  // One recorded reduce-scatter of contiguous token rows, or their dissemination after the owner combines them.
  virtual bool can_partition_tokens(int /*extra_graph_nodes*/) const { return false; }
  // token_partition(buffer, world, width, true) gathers one equal run per rank.
  virtual bool can_gather_thirds() const { return false; }
  virtual bool can_gather_quarters() const { return false; }
  virtual bool token_partition(uint16_t*, int, int, bool) { return false; }

  // Opt in at a boundary whose next kernel can load immutable weights
  // while the exchange runs. It must wait before reading the result.
  // Eager reducers and transports without PDL keep the regular ordering.
  virtual void reduce_with_preload(uint16_t* partial, int rows, int hidden) {
    reduce(partial, rows, hidden);
  }
  virtual bool gather_with_preload(uint16_t* buffer, int rows, int width) {
    return token_partition(buffer, rows, width, true);
  }

  // A synchronous bulk reducer whose reduce-scatter and all-gather
  // have the same owners. The caller settles outstanding folds and
  // waits for the producing event before each exchange. Work queued
  // after that event on unrelated rows can continue on the model stream.
  virtual BoundaryReducer* prefill_shards() { return nullptr; }

  // An all-gather of `units` units of unit_elems bf16: on entry a rank holds
  // the units it owns, on return every rank holds all of them, bit for bit.
  // gather_owner() names a unit's owner. The default deal is `world` equal
  // contiguous runs in rank order (units a multiple of world), and
  // gather_dealt() says when the reducer's gather deals a shape otherwise,
  // so the caller lays its units out by gather_owner(). all_gather() false:
  // the shape has no gather form here. The caller then folds the buffer
  // with zeros in the units it does not own, which gives the same bits for
  // values a sum with zero leaves alone.
  virtual bool gather_dealt(int /*units*/, size_t /*unit_elems*/) const { return false; }
  virtual int gather_owner(int unit, int units, size_t /*unit_elems*/, int world) const {
    return unit / (units / world);
  }
  virtual bool all_gather(uint16_t*, int /*units*/, size_t /*unit_elems*/) { return false; }

  // Gather a shorter representation using the original row ownership.
  // Both widths count 16-bit words. The payload is copied byte for byte.
  virtual bool all_gather_packed(uint16_t*, int /*units*/, size_t /*unit_elems*/, size_t /*packed_elems*/) {
    return false;
  }

  // A rider: `elems` more bf16 elements folded by the SAME collective as the
  // staged partial, for a small payload that would otherwise be a collective
  // of its own behind it (the runtime adapter's rank-space rows: a second
  // round trip a boundary, 21 us on four nodes). rider() returns where to
  // write them, directly behind the partial, or nullptr when the transport
  // or its slot cannot carry them. reduce_with_rider() then folds the two as
  // one message. Element for element it is the same sum as two collectives.
  // The kernel the caller launches behind reduce_with_rider() may run its
  // preamble (kernels/pdl.cuh) beside the collective: it consumes the rider.
  virtual uint16_t* rider(const uint16_t* /*partial*/, int /*rows*/, int /*hidden*/, size_t /*elems*/) {
    return nullptr;
  }
  virtual void reduce_with_rider(uint16_t* partial, int rows, int hidden, size_t /*rider_elems*/) {
    reduce(partial, rows, hidden);
  }

  // The stream-ordered form (2026-09-14, plan D9): reduce() launches the
  // fold on the model's stream after the producing kernels — the model
  // skips its host drain before the call — and settle() (once per pass,
  // before the host reads results) waits for the transport's verdict.
  // bind_stream() gives the reducer the model's stream (the model calls
  // it at construction). The defaults are the host-driven contract.
  virtual bool stream_ordered() const { return false; }
  virtual void bind_stream(void* /*cudaStream_t*/) {}
  virtual void settle() {}

  // The asynchronous form of a prefill-class fold (2026-09-19, the fold
  // overlap): begin_async() submits the fold of partial[rows, hidden] and
  // returns at once — these rows' producing kernels are quiesced, and the
  // caller may enqueue and run OTHER rows' work on its stream meanwhile —
  // and end_async() waits for it. One fold outstanding at a time. False
  // from begin_async(): this shape or transport folds synchronously only
  // (nothing was submitted; call reduce()).
  virtual bool begin_async(uint16_t* /*partial*/, int /*rows*/, int /*hidden*/) { return false; }
  virtual void end_async() {}
  // begin_async behind an EVENT (2026-10-18): the rows' producing kernels
  // are ordered before `ready` (a cudaEvent_t the caller recorded on its
  // stream), and the caller has already enqueued other rows' work behind
  // them — the implementation waits for the event, not the stream, so the
  // GPU keeps that work while the host submits the fold. The default folds
  // nothing (false): the caller drains and calls begin_async().
  virtual bool begin_async_after(uint16_t* /*partial*/, int /*rows*/, int /*hidden*/, void* /*ready*/) { return false; }

  // The reduce-scatter form of a prefill-class fold, for a caller that
  // finishes its work on each unit where the whole sum is and shares the
  // smaller result with reduce(): partial[units, unit_elems] ends complete
  // on the rank that owns a unit and keeps this rank's partial elsewhere.
  // The wire carries the buffer once, not twice. False: this transport or
  // shape has no such form and nothing was done (call reduce()). The
  // producing kernels are quiesced, as for reduce().
  virtual bool reduce_scatter(uint16_t* /*partial*/, int /*units*/, size_t /*unit_elems*/) { return false; }
  // Whether this rank owns unit `unit` of `units` after reduce_scatter().
  virtual bool owns_unit(int /*unit*/, int /*units*/, size_t /*unit_elems*/) const { return true; }

  // Measurement interface (2026-09-09, the Qwen plan's Q0): one extra collective
  // of `rows x cols` bf16 over a scratch buffer nobody reads, issued right
  // after a boundary fold — the shape and position of the all-reduce a
  // sliced GR gate would add per site. Default: nothing. Implementations
  // clamp the element count to their latency slot.
  virtual void probe(int /*rows*/, int /*cols*/) {}
};

}  // namespace dgpp
