#pragma once

// CollectiveBus shared layout and wire types (M5 deliverable 2, DESIGN §6).
//
// One QP per (peer, lane). Traffic on that QP in each direction is strictly
// {payload SEND, doorbell SEND} pairs, so every receive queue is
// type-predictable: a doorbell receive completion means the whole message
// landed (RC ordering delivers the payload CQE first).
//
// The credit grant travels the opposite direction as an unsignaled 64-byte
// RDMA WRITE into the sender's registered completion cells — the same
// pinned-flag visibility contract as the GPU acks, without consuming a
// receive work request or generating a CQE.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/flag_protocol_types.hpp"

// The write ring's geometry helpers are shared by the engine (host) and
// the kernel (device).
#if defined(__CUDACC__)
#define DGPP_BUS_HD __host__ __device__
#else
#define DGPP_BUS_HD
#endif

namespace dgpp::net {

// ---- work-request id codec ---------------------------------------------------
// CQEs carry no QP identity; the wr_id packs everything the poller needs.
//   bits  0..31  slot index within the pool
//   bits 32..39  pool kind (kPoolLatency / kPoolBulk)
//   bits 40..43  wr kind (kWrPayload / kWrDoorbell / kWrCredit)
//   bits 44..63  reserved
enum class BusPool : uint64_t { kLatency = 0, kBulk = 1 };
enum class BusWr : uint64_t { kPayload = 0, kDoorbell = 1, kCredit = 2, kWrite = 3 };

inline uint64_t bus_wr_id(BusPool pool, BusWr kind, uint32_t slot) {
  return (static_cast<uint64_t>(slot) & 0xffffffffULL) |
         (static_cast<uint64_t>(pool) << 32) |
         (static_cast<uint64_t>(kind) << 40);
}

inline uint32_t bus_wr_slot(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id & 0xffffffffULL);
}

inline BusPool bus_wr_pool(uint64_t wr_id) {
  return static_cast<BusPool>((wr_id >> 32) & 0xffULL);
}

inline BusWr bus_wr_kind(uint64_t wr_id) {
  return static_cast<BusWr>((wr_id >> 40) & 0xfULL);
}

// ---- message integrity -------------------------------------------------------
// The bus carries a 64-bit consumer result through the credit WRITE; it does
// not interpret it. The transport harness consumer folds payloads with this
// mixing function and the sender mirrors it — the same golden-ratio pair mix
// the flag protocol uses. Payload length must be a multiple of 8.
constexpr uint64_t kFoldMultiplier = 0x9E3779B97F4A7C15ULL;

// The positional fold: (word + position + 1) * golden-ratio, XOR-combined.
// The plain XOR-of-(w*M) canceled identical words — a uniform 4-word
// payload folded to 0 exactly like all-zeros, and the 2026-09-01 hunt
// watched a stale uniform payload pass a placement gate meant to catch it.
// The position mix breaks every uniform-cancel; the XOR combine keeps the
// result order-independent and bit-replicable on host and device (the
// kernels' strided partials XOR the same per-position contributions).
// Payload length must be a multiple of 8.
inline uint64_t bus_fold64(const uint64_t* words, size_t word_count) {
  uint64_t hash = 0;
  for (size_t i = 0; i < word_count; ++i)
    hash ^= (words[i] + i + 1) * kFoldMultiplier;
  return hash;
}

// ---- rendezvous exchange frame (little-endian) --------------------
// Full-mesh bring-up: every rank's frame lists its QP endpoints for every
// OTHER rank (peer entries ordered by peer rank ascending), so the listener
// (rank 0) can distribute everyone's frame to everyone — TP=4 needs no
// second rendezvous mechanism. Slot geometry must match on all sides; a
// mismatch is a config error reported over TCP with a legible reason
// before any QP transitions (roster precedent: bare closes hide bugs).
//
// header (32 bytes):
//   u32 magic | u8 version | u8 lane_count | u8 peer_count | u8 token_owned_graphs |
//   i32 rank | u32 lat_slots | u32 lat_slot_bytes | u32 bulk_slots |
//   u32 bulk_slot_bytes | u32 bulk_segment_stripes
// lane entry (48 bytes):
//   u32 qpn_lat | u32 psn_lat | u32 qpn_bulk | u32 psn_bulk |
//   u8 gid[16] | u32 rkey | u32 reserved | u64 slab_base

constexpr uint32_t kBusExchangeMagic = 0x53424744;  // 'DGBS' little-endian
constexpr uint32_t kBusTableMagic = 0x54424744;     // 'DGBT' little-endian
constexpr uint32_t kBusErrorMagic = 0x52424744;     // 'DGBR' little-endian
// Post-connect barrier frames (4 bytes each). Every rank reports ready once
// its QPs are RTS with the initial receives posted; rank 0 answers GO once
// it has every ready. Without this a fast rank's first RDMA WRITE can land
// on a peer QP that is still in INIT — the IB CM's RTR-before-RTU rule,
// re-learned the hard way (the 2026-09-02 seq-1 loopback wedge).
constexpr uint32_t kBusReadyMagic = 0x59424744;     // 'DGBY' little-endian
constexpr uint32_t kBusGoMagic = 0x4f424744;        // 'DGBO' little-endian
// Version 2 includes a final u32 in collective placement hashes. Reject
// older peers before they can disagree on the visibility gate. Version 3
// (2026-10-19) appends the write ring to the slab layout.
// Version 5 agrees the bulk segment shape and whether token-owned graph nodes are enabled.
// Version 6 stripes a gather of one run per rank within the sender's run.
// Version 7 carries each endpoint's relay queue pair.
constexpr uint8_t kBusExchangeVersion = 7;
constexpr size_t kBusExchangeHeaderBytes = 32;
constexpr size_t kBusExchangeLaneBytes = 48;
constexpr size_t kBusMaxLanes = 2;
constexpr size_t kBusMaxPeers = 5;  // a world of six
constexpr size_t kBusMaxExchangeBytes =
    kBusExchangeHeaderBytes +
    kBusMaxPeers * kBusMaxLanes * kBusExchangeLaneBytes;

// Per-lane identity of one endpoint: everything the peer needs to
// transition its QPs to RTR and to address our completion cells with RDMA
// WRITEs. Each pool has its own QP so every receive queue stays
// type-predictable — one QP per (peer, lane, pool) keeps latency and bulk
// traffic from consuming each other's differently-sized receive buffers.
struct BusLaneEndpoint {
  uint32_t qpn_lat = 0;
  uint32_t psn_lat = 0x1234;
  uint32_t qpn_bulk = 0;
  uint32_t psn_bulk = 0x1234;
  uint8_t gid[16] = {};
  uint32_t rkey = 0;
  uint64_t slab_base = 0;  // NIC-visible address of our pinned slab
  // A queue pair on this device through which the peer can hand us bulk
  // traffic for another rank (BulkRelay), or 0.
  uint32_t relay_qpn = 0;
};

// One rank's full endpoint set. `peers[peer_index][lane]` where peer_index
// is the position of the peer rank among all ranks except ours, ascending.
struct BusRankExchange {
  int32_t rank = -1;
  uint8_t lane_count = 0;
  uint8_t peer_count = 0;
  uint32_t lat_slots = 0;
  uint32_t lat_slot_bytes = 0;
  uint32_t bulk_slots = 0;
  uint32_t bulk_slot_bytes = 0;
  uint32_t bulk_segment_stripes = 0;
  bool token_owned_graphs = false;
  BusLaneEndpoint peers[kBusMaxPeers][kBusMaxLanes] = {};
};

// Position of `my_rank` among the peers listed in `peer_rank`'s exchange
// frame (all ranks except `peer_rank`, ascending). The peer's entry for us
// sits at this index in its table.
inline size_t bus_peer_index(int my_rank, int peer_rank) {
  return static_cast<size_t>(my_rank > peer_rank ? my_rank - 1 : my_rank);
}

// True when some rank of `table` reaches its peers through more than one
// device. That is how nodes cabled to each other without a switch look
// (BusOptions::peer_devices). An endpoint carries the GID of the device it
// sits on, and behind a switch a rank's lane has one GID for every peer.
inline bool bus_world_is_split(const BusRankExchange* table, size_t world) {
  for (size_t r = 0; r < world; ++r)
    for (size_t l = 0; l < table[r].lane_count && l < kBusMaxLanes; ++l)
      for (size_t p = 1; p + 1 < world && p < kBusMaxPeers; ++p)
        if (std::memcmp(table[r].peers[p][l].gid, table[r].peers[0][l].gid, 16) != 0) return true;
  return false;
}

// The rank whose host passes on the bulk traffic of ranks a and b on `lane`
// (BulkRelay), or -1 when their bulk queue pairs meet directly. Only a ring
// of four with both lanes on every cable relays. The rank in between is the
// one that both reach through the device they use for each other. A world
// that offers no relay queue pairs has none.
inline int bus_relay_rank(const BusRankExchange* table, size_t world, int a, int b, size_t lane) {
  if (world != 4 || a < 0 || a >= 4 || b < 0 || b >= 4 || a == b || lane >= 2) return -1;
  for (size_t r = 0; r < world; ++r)
    if (table[r].lane_count != 2) return -1;

  // A single pair can look like a two-hop route on a chain or behind a
  // switch with a peer override. Require the same two disjoint opposite
  // pairs on both lanes. At each end the neighbours use distinct ports,
  // and the route to the far end must select the same neighbour.
  int other[2], count = 0;
  for (int r = 0; r < 4; ++r)
    if (r != a && r != b) other[count++] = r;
  int via = -1;
  for (size_t l = 0; l < 2; ++l) {
    const auto end = [&](int from, int to) -> const BusLaneEndpoint& {
      return table[from].peers[bus_peer_index(to, from)][l];
    };
    const auto hop = [&](int from, int far, int left, int right) {
      const auto* gid = end(from, far).gid;
      const bool first = std::memcmp(gid, end(from, left).gid, 16) == 0;
      const bool second = std::memcmp(gid, end(from, right).gid, 16) == 0;
      if (first == second) return -1;
      return first ? left : right;
    };
    const auto middle = [&](int x, int y, int left, int right) {
      const int m = hop(x, y, left, right);
      if (m < 0 || m != hop(y, x, left, right) || !end(m, x).relay_qpn || !end(m, y).relay_qpn) return -1;
      return m;
    };
    const int m = middle(a, b, other[0], other[1]);
    if (m < 0 || middle(other[0], other[1], a, b) < 0) return -1;
    if (l == lane) via = m;
  }
  return via;
}

// The most peers that one device of one rank carries, read off the
// rendezvous table: a rank's endpoints with the same GID sit on the same
// device. Behind a switch that is every peer. Nodes cabled to each other
// spread their peers over two ports: an end node of a chain of four still
// has all three behind one port, and on a ring of four no port has more
// than two.
inline size_t bus_busiest_device_peers(const BusRankExchange* table, size_t world) {
  size_t busiest = 0;
  for (size_t r = 0; r < world; ++r)
    for (size_t l = 0; l < table[r].lane_count && l < kBusMaxLanes; ++l)
      for (size_t p = 0; p + 1 < world && p < kBusMaxPeers; ++p) {
        size_t same = 0;
        for (size_t q = 0; q + 1 < world && q < kBusMaxPeers; ++q)
          if (std::memcmp(table[r].peers[q][l].gid, table[r].peers[p][l].gid, 16) == 0) ++same;
        if (same > busiest) busiest = same;
      }
  return busiest;
}

// The bulk pace derived from a port rate, in Gb/s a queue pair: all of a
// port's inbound queue pairs at the cap stay under 85 % of its rate. Behind
// a switch a port takes (world - 1) x lanes of them, and `split_peers` is 0.
// In a split world (bus_world_is_split) a node sends from both of its ports
// at once and only a card's forwarding queues stand between the senders and
// one PCIe function, which carries one of the port's kBusMaxLanes shares.
// On a chain of four (`split_peers == 3`) an end port carries three peers
// (28.3 Gb/s on a 200 Gb/s link, matching two lanes behind a switch). On an
// open chain of five or more (`split_peers >= world - 1`), the busiest cable
// carries the bisection cut `floor(W/2) * ceil(W/2)` (six QPs per direction
// on five Sparks, 14.2 Gb/s). On a closed ring with symmetric shortest
// paths, at most d pairs at distance d cross a cable in each direction.
// Summing up to k = split_peers gives k * (k + 1) / 2, allowing either
// route for each opposite pair. That is three on rings of four or five
// (28.3 Gb/s) and six on a ring of six (14.2 Gb/s). A device with a single
// peer paces as one of two. A second lane adds as many queue pairs again to
// each cable and the other function's share of the port, so the pace is the
// same with one lane or two, whichever way each lane goes round the ring.
inline double bus_derived_bulk_pace_gbps(double port_gbps, int world, size_t lanes, size_t split_peers) {
  size_t split_cut = split_peers > 2 ? split_peers : 2;
  if (world >= 4 && split_peers >= 2 && split_peers < static_cast<size_t>(world - 1)) {
    split_cut = split_peers * (split_peers + 1) / 2;
  } else if (world >= 5 && split_peers >= static_cast<size_t>(world - 1)) {
    split_cut = static_cast<size_t>((world / 2) * ((world + 1) / 2));
  }
  const size_t inbound = split_peers > 0 ? kBusMaxLanes * split_cut
                                         : static_cast<size_t>(world - 1) * lanes;
  return port_gbps / static_cast<double>(inbound) * 0.85;
}

size_t bus_rank_exchange_encode(const BusRankExchange& in, uint8_t* out,
                                size_t cap);
bool bus_rank_exchange_decode(const uint8_t* in, size_t len,
                              BusRankExchange* out);

// ---- slab layout --------------------------------------------------------------
// One pinned allocation per (peer, lane), registered as one MR with remote
// write enabled. Both roles (send structures and receive structures) live in
// it; the peer's credit WRITEs target our completion cells, whose address it
// computes from our slab_base plus these offsets — identical layout constants
// on both sides, versioned by the exchange frame.
//
//   [ send slots: lat (bytes+doorbell) | bulk (bytes+doorbell) ]
//   [ completion cells: lat | bulk ]          <- peer credit WRITEs land here
//   [ recv payload slots: lat | bulk ]        <- receive WRs target these
//   [ recv doorbell cells: lat | bulk ]
//   [ ack cells: lat | bulk ]                 <- consumer kernel publishes
//   [ credit staging: lat | bulk ]            <- our credit WRITE sources
//   [ control cell ]                          <- orderly kernel stop
//   [ write ring: kBusWriteRing rows ]        <- the peer's collective rows
//                                                land here by RDMA WRITE
//   [ write flags: kBusWriteRing rows ]       <- the peer's arrival flags for
//                                                each row's parts (the flag
//                                                transport)
//
// The write ring (2026-10-19, the one-sided latency transport): the
// decode step's collectives no longer travel as SEND pairs claimed through
// door cells, acked and credited. The sender's kernel lays its row out in
// 512-byte CHUNKS — 31 lanes of 16 bytes of bf16 (248 elements) and one
// trailer lane {hash, generation, chunk} — the engine RDMA-WRITEs the row
// into every peer's ring at row (generation - 1) % kBusWriteRing, and the
// receiving kernel folds the chunks as they prove: a chunk is consumed
// the moment its 16-byte trailer's generation matches and its hash folds
// from the 31 data lanes as read. No ordering is assumed between the NIC's
// writes of different 16-byte units (the fabric showed a 64-byte line's
// last unit visible before its first, 2026-10-19); a torn chunk fails its
// hash and is re-read. The warps poll at a gentle cadence (the poll is
// the data read): on this fabric a NIC write's one-way latency grows with
// the GPU's poll rate on its destination, whatever each poll reads. Ring reuse needs no credit: a rank starts
// generation g + kBusWriteRing only after its generation g + 1 completed,
// which needed every peer's g + 1 row, which every peer wrote only after
// finishing generation g — so every peer has consumed row g by then
// (kBusWriteRing >= 2 suffices; the depth is slack).

struct BusSlabLayout {
  size_t lat_slots = 0;
  size_t lat_slot_bytes = 0;
  size_t bulk_slots = 0;
  size_t bulk_slot_bytes = 0;

  size_t total_bytes = 0;
  // Offsets from slab base (all multiples of 64).
  size_t send_slots_off = 0;    // per slot: payload then 64B doorbell
  size_t completion_off = 0;    // one 64B cell per slot, latency pool first
  size_t recv_payload_off = 0;  // slot-strided by pool
  size_t recv_doorbell_off = 0;
  size_t ack_off = 0;
  size_t credit_staging_off = 0;
  size_t control_off = 0;
  size_t write_ring_off = 0;   // kBusWriteRing rows of write_row_bytes
  size_t write_row_bytes = 0;  // bus_write_row_bytes(lat_slot_bytes)
  size_t write_flag_off = 0;   // kBusWriteRing rows of kBusFlagMaxParts flag cells, kBusWriteFlagStride apart

  size_t pool_slots(BusPool pool) const {
    return pool == BusPool::kLatency ? lat_slots : bulk_slots;
  }
  size_t pool_slot_bytes(BusPool pool) const {
    return pool == BusPool::kLatency ? lat_slot_bytes : bulk_slot_bytes;
  }
  // Address helpers. `base` is the slab start; every structure is 64B aligned.
  uint8_t* send_payload(uint8_t* base, BusPool pool, uint32_t slot) const;
  StartSlot* send_doorbell(uint8_t* base, BusPool pool, uint32_t slot) const;
  uint8_t* completion_cell(uint8_t* base, BusPool pool, uint32_t slot) const;
  uint8_t* recv_payload(uint8_t* base, BusPool pool, uint32_t slot) const;
  StartSlot* recv_doorbell(uint8_t* base, BusPool pool, uint32_t slot) const;
  FlagAck* ack_cell(uint8_t* base, BusPool pool, uint32_t slot) const;
  uint8_t* credit_staging(uint8_t* base, BusPool pool, uint32_t slot) const;
  StartSlot* control_cell(uint8_t* base) const;
  uint8_t* write_row(uint8_t* base, uint32_t row) const;
  uint8_t* write_flag(uint8_t* base, uint32_t row, uint32_t part) const;

  // Remote completion-cell address for pool/slot, given the peer's slab base
  // (both sides use the same layout, so the peer computes ours identically).
  uint64_t completion_remote_addr(uint64_t peer_slab_base, BusPool pool,
                                  uint32_t slot) const;
  // The peer's write-ring row our collective WRITE for `row` targets.
  uint64_t write_row_remote_addr(uint64_t peer_slab_base, uint32_t row) const;
  // The peer's flag cell for part `part` of `row` (the flag transport).
  uint64_t write_flag_remote_addr(uint64_t peer_slab_base, uint32_t row, uint32_t part) const;
};

// The write ring's geometry (see the slab layout above).
constexpr uint32_t kBusWriteRing = 8;           // rows per (peer, lane) slab
constexpr uint32_t kBusWriteChunkBytes = 512;   // one warp: 32 lanes x 16 bytes
constexpr uint32_t kBusWriteChunkElems = 248;   // 31 data lanes x 8 bf16
constexpr uint32_t kBusWriteDataLanes = 31;     // lane 31 carries the trailer
DGPP_BUS_HD inline uint32_t bus_write_chunks(size_t bf16_elems) {
  return static_cast<uint32_t>((bf16_elems + kBusWriteChunkElems - 1) / kBusWriteChunkElems);
}
// The chunked row for a payload of `payload_bytes` (a latency slot): every
// row of the ring and every staging row is this long.
inline size_t bus_write_row_bytes(size_t payload_bytes) {
  return static_cast<size_t>(bus_write_chunks(payload_bytes / 2)) * kBusWriteChunkBytes;
}

// Contiguous token owners. Edge chunks may be delivered to two owners so both
// can prove the whole 512-byte payload. Only the owner's BF16 elements are used.
struct BusTokenPartition {
  uint32_t width = 0;  // BF16 elements per token, zero for a replicated fold
  bool gather = false;
  // Used by the first half of a two-stage write reduction. Split the
  // destination's own interval across both rails, including edge chunks
  // in both adjacent destinations when a boundary cuts through a chunk.
  bool stripe_owner = false;
  // An activation exchange has one equally sized run per rank. In this
  // case each sender numbers its chunks from zero in its own receive
  // ring at the peer. Both lanes can then carry that sender's data.
  bool one_run_each(uint32_t elems, int world) const {
    return gather && width && static_cast<uint64_t>(width) * world == elems;
  }
  DGPP_BUS_HD uint32_t rank_elems(uint32_t elems, uint32_t world) const {
    return ((elems / width + world - 1) / world) * width;
  }
  DGPP_BUS_HD void clip(uint32_t elems, int world, int rank, uint32_t& begin, uint32_t& end) const {
    if (!width) return;
    if (!elems) { end = begin; return; }
    const uint32_t stride = rank_elems(elems, world);
    if (static_cast<uint32_t>(rank) > (elems - 1) / stride) {
      end = begin;
      return;
    }
    const uint32_t first = static_cast<uint32_t>(rank) * stride;
    const uint32_t last = elems - first < stride ? elems : first + stride;
    const uint32_t lo = first / kBusWriteChunkElems;
    const uint32_t hi = 1 + (last - 1) / kBusWriteChunkElems;
    if (lo > begin) begin = lo;
    if (hi < end) end = hi;
  }
  DGPP_BUS_HD uint32_t owner_midpoint(uint32_t elems, int rank, uint32_t& lo, uint32_t& hi) const {
    lo = 0;
    hi = bus_write_chunks(elems);
    clip(elems, 4, rank, lo, hi);
    return lo + (hi - lo + 1) / 2;
  }
  DGPP_BUS_HD void owner_rail(uint32_t elems, int rank, int rail, uint32_t& lo, uint32_t& hi) const {
    const uint32_t mid = owner_midpoint(elems, rank, lo, hi);
    if (rail == 0)
      hi = mid;
    else
      lo = mid;
  }
};
// Lane striping (2026-10-19): with two lanes (the Spark's two PCIe
// functions of one port) a row's chunks split into contiguous runs, run
// l written through lane l's queue pair into the peer's lane-l slab ring
// at the chunks' own offsets — the DMA of a row then crosses both x4
// links. [begin, end) of lane `lane`'s run; empty runs are legal.
DGPP_BUS_HD inline void bus_write_lane_run(uint32_t chunks, int lanes, int lane,
                                                   uint32_t* begin, uint32_t* end) {
  const uint32_t per = (chunks + static_cast<uint32_t>(lanes) - 1) / static_cast<uint32_t>(lanes);
  const uint32_t b = per * static_cast<uint32_t>(lane);
  *begin = b < chunks ? b : chunks;
  const uint32_t e = b + per;
  *end = e < chunks ? e : chunks;
}
// The write kernel's grid for a row (the engine waits for every block's
// ready bit): eight warps a block, one chunk round per warp when the row
// is short, at most 32 blocks.
constexpr uint32_t kBusWriteWarpsPerBlock = 8;
constexpr uint32_t kBusWriteMaxBlocks = 16;
DGPP_BUS_HD inline uint32_t bus_write_blocks(uint32_t chunks) {
  uint32_t blocks = (chunks + kBusWriteWarpsPerBlock - 1) / kBusWriteWarpsPerBlock;
  if (blocks == 0) blocks = 1;
  return blocks > kBusWriteMaxBlocks ? kBusWriteMaxBlocks : blocks;
}
// The flag transport's grid and arrival flags (collective_bus.hpp,
// BusLatencyTransport::kFlag). The grid is sixteen warps a block and one
// block for each 16 KiB of payload, rounded up to a power of two, at most
// eight (sixteen blocks of eight warps landed a 147 KiB row 7 us later:
// every block has its own polling threads).
//
// A lane's run of a row travels in PARTS, each a WRITE with its own flag
// behind it on the same queue pair, so the receiver reads, proves and folds
// a part while the next ones are still on the wire. Each lane slab carries
// kBusFlagMaxParts flag cells a ring row; the sender writes the generation
// into part s's cell and one thread a (peer, lane) of each block waits on it.
constexpr uint32_t kBusFlagWarpsPerBlock = 16;
constexpr uint32_t kBusFlagMaxBlocks = 8;
constexpr uint32_t kBusFlagBlockElems = 8192;
constexpr uint32_t kBusFlagMaxParts = 4;
constexpr uint32_t kBusFlagPartChunks = 32;    // the shortest part worth its own flag (16 KiB)
constexpr uint32_t kBusWriteFlagStride = 128;  // bytes between flag cells
constexpr uint32_t kBusWriteFlagBytes = 16;    // {generation, ~generation, 0, 0}
DGPP_BUS_HD inline uint32_t bus_flag_blocks(uint32_t elems) {
  const uint32_t need = (elems + kBusFlagBlockElems - 1) / kBusFlagBlockElems;
  uint32_t blocks = 1;
  while (blocks < need && blocks < kBusFlagMaxBlocks) blocks <<= 1;
  return blocks;
}
// The parts of a lane's run of `run_chunks` chunks, and each part's length
// (the last may be shorter): part s is chunks [begin + s * len, begin + (s + 1) * len)
// of the run, and chunk c of the run is in part (c - begin) / len.
DGPP_BUS_HD inline uint32_t bus_flag_parts(uint32_t run_chunks) {
  const uint32_t parts = run_chunks / kBusFlagPartChunks;
  return parts == 0 ? 1 : parts > kBusFlagMaxParts ? kBusFlagMaxParts : parts;
}
DGPP_BUS_HD inline uint32_t bus_flag_part_chunks(uint32_t run_chunks) {
  const uint32_t parts = bus_flag_parts(run_chunks);
  const uint32_t len = (run_chunks + parts - 1) / parts;
  return len == 0 ? 1 : len;
}
DGPP_BUS_HD inline int bus_write_lane_of(uint32_t chunks, int lanes, uint32_t chunk) {
  const uint32_t per = (chunks + static_cast<uint32_t>(lanes) - 1) / static_cast<uint32_t>(lanes);
  return static_cast<int>(chunk / per);
}

// Derived geometry from raw counts; returns false when the counts are not
// usable (zero slots, slot bytes not a multiple of 64 or below the doorbell
// size). One layout object is shared by every lane so slot math is identical
// on both endpoints.
bool bus_slab_layout(size_t lat_slots, size_t lat_slot_bytes, size_t bulk_slots,
                     size_t bulk_slot_bytes, BusSlabLayout* out);

// A latency row that puts at least this much on a lane goes to an opposite
// node through the relay, a shorter one through the card. The card is 5 to
// 10 us faster, but its queue holds 64 KiB, and rows that meet there lose
// frames that RDMA has to send again. Decode with one, four and eight streams
// is equally fast with 24, 40 and 56 KiB here, and slower from 72 KiB on.
constexpr size_t kBusRelayRowBytes = 40 * 1024;
// The shortest piece a relayed row travels in: the relay sends the first ones
// on while the rest arrive.
constexpr uint32_t kBusRelayPieceBytes = 32 * 1024;
constexpr uint32_t kBusRelayPiecesPerPart = 8;
// The piece length for a row of `bytes`: about eight pieces, at most one relay
// slot each.
inline uint32_t bus_relay_piece(uint32_t bytes, uint32_t slot_bytes) {
  const uint32_t eighth = (bytes / kBusRelayPiecesPerPart + 4095) / 4096 * 4096;
  const uint32_t piece = eighth > kBusRelayPieceBytes ? eighth : kBusRelayPieceBytes;
  return piece < slot_bytes ? piece : slot_bytes;
}

// Every piece posts a payload and a descriptor. Only the final descriptor
// of a part signals, and the engine polls after the whole row. Reserve room
// for the bulk window and a full write ring. A part needs at most eight
// pieces unless capped by the slot size. Charging eight per part plus one
// per full slot of row data bounds both cases, including partial flags.
inline size_t bus_relay_row_limit(size_t slot_bytes, size_t bulk_slots, int qp_depth) {
  const size_t pairs = qp_depth > 0 ? static_cast<size_t>(qp_depth) / 2 : 0;
  if (pairs <= bulk_slots) return 0;
  const size_t pieces = (pairs - bulk_slots) / kBusWriteRing;
  constexpr size_t allowance = kBusRelayPiecesPerPart * kBusFlagMaxParts;
  return pieces > allowance ? (pieces - allowance) * slot_bytes : 0;
}

// What a relay is to do with a piece of a latency row it received (BulkRelay):
// the WRITEs the sender would have posted to the destination itself. It
// travels where a bulk pair has its doorbell, marked by immediate data.
struct alignas(64) BusRelayRow {
  uint32_t flag[4] = {};         // the arrival flag's cell (kBusWriteFlagBytes)
  uint64_t remote_addr = 0;      // where the piece goes in the destination's slab
  uint64_t flag_remote_addr = 0; // where the flag goes behind it, or 0 for none
  uint32_t rkey = 0;             // the destination slab's key
};
static_assert(sizeof(BusRelayRow) == 64 && sizeof(BusRelayRow::flag) == kBusWriteFlagBytes);

// The credit record that travels in the RDMA WRITE. Fields are published in
// order (hash, slot) with `seq` last, so a reader that acquire-loads `seq`
// sees a coherent cell — the same publish-last discipline as FlagAck.
// `seq` must equal the generation the sender posted into that slot;
// anything else is a protocol error surfaced loudly. `hash` is the
// consumer's result, opaque to the bus.
struct alignas(64) BusCredit {
  uint64_t hash = 0;
  uint32_t slot = 0;
  uint32_t seq = 0;
  uint32_t pad[10];
};
static_assert(sizeof(BusCredit) == 64, "BusCredit must occupy one cache line");

}  // namespace dgpp::net
