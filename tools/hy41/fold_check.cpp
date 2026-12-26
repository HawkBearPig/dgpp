// Local functional check for the private TP4 graph overrides. Emulate three
// senders with real trailers, including one corrupt chunk crossing two rows.
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <new>

#include "common/cuda_check.hpp"
#include "fold_types.cuh"
#include "net/bus_kernel.hpp"

namespace {
using namespace dgpp::hy41;
using namespace dgpp::net;
constexpr int H = 3072, Max = 4*H, Chunks = (Max+kBusWriteChunkElems-1)/kBusWriteChunkElems;
constexpr int Stride = Chunks*kBusWriteChunkBytes;

void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

struct Outputs {
  B residual[4*Max], input[Max];
  float mixes[32], post[16];
};

struct State {
  B original[Max], delivery[Max], actual[Max], norm[H], next[H];
  float weights[8*4*H], base[8], scale[2];
  unsigned counts[4];
  FoldTimes times[4];
  Outputs initial, reference, test;
};

struct Host {
  BusAllReduceCtl cell;
  BusWriteBlockRecord records[kBusWriteMaxBlocks];
  alignas(128) B stage[Stride/2], reference[Stride/2];
  alignas(128) uint8_t remote[3][Stride];
};

void fill(State& s, Host& host) {
  std::mt19937 rng(7314);
  auto sample = [&] { return std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng); };
  auto bf = [&] { return B(std::bit_cast<uint32_t>(sample()) >> 16); };
  for (auto& v : s.weights) v = sample()*0.0625f;
  for (auto& v : s.scale) v = sample();
  for (auto& v : s.base) v = sample();
  for (auto& v : s.initial.post) v = sample();
  for (auto& v : s.initial.residual) v = bf();
  for (auto& v : s.original) v = bf();
  for (auto& v : s.norm) v = bf();
  for (auto& v : s.next) v = bf();
  for (auto& peer : host.remote) {
    for (unsigned c = 0; c < Chunks; ++c) {
      B words[kBusWriteChunkElems];
      std::generate_n(words, kBusWriteChunkElems, bf);
      uint8_t* dst = peer+c*kBusWriteChunkBytes;
      std::memcpy(dst, words, sizeof(words));
      const auto hash = bus_write_chunk_hash(1, c, words);
      const uint32_t trailer[] = {1, c};
      std::memcpy(dst+sizeof(words), &hash, sizeof(hash));
      std::memcpy(dst+sizeof(words)+sizeof(hash), trailer, sizeof(trailer));
    }
  }
}

void run(State& s, Host& host, int rows, int rank, bool handoff = false) {
  auto* cell = &host.cell;
  auto* rec = host.records;
  BusAllReduceGraphView view{};
  view.send_peers = 3;
  view.lanes_per_peer = 2;
  view.recv_views = 6;
  view.release_dependents = 1;
  view.stage_row_base = host.stage;
  view.stage_row_bytes = Stride;
  for (int i = 0; i < 6; ++i) {
    view.recv[i].write_ring = host.remote[i/2];
    view.recv[i].write_row_bytes = Stride;
  }
  auto reset = [&] {
    *cell = {};
    cell->gen_seq = 1;
    std::fill_n(rec, kBusWriteMaxBlocks, BusWriteBlockRecord{});
    std::fill_n(host.stage, Stride/2, B(0));
    s.test = s.initial;
    std::fill_n(s.actual, Max, B(0xffff));
  };
  unsigned elems = rows*H;
  const unsigned chunks = bus_write_chunks(elems), records = bus_write_blocks(chunks);
  uint64_t deadline = 1000000000;
  auto* src = s.original;
  auto* dst = s.actual;
  auto* tickets = s.counts;
  FoldInput q{{s.weights, s.base, s.scale}, s.norm, s.next, s.test.residual, s.test.input,
              s.test.mixes, s.test.post, 1.e-6f, 1.e-6f, 2.f, s.times};
  auto native = [&](const B* x, Outputs& y, bool gathered = false) {
    require(expand_collapse(q.hc, x, nullptr, q.norm, q.next_norm, y.residual, y.input,
                            y.mixes, y.post, rows, H, q.eps, q.hc_eps, q.magnitude, nullptr, gathered),
            "native shape rejected");
  };
  reset();
  s.reference = s.initial;
  DGPP_CUDA_OK(launch_bus_allreduce_write(view, rank, reinterpret_cast<__nv_bfloat16*>(src),
                 reinterpret_cast<__nv_bfloat16*>(s.delivery), elems, cell, rec, deadline, nullptr));
  native(s.delivery, s.reference);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  for (unsigned i = 0; i < records; ++i) require(!cell->write_failed[i], "native delivery failed");
  std::memcpy(host.reference, host.stage, Stride);
  void* args[] = {&view, &rank, &src, &dst, &elems, &cell, &rec, &deadline, &q};
  for (bool clocked : {false, true}) {
    for (int arm = 1; arm <= 5; ++arm) {
      if (handoff && (clocked || arm < 3)) continue;
      reset();
      DGPP_CUDA_OK(cudaLaunchKernel(hy41_fold_kernel(arm, clocked), rows, 1024, args, 0, nullptr));
      if (arm == 1) native(dst, s.test);
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      require(!std::memcmp(host.reference, host.stage, Stride), "staged send changed");
      require(!std::memcmp(dst, s.delivery, 2*elems), "sum changed");
      require(!std::memcmp(&s.reference, &s.test, sizeof(Outputs)), "fused residual changed");
      for (unsigned b = 0; b < kBusWriteMaxBlocks; ++b)
        require(rec[b].ready == (b < records) && rec[b].done == (b < records) &&
                !cell->write_failed[b], "invalid record coverage");

      if (handoff && arm != 5) continue;
      reset();
      auto* x = s.delivery;
      void* mix[] = {&q, &x, &tickets};
      DGPP_CUDA_OK(cudaLaunchKernel(hy41_split_kernel(arm, clocked), rows*(arm == 3 ? 4 : 8),
                                   256, mix, 0, nullptr));
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      require(!std::memcmp(&s.reference, &s.test, sizeof(Outputs)), "split residual changed");
      for (auto n : s.counts) require(n == 0, "unfinished row");
    }
  }
  // Random per-owner values distinguish physical [owner,row,768]
  // from [row,3072] for every width greater than one.
  reset();
  s.reference = s.initial;
  auto* gathered = s.original;
  native(gathered, s.reference, true);
  void* mix[] = {&q, &gathered, &tickets};
  DGPP_CUDA_OK(cudaLaunchKernel(hy41_split_kernel(6, false), rows*8, 256, mix, 0, nullptr));
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  require(!std::memcmp(&s.reference, &s.test, sizeof(Outputs)), "gathered residual changed");
  for (auto n : s.counts) require(n == 0, "unfinished gathered row");
  if (rank || handoff) return;
  deadline = 1;
  for (int arm = 1; arm <= 5; ++arm) {
    // The first row ends partway through chunk 12. No warp should
    // consume a stale generation or a torn chunk, even after an abort.
    for (int bad : {0, 1, 2}) {
      reset();
      constexpr unsigned cross = H/kBusWriteChunkElems;
      auto* chunk = host.remote[2]+cross*kBusWriteChunkBytes;
      const int index = bad == 0 ? 0 : (bad == 1 ? 504 : 508);
      chunk[index] ^= 1;
      DGPP_CUDA_OK(cudaLaunchKernel(hy41_fold_kernel(arm, false), rows, 1024, args, 0, nullptr));
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      chunk[index] ^= 1;
      for (unsigned b = 0; b < records; ++b)
        require(rec[b].ready == 1 && rec[b].done == 1 &&
                bool(cell->write_failed[b]) == (b%rows < 2), "incorrect failure scope");
      for (int j = 0; j < H*std::min(rows, 2); ++j)
        require(s.actual[j] == 0xffff, "delivered a failed row");
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  // A short shared-memory diagnostic for the three prefix handoffs
  // and the final split mixer under compute-sanitizer racecheck.
  const bool handoff = argc == 2 && !std::strcmp(argv[1], "--handoff");
  if (argc != 1 && !handoff) {
    std::fprintf(stderr, "usage: %s [--handoff]\n", argv[0]);
    return 2;
  }
  State* s = nullptr;
  Host* h = nullptr;
  DGPP_CUDA_OK(cudaMallocManaged(&s, sizeof(State)));
  DGPP_CUDA_OK(cudaMallocHost(&h, sizeof(Host)));
  new (s) State{};
  new (h) Host{};
  fill(*s, *h);
  if (handoff) {
    run(*s, *h, 1, 0, true);
  } else {
    for (int rows = 1; rows <= 4; ++rows)
      for (int rank = 0; rank < 4; ++rank) run(*s, *h, rows, rank);
  }
  DGPP_CUDA_OK(cudaFreeHost(h));
  DGPP_CUDA_OK(cudaFree(s));
  std::puts(handoff ? "One-row prefix handoffs and split mixer matched." :
                      "All four ranks and widths matched, including the clocked kernels. Fault checks passed.");
}
