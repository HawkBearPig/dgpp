// TP4 write transport diagnostics with 217 plain or 239 speculative
// collectives per graph. Record on the engine thread. Format at shutdown.
#pragma once

#include <cstdio>
#include <ctime>
#include <vector>

#include "net/bus_kernel.hpp"

namespace dgpp::net::trace {

inline uint64_t host_ns() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

struct Calibration {
  uint64_t host;
  int64_t low, high;
};
Calibration calibrate();

struct Recorder {
  struct Entry {
    uint64_t window, gen;
    int node, op, elems;
    uint64_t start, stage, done, ready;
    uint64_t post[6], observed[6];
  };
  std::vector<Calibration> clocks;
  std::vector<Entry> log;
  uint64_t ready = 0, post[6]{};

  void init() {
    // Pre-fault the buffer outside the measured interval.
    log.resize(239 * 180);
    log.clear();
    clocks.reserve(180);
    clocks.push_back(calibrate());
  }
  void anchor() { clocks.push_back(calibrate()); }
  void begin() {
    for (auto& t : post) t = 0;
    ready = host_ns();
  }
  void posted(int p, int l) {
    if (p < 3 && l < 2) post[p * 2 + l] = host_ns();
  }
  void finish(uint64_t window, int node, const BusAllReduceCtl& c, const BusWriteBlockRecord* recs,
              int elems, bool gather, bool trailer) {
    if (log.size() >= log.capacity()) return;
    // A small reduction reports each peer's last proof. The compact
    // gather reports each rail's last trailer. Wide reductions report
    // the last barrier on block zero, without identifying a sender.
    Entry& e = log.emplace_back(Entry{window,
                                      c.gen_seq,
                                      node,
                                      gather    ? 1
                                      : trailer ? 2
                                                : 0,
                                      elems,
                                      c.gt_start,
                                      c.gt_stage,
                                      c.gt_done,
                                      ready,
                                      {},
                                      {}});
    static_assert(bus_flag_observation_record(0, 1) < kBusWriteMaxBlocks);
    for (int i = 0; i < 6; ++i) {
      e.post[i] = post[i];
      if (gather)
        e.observed[i] = recs[bus_flag_observation_record(0, i % 2)].gt_peer[i / 2];
      else if (trailer)
        e.observed[i] = i == 0 ? c.gt_landed[0] : 0;
      else
        e.observed[i] = i % 2 ? 0 : c.gt_claim[i / 2];
    }
  }
  void dump(int rank) {
    if (log.empty()) return;
    clocks.push_back(calibrate());
    for (auto& c : clocks)
      fprintf(stderr, "DEP_CLOCK %d %lu %ld %ld\n", rank, c.host, c.low, c.high);
    for (auto& e : log) {
      fprintf(stderr, "DEP_ROW %d %lu %lu %d %d %d %lu %lu %lu %lu", rank, e.window, e.gen, e.node,
              e.op, e.elems, e.start, e.stage, e.done, e.ready);
      for (auto t : e.post) fprintf(stderr, " %lu", t);
      for (auto t : e.observed) fprintf(stderr, " %lu", t);
      fputc('\n', stderr);
    }
    fprintf(stderr, "DEP_END %d %zu\n", rank, log.size());
    log.clear();
  }
};

}  // namespace dgpp::net::trace
