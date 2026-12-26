#pragma once
namespace hy41_probe {
using Time = unsigned long long;
// Single writer per CTA. Stale entries above count must never be read.
struct Stamp {
  Time start, ready, finish;
};
struct Progress {
  unsigned ready[64];
  unsigned char consumed[64][48];
  unsigned missed, live;
};
struct Grid {
  Stamp reader[16], tile[64][72];
  int count, id[64];
};
struct ExpertSpan {
  Time first, ready, finish;
};
struct Summary {
  ExpertSpan reader, gate[64], down[64];
  int count, id[64];
};
}  // namespace hy41_probe
