// Controlled interference for the Linux/AArch64 TP4 progress diagnostic.
// Each thread runs the same load loop on a hot or streaming working set.
// Output uses CLOCK_MONOTONIC_RAW like the local transport anchors.
#include <arm_neon.h>
#include <sched.h>
#include <time.h>

#include <barrier>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {
using Tick = unsigned long long;
constexpr size_t kChunk = 16 << 10, kStream = 256 << 20;
struct Window {
  Tick begin, end, bytes;
};

Tick now() {
  timespec t{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) std::abort();
  return Tick(t.tv_sec) * 1000000000 + t.tv_nsec;
}

int number(std::string s) {
  int n;
  auto end = s.data() + s.size();
  auto result = std::from_chars(s.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || n < 0) std::exit(2);
  return n;
}

void worker(int cpu, const std::string& modes, Tick duration, std::barrier<>& sync,
            std::vector<Window>& result) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof(set), &set)) {
    perror("pressure thread affinity");
    std::exit(1);
  }
  std::vector<unsigned char> data(kStream, 13);
  uint8x16_t sum[4]{};
  for (size_t i = 0; i < modes.size(); ++i) {
    auto& w = result[i];
    size_t mask = (modes[i] == 'M' ? kStream : kChunk) - 1;
    sync.arrive_and_wait();
    w.begin = now();
    if (modes[i] == 'I') {
      std::this_thread::sleep_for(std::chrono::nanoseconds(duration));
    } else {
      do {
        const auto* p = data.data() + (w.bytes & mask);
        for (size_t j = 0; j < kChunk; j += 64) {
          auto x = vld1q_u8_x4(p + j);
          for (int k = 0; k < 4; ++k) sum[k] = vaddq_u8(sum[k], x.val[k]);
        }
        // Keep every pass through the hot set.
        asm volatile("" ::: "memory");
        w.bytes += kChunk;
      } while (now() - w.begin < duration);
    }
    w.end = now();
  }
  for (auto v : sum) asm volatile("" : : "w"(v));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s duration_ms schedule cpu [cpu ...]\n"
                         "I = idle, C = 16 KiB, M = 256 MiB\n", argv[0]);
    return 2;
  }
  int ms = number(argv[1]);
  std::string modes = argv[2];
  if (!ms || modes.empty() || modes.find_first_not_of("ICM") != std::string::npos) return 2;
  std::set<int> cpus;
  for (int i = 3; i < argc; ++i) {
    int cpu = number(argv[i]);
    if (cpu >= CPU_SETSIZE || !cpus.insert(cpu).second) return 2;
  }
  std::vector<std::vector<Window>> logs(cpus.size(), std::vector<Window>(modes.size()));
  std::barrier sync(static_cast<ptrdiff_t>(cpus.size()));
  std::vector<std::thread> threads;
  for (int cpu : cpus)
    threads.emplace_back(worker, cpu, std::cref(modes), Tick(ms) * 1000000, std::ref(sync),
                         std::ref(logs[threads.size()]));
  for (auto& t : threads) t.join();
  for (size_t i = 0; i < modes.size(); ++i) {
    size_t r = 0;
    for (int cpu : cpus) {
      const auto& w = logs[r++][i];
      std::printf("%zu %d %c %llu %llu %llu\n", i, cpu, modes[i], w.begin, w.end, w.bytes);
    }
  }
}
