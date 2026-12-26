// Measure a local CPU-GPU clock offset using ordered ping-pongs. No
// subtraction of timestamps from different machines is required.
#include <cuda/atomic>

#include "dependency_trace.hpp"

namespace dgpp::net::trace {
namespace {
struct Mailbox {
  alignas(128) unsigned sent;
  alignas(128) unsigned received;
  uint64_t time;
};
constexpr unsigned kSamples = 64;
__global__ void ping(Mailbox* m) {
  cuda::atomic_ref<unsigned, cuda::thread_scope_system> sent(m->sent), received(m->received);
  uint64_t start, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  for (unsigned i = 1; i <= kSamples; i++) {
    while (sent.load(cuda::memory_order_acquire) != i) {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - start > 1000000000) return;
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
    m->time = t;
    received.store(i, cuda::memory_order_release);
  }
}
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "Dependency clock failure: %s\n", cudaGetErrorString(e));
    abort();
  }
}
}  // namespace

Calibration calibrate() {
  // Only called with no live graph windows. Avoid any synchronization
  // with the default stream while a rank has its bus kernels resident.
  static struct Timer {
    Mailbox* m;
    cudaStream_t stream;
    Timer() {
      check(cudaMallocHost(&m, sizeof(Mailbox)));
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Timer() {
      cudaStreamDestroy(stream);
      cudaFreeHost(m);
    }
  } timer;
  auto* m = timer.m;
  m->sent = m->received = 0;
  Calibration result{host_ns(), INT64_MIN, INT64_MAX};
  ping<<<1, 1, 0, timer.stream>>>(m);
  check(cudaGetLastError());
  for (unsigned i = 1; i <= kSamples; i++) {
    auto before = int64_t(host_ns());
    __atomic_store_n(&m->sent, i, __ATOMIC_RELEASE);
    while (__atomic_load_n(&m->received, __ATOMIC_ACQUIRE) != i)
      if (host_ns() - result.host > 2000000000) {
        fprintf(stderr, "Dependency clock timeout\n");
        abort();
      }
    auto after = int64_t(host_ns());
    result.low = std::max(result.low, int64_t(m->time) - after);
    result.high = std::min(result.high, int64_t(m->time) - before);
  }
  check(cudaStreamSynchronize(timer.stream));
  return result;
}
}  // namespace dgpp::net::trace
