// Standalone projection experiment only. All 96 CTAs
// per layer, one writer per counter, no writes before the PDL wait.
struct OutputClock {
  static constexpr int samples = 96, stride = samples * 41;
  unsigned long long start, before, after, end;

  __device__ __forceinline__ static unsigned long long now() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) : : "memory");
    return v;
  }
  __device__ __forceinline__ void save(const int64_t* ptr) {
    if (threadIdx.x) return;
    end = now();
    auto* base = reinterpret_cast<OutputClock*>(const_cast<int64_t*>(ptr)) + blockIdx.x;
    const unsigned long long i = ++base->start;
    base[i * stride] = *this;
  }
};
