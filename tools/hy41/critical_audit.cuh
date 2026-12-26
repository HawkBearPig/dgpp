// Shared by the five-exchange and expert experiments. Dedicated validation
// runs only. Keep the first measured rotation on the GPU as the reference.
Word *scratch = nullptr, *reference = nullptr;
Routes *audited = nullptr, *routed = nullptr;
unsigned* differences = nullptr;

__global__ void capture_words(const Word* src, Word* dest, int count) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += blockDim.x * gridDim.x)
    dest[j] = src[j];
}

__global__ void compare_words(const Word* a, const Word* b, int count, unsigned* errors) {
  unsigned wrong = 0;
  for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < count; j += blockDim.x * gridDim.x)
    wrong += a[j] != b[j];
  if (wrong) atomicAdd(errors, wrong);
}

void compare_saved(int count, Trace* t, cudaStream_t s) {
  const int n = scalar_burst_steps(), i = t->call;
  if (!audit || i < 2*n) return;
  CHECK_REPLAY(count > 0 && count <= kMaxWords);
  auto* gold = reference + size_t(i%n)*kMaxWords;
  CUDA_CHECK(cudaMemcpyAsync(audited+i, routed, sizeof(Routes), cudaMemcpyDeviceToHost, s));
  if (i < 3*n) {
    CUDA_CHECK(cudaMemcpyAsync(gold, scratch, count*sizeof(Word), cudaMemcpyDeviceToDevice, s));
  } else {
    CUDA_CHECK(cudaMemsetAsync(differences, 0, sizeof(unsigned), s));
    compare_words<<<192, 256, 0, s>>>(gold, scratch, count, differences);
    CUDA_CHECK(cudaMemcpyAsync(&t->differences, differences, sizeof(unsigned), cudaMemcpyDeviceToHost, s));
  }
}

void dump_routes(const Plan& p, const Trace* t) {
  if (!audit || t->call < 2*scalar_burst_steps()) return;
  std::string ids;
  for (const auto& r : audited[t->call].layer) {
    CHECK_REPLAY(r.used >= 16 && r.used <= 16*p.rows);
    ids += " " + std::to_string(r.used);
    for (int j = 0; j < r.used; ++j) ids += " " + std::to_string(r.selected[j]);
  }
  fprintf(stderr, "INTERVAL_ROUTE %d %d%s\n", p.rank, t->call, ids.c_str());
}

void init_audit() {
  if (audit && !scratch) {
    CUDA_CHECK(cudaMalloc(&scratch, kMaxWords*sizeof(Word)));
    CUDA_CHECK(cudaMalloc(&reference, size_t(kMaxWords)*scalar_burst_steps()*sizeof(Word)));
    CUDA_CHECK(cudaMalloc(&routed, sizeof(Routes)));
    CUDA_CHECK(cudaMalloc(&differences, kLayers*sizeof(unsigned)));
    CUDA_CHECK(cudaMallocHost(&audited, kCapacity*sizeof(Routes)));
  }
}

void release_audit() {
  if (!audit) return;
  CUDA_CHECK(cudaFreeHost(audited));
  for (void* data : std::vector<void*>{scratch, reference, routed, differences})
    CUDA_CHECK(cudaFree(data));
  scratch = reference = nullptr;
}
