// Standalone instantiation of the pinned ExLlamaV3 mul1 quantizer.
// K=3 is the differential test against the packaged extension.
#include "quant/quantize_tiles_frac_kernel.cuh"

template<int K>
static int encode(const float* x, float* y, uint16_t* idx, half* costs,
                  uint16_t* hist, int count, int capacity, cudaStream_t stream) {
    constexpr int shared = 256 * sizeof(half) + 32 * sizeof(int) + 128;
    for (int first = 0; first < count; first += capacity) {
        int n = count - first < capacity ? count - first : capacity;
        size_t p = size_t(first) * 256;
        quantize_tiles_frac_kernel<K, 0xAAAAu><<<n, 512, shared, stream>>>(
            x+p, y+p, idx+p, costs, hist, nullptr, 256);
        auto status = cudaPeekAtLastError();
        if (status != cudaSuccess) return int(status);
    }
    return 0;
}

extern "C" int glm_frac(int k, const float* x, float* y, uint16_t* idx,
                        half* costs, uint16_t* hist, int n, int cap, cudaStream_t st) {
    if (cap <= 0 || n < 0) return -1;
    if (k == 3) return encode<3>(x,y,idx,costs,hist,n,cap,st);
    if (k == 4) return encode<4>(x,y,idx,costs,hist,n,cap,st);
    return -2;
}
