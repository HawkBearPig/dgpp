#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "kda_test_helpers.hpp"

namespace dgpp::moe_test {

// Hold the inputs and launch geometry fixed, changing only device positions.
// Reuse scratch across masks so a retired row may contain a previous result.
template <class T, class Enqueue>
void check_padding(int rows, int width, T* output, cudaStream_t stream, Enqueue enqueue) {
  kda_test::DevBuf positions(rows * sizeof(int64_t));
  std::vector<int64_t> mask(rows);
  std::vector<T> reference(static_cast<size_t>(rows) * width), got(reference.size());
  const auto read = [&](auto& dst) {
    DGPP_CUDA_OK(cudaMemcpyAsync(dst.data(), output, dst.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  };
  enqueue(nullptr);
  read(reference);
  std::mt19937 rng(199 + rows);
  for (int pass = 0; pass < 10; ++pass) {
    for (int t = 0; t < rows; ++t) {
      bool live = pass == 0 || (pass == 2 && t != rows / 2) || (pass == 3 && t % 2 == 0);
      if (pass >= 4) live = (rng() & 1) != 0;
      mask[t] = live ? t : -1;
    }
    positions.upload(mask.data(), rows * sizeof(int64_t));
    DGPP_CUDA_OK(cudaMemsetAsync(output, 0xff, got.size() * sizeof(T), stream));
    enqueue(positions.as<int64_t>());
    read(got);
    for (int t = 0; t < rows; ++t) {
      const size_t i = static_cast<size_t>(t) * width;
      const bool ok = mask[t] < 0 ? std::all_of(got.begin() + i, got.begin() + i + width, [](T v) { return v == 0; })
                                  : std::memcmp(got.data() + i, reference.data() + i, width * sizeof(T)) == 0;
      if (!ok) throw std::runtime_error("MoE padding mask " + std::to_string(pass) + ", row " + std::to_string(t) +
                                        " of " + std::to_string(rows));
    }
  }
}

// Retire the first of two decoder slots in a mixed batch. Both executions
// place the same decoder in physical row one and read the same reader chunk.
template <class Model>
void check_decoder_neighbor(Model& model, Model& reference, const std::vector<int64_t>& reader_tokens,
                            const std::vector<int64_t>& decoder_tokens, int reserve, int budget) {
  const auto live_row = [&](Model& m, bool closed) {
    if (!closed) (void)m.session_prefill(1, decoder_tokens);
    const int width = m.session_prefill(2, decoder_tokens).lm_vocab_count;
    auto reader = m.session_prefill_begin(0, reader_tokens, reserve, budget);
    const std::vector<int64_t> neighbor = closed ? std::vector<int64_t>{} : std::vector<int64_t>{0};
    (void)m.session_prefill_verify(reader, budget, {1, 2}, {neighbor, {7}}, 1);
    std::vector<float> logits(width);
    DGPP_CUDA_OK(cudaMemcpy(logits.data(), m.device_logits() + width, width * sizeof(float),
                            cudaMemcpyDeviceToHost));
    m.session_close(0);
    if (!closed) m.session_close(1);
    m.session_close(2);
    return logits;
  };
  const auto padded = live_row(model, true);
  const auto full = live_row(reference, false);
  if (full.empty() || !std::all_of(full.begin(), full.end(), [](float v) { return std::isfinite(v); }) ||
      std::all_of(full.begin(), full.end(), [](float v) { return v == 0.f; }))
    throw std::runtime_error("live decoder produced no finite nonzero reference logits");
  if (padded.size() != full.size() ||
      std::memcmp(padded.data(), full.data(), padded.size() * sizeof(float)) != 0)
    throw std::runtime_error("a closed decoder changed its live neighbor at the same shape");
}
}  // namespace dgpp::moe_test
