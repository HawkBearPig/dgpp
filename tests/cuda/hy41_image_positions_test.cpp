#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "common/cuda_check.hpp"
#include "models/hy41/image_positions.hpp"
#include "models/hy41/loader.hpp"

namespace {
using namespace dgpp::hy41;

template <class T>
DeviceStorage upload(const std::vector<T>& host) {
  const auto bytes = host.size() * sizeof(T);
  auto values = allocate(bytes);
  DGPP_CUDA_OK(cudaMemcpy(values.get(), host.data(), bytes, cudaMemcpyHostToDevice));
  return values;
}
}  // namespace

int main() {
  // Slot 2 has two images and crosses a page in the first grid. Slot 0
  // begins with plain text in the same batch as the final continuation.
  using Cell = std::array<int32_t, 4>;
  const std::vector<int32_t> table{4, 3, 2, 0, 5, 1};
  std::vector<int64_t> positions(91);
  std::iota(positions.begin(), positions.begin() + 86, 0);
  std::iota(positions.begin() + 86, positions.end(), 0);
  positions.back() = -1;
  std::vector<int32_t> requests(91, 2);
  std::fill(requests.begin() + 86, requests.end(), 0);
  requests.back() = -1;
  const auto rows = upload(positions), slots = upload(requests), blocks = upload(table);
  const auto spans = upload(std::vector<int32_t>{82, 4, 86, 4, 90, 1});
  std::vector<Cell> want(table.size() * kBlock, Cell{-1, -1, -1, -1});
  auto axes = upload(want);
  PositionPages pages{
      reinterpret_cast<int32_t*>(axes.get()), reinterpret_cast<int32_t*>(blocks.get()), 2,
      reinterpret_cast<int32_t*>(slots.get()), reinterpret_cast<int64_t*>(rows.get())};
  fragment_positions(pages, 0, 58, 0, 0, 0, nullptr);
  fragment_positions(pages, 58, 7, 0, 3, 5, nullptr);
  fragment_positions(pages, 65, 8, 7, 3, 5, nullptr);
  fragment_positions(pages, 73, 1, 0, 0, 0, nullptr);
  fragment_positions(pages, 74, 8, 0, 4, 2, nullptr);
  text_positions(pages, reinterpret_cast<int32_t*>(spans.get()), 3, nullptr);
  auto at = [&](int slot, int pos) -> Cell& {
    return want[table.at(slot * 2 + pos / kBlock) * kBlock + pos % kBlock];
  };
  for (int i = 0; i < 58; ++i) at(2, i) = {i, i, i, i + 1};
  for (int i = 0; i < 15; ++i) at(2, 58 + i) = {58, 58 + i / 5, 58 + i % 5, i == 14 ? 63 : 58};
  at(2, 73) = {63, 63, 63, 64};
  for (int i = 0; i < 8; ++i) at(2, 74 + i) = {64, 64 + i / 2, 64 + i % 2, i == 7 ? 68 : 64};
  for (int i = 0; i < 4; ++i) {
    at(2, 82 + i) = {68 + i, 68 + i, 68 + i, 69 + i};
    at(0, i) = {i, i, i, i + 1};
  }
  auto matches = [&] {
    std::vector<Cell> got(want.size());
    DGPP_CUDA_OK(
        cudaMemcpy(got.data(), axes.get(), got.size() * sizeof(Cell), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) {
      if (got[i] == want[i]) continue;
      std::cerr << "incorrect M-RoPE continuation at physical row " << i << '\n';
      return false;
    }
    return true;
  };
  if (!matches()) return 1;
  // Replay from a prefix that ends at a video start marker. Three
  // contiguous 2x3 grids include the learned last column. Resume in the
  // middle of the second frame, then advance directly into text.
  fragment_positions(pages, 58, 6, 0, 2, 3, nullptr);
  fragment_positions(pages, 64, 2, 0, 2, 3, nullptr);
  fragment_positions(pages, 66, 4, 2, 2, 3, nullptr);
  fragment_positions(pages, 70, 6, 0, 2, 3, nullptr);
  fragment_positions(pages, 76, 10, 0, 0, 0, nullptr);
  for (int f = 0; f < 3; ++f) {
    const int t = 58 + f * 3;
    for (int i = 0; i < 6; ++i)
      at(2, 58 + 6 * f + i) = {t, t + i / 3, t + i % 3, i == 5 ? t + 3 : t};
  }
  for (int i = 0; i < 10; ++i) at(2, 76 + i) = {67 + i, 67 + i, 67 + i, 68 + i};
  return matches() ? 0 : 1;
}
