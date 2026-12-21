#include "models/qwen/expert_reader.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

#include "../common/temp_dir.hpp"
#include "common/test.hpp"

namespace {
using namespace dgpp;
namespace fs = std::filesystem;

auto shard(const fs::path& path, size_t bytes, std::mt19937& rng) {
  const auto n = std::to_string(bytes);
  const auto header = R"({"w":{"dtype":"U8","shape":[)" + n + R"(],"data_offsets":[0,)" + n + "]}}";
  const uint64_t len = header.size();
  std::vector<char> payload(bytes);
  for (auto& b : payload) b = static_cast<char>(rng());
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(&len), sizeof len);
  file.write(header.data(), header.size());
  file.write(payload.data(), payload.size());
  file.close();
  if (!file) throw std::runtime_error("write reader fixture");
  return SafetensorsFile::open(path.string());
}

// Keep each output between canaries and compare every byte with the mmap.
auto check_copies(const std::vector<TensorInfo>& tensors, auto open, std::mt19937& rng) {
  std::vector<std::vector<uint8_t>> output;
  std::vector<RawTensorCopy> copies;
  for (const auto& t : tensors) {
    auto& dst = output.emplace_back(t.nbytes() + 2, 0xcd);
    copies.push_back({&t, dst.data() + 1});
  }
  std::shuffle(copies.begin(), copies.end(), rng);
  const auto stats = qwen_detail::read_expert_weights(copies, open);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& dst = output[i];
    if (dst.front() != 0xcd || dst.back() != 0xcd ||
        std::memcmp(dst.data() + 1, tensors[i].data, tensors[i].nbytes()) != 0)
      throw std::runtime_error("expert scatter differs from mapped source");
  }
  return stats;
}
}  // namespace

DGPP_TEST(qwen_expert_reader_falls_back_on_open_failure_and_short_read) {
  test::TempDir dir("expert-fallback");
  std::mt19937 rng(244);
  const auto weights = shard(dir.path() / "weights", 16384, rng);
  const auto truncated = shard(dir.path() / "short", 4096, rng);
  for (bool short_read : {false, true}) {
    const auto stats = check_copies({weights->at("w")}, [&](const SafetensorsFile&) {
      if (!short_read) return -1;
      const int fd = ::open(truncated->path().c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("open short-read fixture");
      return fd;
    }, rng);
    if (stats.direct_bytes || stats.reads || stats.mapped_bytes != 16384)
      throw std::runtime_error("incomplete read counted as direct");
  }
}

DGPP_TEST(qwen_expert_reader_shuffled_shards_and_alignment_boundaries) {
  test::TempDir dir("expert-scatter");
  std::mt19937 rng(244);
  constexpr size_t capacity = 16u << 20;
  const auto a = shard(dir.path() / "a", capacity + 1, rng);
  const auto b = shard(dir.path() / "b", 131073, rng);
  std::vector<TensorInfo> tensors;
  const auto slice = [&](const SafetensorsFile& file, size_t off, size_t len) {
    auto& t = tensors.emplace_back(file.at("w"));
    t.data_begin += off;
    t.data_end = t.data_begin + len;
    t.data = file.map_base() + t.data_begin;
  };
  // The first range cannot fit in the buffer. The other ranges exercise
  // page rounding, coalescing across gaps, shard switches and EOF tails.
  slice(*a, 0, capacity + 1);
  slice(*a, capacity - 4096, 4097);
  slice(*b, 131072, 1);
  for (int i = 0; i < 128; ++i) {
    const auto& file = i % 2 ? *a : *b;
    const size_t len = 1 + rng() % 8192;
    slice(file, rng() % (file.at("w").nbytes() - len + 1), len);
  }
  // A buffered fd exercises the same pread and scatter logic on hosts
  // without O_DIRECT. The CUDA fixture independently requires direct I/O.
  const auto stats = check_copies(tensors, [](const SafetensorsFile& file) {
    return ::open(file.path().c_str(), O_RDONLY | O_CLOEXEC);
  }, rng);
  if (stats.mapped_bytes != capacity + 1 || stats.reads < 2 || stats.reads >= tensors.size() - 1)
    throw std::runtime_error("unexpected expert batching or fallback");
}
