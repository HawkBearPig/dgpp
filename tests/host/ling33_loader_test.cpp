#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "common/test.hpp"
#include "ling33_fixture.hpp"
#include "loaders/architecture.hpp"
#include "loaders/safetensors.hpp"
#include "models/ling/loader.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::ling;

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

template <class F>
void reject(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("accepted malformed Ling checkpoint");
}

// These are the rank slices of a real 1,280-wide down projection. Each
// partition starts on a 16-column scale block, including the boundaries
// that fall halfway through a 128-column tile.
DGPP_TEST(ling33_tp4_projection) {
  constexpr int n = 3, k = 1280;
  std::vector<uint8_t> packed(n * k / 2), scales(n * k / 16);
  for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint8_t(i * 193 + 17);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = uint8_t(1 + i % 125);
  float global = 0.03125f;
  TensorInfo w{"weight", DType::U8, {n, k / 2}, 0, packed.size(), packed.data()};
  TensorInfo b{"blocks", DType::F8_E4M3, {n, k / 16}, 0, scales.size(), scales.data()};
  TensorInfo g{"global", DType::F32, {}, 0, sizeof(float), &global};
  TensorTable tensors{{w.name, &w}, {b.name, &b}, {g.name, &g}};
  const Layout l{{{w.name, w.dtype, w.shape, Split::Columns, 0, packed.size() / 4},
                  {b.name, b.dtype, b.shape, Split::Columns, 512, scales.size() / 4},
                  {g.name, g.dtype, g.shape, Split::InverseScale, 768, sizeof(float)}},
                 772};
  std::vector<uint8_t> dst(l.bytes);
  for (int rank = 0; rank < 4; ++rank) {
    l.materialize(tensors, rank, 4, dst.data());
    for (int row = 0; row < n; ++row) {
      const int group = row * 4 + rank;
      check(std::memcmp(dst.data() + row * 160, packed.data() + group * 160, 160) == 0,
            "FP4 column slice");
      check(std::memcmp(dst.data() + 512 + row * 20, scales.data() + group * 20, 20) == 0,
            "FP4 scale slice");
    }
    float scale;
    std::memcpy(&scale, dst.data() + 768, sizeof(scale));
    check(scale == 32.f, "inverse global scale");
  }
  global = 0.f;
  reject([&] { l.materialize(tensors, 1, 4, dst.data()); });
  global = 1.f;
  b.shape[1] -= 1;
  reject([&] { l.materialize(tensors, 1, 4, dst.data()); });
}

DGPP_TEST(ling33_tp4_absorbed_mla) {
  constexpr int heads = 8, dim = head_dim, rank_dim = latent_dim, plane = dim * rank_dim;
  std::vector<uint16_t> k(heads * plane), v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = uint16_t(i + 31 * (i / plane));
    v[i] = uint16_t(i + 5 + 29 * (i / plane));
  }
  TensorInfo key{"k", DType::BF16, {heads, dim, rank_dim}, 0, k.size() * 2, k.data()};
  TensorInfo value{"v", DType::BF16, {heads, rank_dim, dim}, 0, v.size() * 2, v.data()};
  TensorTable table{{key.name, &key}, {value.name, &value}};
  constexpr size_t bytes = heads * plane * sizeof(uint16_t) / 4;
  const Layout l{{{key.name, key.dtype, key.shape, Split::Key, 0, bytes},
                  {value.name, value.dtype, value.shape, Split::Value, bytes, bytes}},
                 bytes * 2};
  std::vector<uint16_t> dst(bytes);
  for (int rank = 0; rank < 4; ++rank) {
    l.materialize(table, rank, 4, reinterpret_cast<uint8_t*>(dst.data()));
    for (int h = 0; h < heads / 4; ++h) {
      const int start = (rank * heads / 4 + h) * plane;
      check(std::equal(k.begin() + start, k.begin() + start + plane, dst.begin() + h * plane * 2),
            "packed key slice");
      for (int i = 0; i < dim; ++i)
        for (int j = 0; j < rank_dim; ++j)
          check(dst[(h * 2 + 1) * plane + i * rank_dim + j] == v[start + j * dim + i],
                "value transpose");
    }
  }
}

DGPP_TEST(ling33_serialized_cache) {
  char name[] = "ling33_loader_fixture.XXXXXX";
  check(mkdtemp(name) != nullptr, "could not create fixture");
  const std::string path(name);
  ling_fixture::write(path);
  auto cfg = Config::read(path, 1);
  reject([&] { Config::read(path, 2); });
  check(cfg.moe().topk_groups == 4 && cfg.kda().direct_gates, "Ling architecture");
  const auto cache = path + "/image";
  std::vector<std::vector<uint8_t>> layers;
  load(path, cfg, 0, "",
       [&](int, const Layout& l, const uint8_t* p) { layers.emplace_back(p, p + l.bytes); });
  for (int pass = 0; pass < 2; ++pass) {
    size_t seen = 0;
    load(path, cfg, 0, cache, [&](int i, const Layout& l, const uint8_t* p) {
      const auto& expected = layers.at(i);
      check(l.bytes == expected.size() && std::equal(expected.begin(), expected.end(), p),
            "resident image changed bytes");
      seen += l.bytes;
    });
    check(seen == resident_bytes(cfg), "resident byte count");
  }
  std::filesystem::remove_all(path);
}
}  // namespace

int main() {
  return dgpp::test::run_all();
}
