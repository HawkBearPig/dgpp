// Teacher-forced cache perturbation experiment. See scripts/kv_quality.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kv_roundtrip.hpp"
#include "models/inkling2/forward.hpp"

namespace {

using kv_quality::Storage;
using Row = std::vector<float>;
constexpr int kChunk = 4096;
constexpr int kCapacity = 32768;

struct Codec {
  const char* name;
  Storage storage;
  bool interior;
};

double log_z(const Row& x) {
  const double peak = *std::max_element(x.begin(), x.end());
  double sum = 0;
  for (float v : x) sum += std::exp(v - peak);
  if (!std::isfinite(sum)) throw std::runtime_error("nonfinite logits");
  return peak + std::log(sum);
}

void score(std::ostream& out, const Row& p, const Row& q, int label) {
  const double zp = log_z(p), zq = log_z(q);
  const size_t a = std::max_element(p.begin(), p.end()) - p.begin();
  const size_t b = std::max_element(q.begin(), q.end()) - q.begin();
  double kl = 0, runner_up = -INFINITY;
  for (size_t i = 0; i < p.size(); ++i) {
    const double lp = p[i] - zp;
    kl += std::exp(lp) * (lp - (q[i] - zq));
    if (i != a) runner_up = std::max(runner_up, double(p[i]));
  }
  out << kl << ',' << a << ',' << b << ',' << (p[a] - runner_up) << ',' << (p[a] - p[b])
      << ',' << (q[b] - q[a]) << ',' << zp - p[label] << ',' << zq - q[label] << '\n';
}

// Fixed one-slot runs. Update only the newly eligible interval after each
// completed forward, including intermediate prefill chunks. Score the first
// decode forward, never the last (potentially unperturbed) prefill logit.
template <typename Model>
void compare(Model& model, const std::vector<int>& planes, int dim, int vocab,
             const std::string& name, const std::vector<int64_t>& prompt,
             const std::vector<int64_t>& continuation, bool repeat, std::ostream& out) {
  std::vector<Row> ref;
  constexpr Codec codecs[] = {{"bf16", Storage::Bf16, false},
                              {"repeat", Storage::Bf16, false},
                              {"rotated_bf16", Storage::RotatedBf16, true},
                              {"fp8", Storage::Fp8, false},
                              {"fp8_middle", Storage::Fp8, true},
                              {"seal4", Storage::Seal4, true}};
  for (const auto& codec : codecs) {
    if (!repeat && codec.storage == Storage::Bf16 && !ref.empty()) continue;
    int first = codec.interior ? kv_quality::sink_tokens() : 0;
    auto update = [&](int live) {
      if (codec.storage == Storage::Bf16) return;
      const int end = codec.interior ? kv_quality::sealed_end(live) : live;
      if (end <= first) return;
      for (int plane : planes)
        kv_quality::roundtrip(model.pool().view(plane), dim, first, end, codec.storage, model.stream());
      first = end;
    };
    auto cursor = model.session_prefill_begin(0, prompt, prompt.size() + continuation.size(), kChunk);
    bool done;
    do {
      done = model.session_prefill_advance(cursor);
      update(cursor.next);
    } while (!done);
    for (size_t i = 0; i + 1 < continuation.size(); ++i) {
      auto row = model.session_step(0, continuation[i]).logits;
      if (row.size() != size_t(vocab)) throw std::runtime_error("expected a full vocabulary");
      if (ref.size() == i) {
        ref.push_back(std::move(row));
      } else {
        const int rows = first - (codec.interior ? kv_quality::sink_tokens() : 0);
        if (rows == 0 && ref[i] != row) throw std::runtime_error("BF16 control disagrees");
        out << name << ',' << codec.name << ',' << prompt.size() + i << ',' << rows << ',';
        score(out, ref[i], row, continuation[i + 1]);
      }
      if (i + 2 < continuation.size()) update(prompt.size() + i + 1);
    }
    model.session_close(0);
    out.flush();
    std::cerr << name << ' ' << codec.name << " complete\n";
  }
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) throw std::invalid_argument("usage: inkling2_kv_quality CHECKPOINT OUTPUT.csv < cases");
  const auto cfg = dgpp::Inkling2Config::from_checkpoint_dir(argv[1]);
  dgpp::Inkling2Model model(cfg, argv[1], kChunk, kCapacity, dgpp::Inkling2Residency::Resident,
                            nullptr, 0, 1, 1, false, 8, dgpp::LatentFormat::kBf16, false, true);
  std::vector<int> planes;
  for (int i = 0; i < cfg.num_visits(); ++i)
    if (!cfg.is_local_layer(cfg.visit(i).layer)) planes.push_back(i);
  if (planes.empty()) throw std::runtime_error("no full attention planes");

  std::ofstream out(argv[2]);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(14)
      << "case,codec,prefix,compressed,kl,bf16_id,id,gap,loss,lead,bf16_nll,nll\n";
  std::string name;
  while (std::cin >> name) {
    int n, m, repeat;
    if (!(std::cin >> n >> m >> repeat) || n < 1 || n >= kCapacity || m < 2 || m > kCapacity - n)
      throw std::runtime_error("bad case size");
    std::vector<int64_t> prompt(n), continuation(m);
    for (auto* ids : {&prompt, &continuation})
      for (auto& id : *ids)
        if (!(std::cin >> id) || id < 0 || id >= cfg.vocab_size)
          throw std::runtime_error("invalid token");
    compare(model, planes, cfg.head_dim, cfg.vocab_size, name, prompt, continuation, repeat, out);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
