#pragma once

#include <memory>

#include "engine/memory_plan.hpp"
#include "models/dflash2/drafter.hpp"
#include "models/ling/loader.hpp"

namespace dgpp::ling {
class Pool;
namespace dspark {
DFlash2Config config(const Config& target);
void plan(MemoryPlan& p, const Config& c, int rows, int slots, int decode);

class Draft {
 public:
  Draft(const Config& c, Pool& pool, const uint16_t* rope, DFlash2Host host,
        DFlash2Drafter& drafter);
  ~Draft();
  void store(int rows, const int* reqs, const int64_t* positions);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace dspark
}  // namespace dgpp::ling
