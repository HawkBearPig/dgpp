#pragma once

#include <cstdint>
#include <span>

namespace dgpp::hy41::positions {
int decide(int rank, int pass, int remaining, int available, const float* confidence,
           const float* gaps, const int32_t* proposals, int selected);
void verdict(int rows, std::span<const int32_t> tokens);
}  // namespace dgpp::hy41::positions
