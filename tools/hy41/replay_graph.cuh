// CUDA graph inspection shared by the standalone Hy4.1 diagnostics.
// Each executable links a single translation unit with the wrappers.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "kernels/bf12_gemv.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/pdl.cuh"
using GraphHandle = cudaGraph_t;
using Node = cudaGraphNode_t;
using Exec = cudaGraphExec_t;
using Word = unsigned short;
using Params = cudaKernelNodeParams;
#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    cudaError_t err = (call);                                                                     \
    if (err != cudaSuccess) {                                                                     \
      fprintf(stderr, "HY41_REPLAY error %d %s: %s\n", __LINE__, #call, cudaGetErrorString(err)); \
      abort();                                                                                    \
    }                                                                                             \
  } while (0)
#define CHECK_REPLAY(x)                                           \
  do {                                                            \
    if (!(x)) {                                                   \
      fprintf(stderr, "HY41_REPLAY check %d %s\n", __LINE__, #x); \
      abort();                                                    \
    }                                                             \
  } while (0)

extern "C" cudaError_t __real_cudaGraphInstantiate(Exec*, GraphHandle, unsigned long long);
extern "C" cudaError_t __real_cudaGraphExecDestroy(cudaGraphExec_t);
extern "C" cudaError_t __real_cudaGraphLaunch(Exec, cudaStream_t);

namespace {
Params params(Node n) {
  Params p{};
  CUDA_CHECK(cudaGraphKernelNodeGetParams(n, &p));
  return p;
}
std::string name(Node n) {
  const char* s = nullptr;
  CUDA_CHECK(cudaFuncGetName(&s, params(n).func));
  return s ? s : "";
}
// A branch on a side stream need not appear in insertion order.
// Sort the captured graph by its actual dependencies, including PDL.
struct Graph {
  std::vector<Node> order;
  std::unordered_map<Node, std::vector<Node>> from, to;
  std::unordered_map<Node, std::string> names;
  Graph(GraphHandle g) {
    size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &count));
    std::vector<Node> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &count));
    std::unordered_map<Node, int> remaining;
    for (Node n : nodes) {
      cudaGraphNodeType type;
      CUDA_CHECK(cudaGraphNodeGetType(n, &type));
      if (type != cudaGraphNodeTypeKernel) {
        order.clear();
        return;
      }
      names[n] = name(n);
      size_t ndep = 0;
      CUDA_CHECK(cudaGraphNodeGetDependencies(n, nullptr, nullptr, &ndep));
      if (ndep == 0) order.push_back(n);
      remaining[n] = ndep;
      from[n].resize(ndep);
      std::vector<cudaGraphEdgeData> data(ndep);
      if (ndep) CUDA_CHECK(cudaGraphNodeGetDependencies(n, from[n].data(), data.data(), &ndep));
      for (auto x : from[n]) to[x].push_back(n);
    }
    for (size_t i = 0; i < order.size(); ++i) {
      auto x = order[i];
      for (Node t : to[x])
        if (--remaining[t] == 0) order.push_back(t);
    }
    CHECK_REPLAY(order.size() == count);
  }
  bool has(Node n, const char* s) const { return names.at(n).find(s) != std::string::npos; }
};
__global__ void blank() {
  dgpp_pdl_wait();
}

template <typename T>
T argument(const Params& p, int i) {
  return *static_cast<T*>(p.kernelParams[i]);
}

constexpr unsigned kLayers = 41;

// A cold 100-token request has 99 decode tokens. The number of launches
// depends on adaptive verification. Size repeated schedules using a
// preceding uninstrumented run on the same build.
constexpr int kMaxBurstSteps = 99;
inline int scalar_burst_steps() {
  const char* value = std::getenv("DGPP_HY41_BURST_STEPS");
  if (!value) return 40;  // original adaptive trace
  char* end = nullptr;
  const long n = std::strtol(value, &end, 10);
  CHECK_REPLAY(!*end && n >= 25 && n <= kMaxBurstSteps);
  return int(n);
}
}  // namespace
