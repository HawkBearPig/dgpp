// Correlate activity records with the exact graph nodes in the captured
// scalar verification graphs. Keep the collector out of ordinary timing.
#pragma once

#include <cupti.h>

#include "replay_graph.cuh"

namespace timeline {
inline void check(CUptiResult result) {
  if (result == CUPTI_SUCCESS) return;
  const char* reason = nullptr;
  cuptiGetResultString(result, &reason);
  fprintf(stderr, "Hy4.1 CUPTI error %d: %s\n", int(result), reason ? reason : "unknown");
  abort();
}

inline uint64_t id(CUgraphNode node) {
  uint64_t value;
  check(cuptiGetGraphNodeId(node, &value));
  return value;
}

struct Record {
  uint64_t node, start, end;
  uint32_t launch;
};

struct Capture {
  CUpti_SubscriberHandle subscriber{};
  std::mutex lock;
  std::unordered_map<uint64_t, uint64_t> original;
  std::vector<Record> rows;
  bool started = false, stopped = false;
};
inline Capture state;

// An executable can run a clone of a captured node. Its ID is opaque.
inline void CUPTIAPI cloned(void*, CUpti_CallbackDomain domain, CUpti_CallbackId event,
                            const void* raw) {
  if (domain != CUPTI_CB_DOMAIN_RESOURCE || event != CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED) return;
  const auto* resource = static_cast<const CUpti_ResourceData*>(raw);
  const auto* data = static_cast<const CUpti_GraphData*>(resource->resourceDescriptor);
  const auto node = id(data->node), origin = id(data->originalNode);
  std::lock_guard guard(state.lock);
  const auto it = state.original.find(origin);
  state.original[node] = it == state.original.end() ? origin : it->second;
}

inline void CUPTIAPI request(uint8_t** buffer, size_t* bytes, size_t* max_records) {
  *bytes = 8u << 20;
  *buffer = static_cast<uint8_t*>(malloc(*bytes));
  CHECK_REPLAY(*buffer);
  *max_records = 0;
}

inline void CUPTIAPI receive(CUcontext ctx, uint32_t stream, uint8_t* buffer, size_t,
                             size_t valid) {
  std::vector<Record> rows;
  CUpti_Activity* activity = nullptr;
  for (;;) {
    auto result = cuptiActivityGetNextRecord(buffer, valid, &activity);
    if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
    check(result);
    if (activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
    const auto& k = *reinterpret_cast<const CUpti_ActivityKernel10*>(activity);
    if (k.graphNodeId) rows.push_back({k.graphNodeId, k.start, k.end, k.correlationId});
  }
  size_t lost = 0;
  check(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost));
  CHECK_REPLAY(!lost);
  free(buffer);
  std::lock_guard guard(state.lock);
  state.rows.insert(state.rows.end(), rows.begin(), rows.end());
}

inline void start() {
  static std::once_flag once;
  std::call_once(once, [] {
    check(cuptiSubscribe(&state.subscriber, cloned, nullptr));
    check(cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_RESOURCE,
                              CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED));
    check(cuptiActivityRegisterCallbacks(request, receive));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    state.started = true;
  });
}

inline void describe(int graph, const Graph& a) {
  int message = 0;
  for (auto n : a.order) {
    auto h = params(n);
    std::string parents;
    for (auto x : a.from.at(n)) parents += " " + std::to_string(id(x));
    fprintf(stderr, "KN %d %llu %d %u %u %u %s%s\n", graph, (unsigned long long)id(n),
            a.has(n, "bus_allreduce") ? message++ : -1, h.gridDim.x, h.gridDim.y, h.blockDim.x,
            a.names.at(n).c_str(), parents.c_str());
  }
}

inline void finish() {
  if (!state.started || state.stopped) return;
  state.stopped = true;
  CUDA_CHECK(cudaDeviceSynchronize());
  check(cuptiActivityFlushAll(0));
  check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  check(cuptiUnsubscribe(state.subscriber));
  std::lock_guard guard(state.lock);
  for (auto row : state.rows) {
    const auto it = state.original.find(row.node);
    const auto n = it == state.original.end() ? row.node : it->second;
    fprintf(stderr, "KT %llu %u %llu %llu\n", (unsigned long long)n, row.launch,
            (unsigned long long)row.start, (unsigned long long)row.end);
  }
  fprintf(stderr, "KT_COUNT %zu\n", state.rows.size());
}
}  // namespace timeline
