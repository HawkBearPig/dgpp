#pragma once
// GLM's face of the engine: the engine adapters live in
// engine/graph_engine.hpp as templates over the model type; this header
// binds them to GlmDiagnosticModel under the names the apps and gates use.
#include <string>

#include "common/resident_image_dir.hpp"
#include "engine/graph_engine.hpp"
#include "models/glm/forward.hpp"
#include "models/glm/gen_engine.hpp"
#include "models/glm/loader.hpp"
#include "models/glm/speculative.hpp"
#include "models/glm/tp_bus.hpp"

namespace dgpp {

using GlmGraphEngineAdapter = GraphEngineAdapter<GlmDiagnosticModel>;

// GLM's latency slot: kDecodeRows bf16 rows of hidden 4096 (64 KiB).
inline net::BusOptions fabric_bus_options(int rank, int world, uint16_t port,
                                          const std::string& peer,
                                          int rendezvous_timeout_ms) {
  return fabric_bus_options(rank, world, port, peer, rendezvous_timeout_ms,
                            static_cast<size_t>(kDecodeRows) * 4096 * 2);
}

// Everything a serving process does before it constructs its model.
inline void prepare_serving_process(int rank) {
  pin_serving_process(rank);
  configure_resident_image_cache(rank);
}

}  // namespace dgpp
