#pragma once

#include <stdexcept>

namespace dgpp {

// Retiling and both products must agree on the rank-local intermediate
// width. Reject other pairs before modifying either projection in place.
template <class Fn>
void dispatch_latent_expert(int latent, int inner, Fn&& fn) {
  if (latent == 1536 && inner == 1792) return fn.template operator()<1536, 1792>();
  if (latent == 1536 && inner == 2432) return fn.template operator()<1536, 2432>();
  if (latent == 768) {
    if (inner == 4096) return fn.template operator()<768, 4096>();
    if (inner == 2048) return fn.template operator()<768, 2048>();
    if (inner == 1024) return fn.template operator()<768, 1024>();
  }
  throw std::invalid_argument("MXFP4: unsupported latent expert shape");
}

}  // namespace dgpp
