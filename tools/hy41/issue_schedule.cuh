// Private Hy4.1 diagnostic. Keep every join
// and every live exchange. Attribute readers by data or graph edge.
namespace issue {
enum Mode { Query, Groups, Delivery, Rotated, Residual, Fold, Split, Publish, Prepared, Feed,
            Opening, Endpoints, Fork, Drain, Router, Admission, Relay, Compact, Balance, Supplement,
            Oracle, OracleInput, Sharing, Direct, Indexed };
Mode mode() {
  const char* name = std::getenv("DGPP_HY41_ISSUE");
#ifdef DGPP_HY41_FOLD
  if (name && std::string(name) == "oracle") return Oracle;
  if (name && std::string(name) == "oracle-input") return OracleInput;
  if (name && std::string(name) == "sharing") return Sharing;
  if (name && std::string(name) == "direct") return Direct;
  if (name && std::string(name) == "indexed") return Indexed;
  if (name && std::string(name) == "relay") return Relay;
  if (name && std::string(name) == "supplement") return Supplement;
  if (name && std::string(name) == "balance") return Balance;
  if (name && std::string(name) == "compact") return Compact;
  if (name && std::string(name) == "drain") return Drain;
  if (name && std::string(name) == "router") return Router;
  if (name && std::string(name) == "admission") return Admission;
  if (name && std::string(name) == "opening") return Opening;
  if (name && std::string(name) == "endpoints") return Endpoints;
  if (name && std::string(name) == "fork") return Fork;
  if (name && std::string(name) == "feed") return Feed;
  if (name && std::string(name) == "prepared") return Prepared;
  if (name && std::string(name) == "split") return Split;
  if (name && std::string(name) == "publish") return Publish;
  CHECK_REPLAY(!name || std::string(name) == "fold");
  return Fold;
#endif
  if (!name || std::string(name) == "query") return Query;
  if (std::string(name) == "groups") return Groups;
  if (std::string(name) == "delivery") return Delivery;
  if (std::string(name) == "rotated") return Rotated;
  if (std::string(name) == "residual") return Residual;
  CHECK_REPLAY(false);
  return Query;
}
const Mode experiment = mode();
bool router_study() { return experiment == Router || experiment == Admission; }
bool router_read() { return experiment == Balance || experiment == Supplement; }
bool oracle_mode() {
  return experiment == Oracle || experiment == OracleInput || experiment == Sharing;
}
bool check_router() {
  return router_study() || router_read() || oracle_mode() || experiment == Direct ||
         experiment == Indexed;
}
bool projection_study() {
  return experiment == Relay || experiment == Compact || router_read() || oracle_mode() ||
         experiment == Direct || experiment == Indexed;
}
bool parallel_base() { return experiment == Drain || router_study() || projection_study(); }
bool both_ends() { return experiment == Endpoints || experiment == Fork || parallel_base(); }
bool early_chain() { return experiment == Opening || both_ends(); }
bool reader_study() { return experiment == Feed || early_chain(); }
bool split() { return experiment == Split || experiment == Prepared || reader_study(); }
bool residual() { return experiment == Residual; }
bool delivery() { return experiment == Delivery || experiment == Rotated || residual(); }
int rotation() { return experiment == Rotated ? 2 : 0; }
int step_order() {
  const char* name = std::getenv("DGPP_HY41_ISSUE_CROSS");
  if (!name || audit) return 0;
  CHECK_REPLAY((residual() || experiment == Fold || split() || experiment == Publish) &&
               (std::string(name) == "1" || std::string(name) == "-1"));
  return name[0] == '-' ? -1 : 1;
}
const int cross = step_order();

#include "issue_delivery.cuh"
#ifdef DGPP_HY41_FOLD
#include "fold_schedule.cuh"
#include "issue_drain.cuh"
#include "issue_indexed.cuh"

Node router_node(const Graph& a, const Interval& w) {
  CHECK_REPLAY(a.from.at(w.select).size() == 1);
  const auto node = a.from.at(w.select).front();
  CHECK_REPLAY(a.has(node, "grouped_router_dots_kernel") &&
               a.to.at(node) == std::vector<Node>{w.select});
  return node;
}

template<class Map>
void route_early(const Plan& p, GraphHandle graph, const Graph& a, Map mapped,
                 const Interval& w, int site, int arm) {
  const Node node = router_node(a, w);
  const Node router = mapped(node), mixer = mapped(w.hc[1]);
  auto h = params(node);
  const auto select = params(w.select);
  CHECK_REPLAY(argument<const void*>(h, 0) == argument<const void*>(params(w.hc[1]), 6) &&
               argument<const void*>(h, 3) == argument<const void*>(select, 0) &&
               argument<const void*>(h, 4) == argument<const void*>(select, 1));
  const bool replace = arm != 0 && p.rows > 1;
  const bool controlled = experiment == Admission;
  const int port3 = controlled ? 0 : cudaGraphKernelNodePortLaunchCompletion;
  int hold = int(arm == 1);
  void* args[9];
  if (replace) {
    CHECK_REPLAY(a.has(node, "grouped_router_dots_kernelILi0ELi4ELi1ELi4ELi4E"));
    hy41_router_study::replace(h, p.rows, arm >= 2);
    if (controlled) {
      std::copy_n(h.kernelParams, 8, args);
      args[8] = &hold;
      h.kernelParams = args;
      h.func = reinterpret_cast<void*>(hy41_router_study::controlled_router);
    }
    CUDA_CHECK(cudaGraphKernelNodeSetParams(router, &h));
    if (arm == 3) change_edge(graph, mixer, router, mixer, port3);
    const auto changed = params(router);
    CHECK_REPLAY(changed.func == h.func);
    if (controlled) CHECK_REPLAY(argument<int>(changed, 8) == hold);
    for (int j = 0; j < 8; ++j)
      CHECK_REPLAY(!std::memcmp(h.kernelParams[j], changed.kernelParams[j],
                                j < 5 ? sizeof(void*) : sizeof(int)));
  }
  // The other parent still orders the router stream. Only the mixer
  // edge may have changed. Record the actual port and resources.
  size_t count = 2;
  Node deps[2];
  cudaGraphEdgeData data[2];
  CUDA_CHECK(cudaGraphNodeGetDependencies(router, deps, data, &count));
  CHECK_REPLAY(count == 2 && a.from.at(node).size() == 2);
  const int j = deps[0] == mixer ? 0 : 1;
  CHECK_REPLAY(deps[j] == mixer);
  for (auto parent : a.from.at(node))
    if (parent != w.hc[1]) CHECK_REPLAY(mapped(parent) == deps[1-j]);
  const int port = data[j].from_port;
  if (replace && arm == 3)
    CHECK_REPLAY(port == port3 && data[j].type == (controlled ? cudaGraphDependencyTypeDefault
                                                              : cudaGraphDependencyTypeProgrammatic));
  if (!site) {
    cudaFuncAttributes info{};
    int active;
    CUDA_CHECK(cudaFuncGetAttributes(&info, h.func));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, h.func, 128, 0));
    CHECK_REPLAY(active);
    fprintf(stderr, "ISSUE_ROUTER_GRID %d %d %d %d %d %zu %d\n", p.rank, p.id, arm,
            p.rows, info.numRegs, info.localSizeBytes, active);
  }
  fprintf(stderr, "ISSUE_ROUTER %d %d %d %d %d %d %d %d\n", p.rank, p.id, w.m, arm,
          int(replace), int(replace && arm >= 2), int(data[j].type), port);
}
#endif

struct Readers {
  std::vector<Node> cohort[3];
  Node query = nullptr;
  size_t bytes[3] = {};
};

#ifdef DGPP_HY41_FOLD
#include "issue_projection.cuh"
#include "issue_oracle.cuh"
#include "issue_direct.cuh"
#endif

Readers inventory(const Plan& p, const Graph& a, const std::vector<Node>& bus,
                  const Interval& w, const std::unordered_map<Node,bool>& readers) {
  Readers jobs;
  std::unordered_map<const void*,int> kind;
  for (int k = 0; k < 6; ++k) {
    const auto g = argument<Group>(params(w.product[k]), 0);
    for (int j = 0; j < g.count; ++j) kind[g.p[j].w.packed] = k;
  }
  auto add = [&](Node n, int band, size_t bytes) {
    const auto h = params(n);
    CHECK_REPLAY(h.blockDim.x == 256 && h.gridDim.x == 16 && h.gridDim.y == 1 &&
                 !h.extra && !h.sharedMemBytes);
    jobs.cohort[band].push_back(n);
    jobs.bytes[band] += bytes;
  };
  for (auto [n, _] : readers) {
    const auto h = params(n);
    const auto it = kind.find(argument<const void*>(h, 0));
    if (it == kind.end()) continue;
    int k = it->second;
    const size_t bytes = a.has(n, "prefetch_ffn_input") ? 4u << 20 : 16*argument<size_t>(h, 1);
    if (k == 3) {
      CHECK_REPLAY(!jobs.query && bytes == (6u << 20) &&
                   a.from.at(n) == std::vector<Node>{w.product[1]} &&
                   a.to.at(n) == std::vector<Node>{bus[w.m+3]});
      jobs.query = n;
    }
    add(n, k < 3 ? 0 : k < 5 ? 1 : 2, bytes);
  }
  // The attention and router readers are not in the packed address map.
  for (Node n : a.to.at(bus[w.m+2])) {
    if (!a.has(n, "prefetch_kv_b")) continue;
    const auto h = params(n);
    CHECK_REPLAY(argument<size_t>(h, 1)*16 == (7u << 20) &&
                 a.to.at(n) == std::vector<Node>{w.product[4]});
    add(n, 1, 7u << 20);
  }
  for (Node n : a.from.at(bus[w.m+4])) {
    if (!a.has(n, "l2_prefetch_kernel")) continue;
    CHECK_REPLAY(argument<size_t>(params(n), 1)*16 == (3u << 20) &&
                 a.from.at(n) == std::vector<Node>{w.product[4]});
    add(n, 2, 3u << 20);
  }
  CHECK_REPLAY(jobs.query && jobs.cohort[0].size() == 5 &&
               jobs.cohort[1].size() == (p.rows == 1 ? 2 : 3) &&
               jobs.cohort[2].size() == (p.rows >= 3 ? 1 : p.rows == 1 ? 4 : 3));
  return jobs;
}
}  // namespace issue

template<class Map>
void issue_schedule(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
                    const std::vector<Node>& bus, const Interval& w,
                    const std::unordered_map<Node,bool>& readers, int site, int arm) {
  const auto jobs = issue::inventory(p, a, bus, w, readers);
#ifdef DGPP_HY41_FOLD
  if (issue::oracle_mode()) {
    issue::oracle(p, t, a, mapped, bus, w, site, arm);
    if (arm == 4) return;
  }
  if (issue::experiment == issue::Direct) issue::direct(p, t, a, mapped, bus, w, site, arm);
  if (issue::parallel_base() ||
      (issue::early_chain() && (arm >= 2 || (arm && issue::experiment == issue::Fork)))) {
    // The Q/KV/gate reader series waits for both the last paired
    // expert reader and its product. Only the former orders reads.
    // Check the actual weight pointers and chain before removing the
    // product edge. Leave the paired reader, all joins and the gather.
    auto find_reader = [&](int k, int matrix) {
      auto product = argument<Group>(params(w.product[k]), 0);
      CHECK_REPLAY(matrix < product.count);
      Node result = nullptr;
      for (auto n : jobs.cohort[0]) {
        if (argument<const void*>(params(n), 0) == product.p[matrix].w.packed) {
          CHECK_REPLAY(!result);
          result = n;
        }
      }
      CHECK_REPLAY(result);
      return result;
    };
    auto q = find_reader(1, 0), kv = find_reader(1, 1), gate = find_reader(2, 0);
    const auto& parents = a.from.at(q);
    CHECK_REPLAY(parents.size() == 2 && a.from.at(kv) == std::vector<Node>{q} &&
                 a.from.at(gate) == std::vector<Node>{kv} &&
                 std::find(parents.begin(), parents.end(), w.product[0]) != parents.end());
    const size_t chain_bytes = (argument<size_t>(params(q), 1)+argument<size_t>(params(kv), 1)+
                                argument<size_t>(params(gate), 1))*16;
    CHECK_REPLAY(chain_bytes == (12u << 20));
    auto previous = parents[0] == w.product[0] ? parents[1] : parents[0];
    CHECK_REPLAY(previous == find_reader(0, 0) || previous == find_reader(0, 1));
    Node product = mapped(w.product[0]), first = mapped(q);
    Node incoming[2];
    cudaGraphEdgeData edges[2];
    size_t count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependencies(first, incoming, edges, &count));
    CHECK_REPLAY(count == 2);
    const int index = incoming[0] == product ? 0 : 1;
    CHECK_REPLAY(incoming[index] == product && incoming[1-index] == mapped(previous));
    CUDA_CHECK(cudaGraphRemoveDependencies(t, &product, &first, edges+index, 1));
    if (issue::parallel_base() || (issue::experiment == issue::Fork && arm >= 2)) {
      // The 12 MiB series normally starts after two reads for the
      // paired output. Fork Q_A and KV_A after one or zero of those
      // reads. The gate must still wait for both series to finish.
      const auto paired = find_reader(0, 0);
      CHECK_REPLAY(previous == find_reader(0, 1) &&
                   a.from.at(previous) == std::vector<Node>{paired});
      Node last = mapped(previous), join = mapped(gate), initial = mapped(paired);
      auto* prior = edges+1-index;
      CUDA_CHECK(cudaGraphRemoveDependencies(t, &last, &first, prior, 1));
      CUDA_CHECK(cudaGraphAddDependencies(t, &last, &join, prior, 1));
      if (arm == 2 && !issue::parallel_base()) {
        CUDA_CHECK(cudaGraphAddDependencies(t, &initial, &first, prior, 1));
      } else {
        // Mirror every parent of the paired reader, including any
        // dependency on the previous layer's reader. Preserve edge types.
        size_t size = 0;
        CUDA_CHECK(cudaGraphNodeGetDependencies(initial, nullptr, nullptr, &size));
        CHECK_REPLAY(size && size == a.from.at(paired).size());
        std::vector<Node> from(size), to(size, first);
        std::vector<cudaGraphEdgeData> data(size);
        CUDA_CHECK(cudaGraphNodeGetDependencies(initial, from.data(), data.data(), &size));
        CUDA_CHECK(cudaGraphAddDependencies(t, from.data(), to.data(), data.data(), size));
        if (issue::experiment == issue::Drain || issue::projection_study())
          issue::drain(p, t, a, mapped, bus[w.m], w.m, arm, paired, q);
      }
    }
  }
  if (issue::experiment == issue::Feed && arm >= 2) {
    // Change only the launch edge into the first feed-forward reader.
    // Its previous reader, the router branch and all joins stay in place.
    Node first = nullptr;
    for (Node reader : jobs.cohort[2]) {
      const auto& parents = a.from.at(reader);
      if (parents.size() != 2 ||
          std::find(parents.begin(), parents.end(), w.product[4]) == parents.end()) continue;
      CHECK_REPLAY(!first);
      first = reader;
    }
    CHECK_REPLAY(first);
    change_edge(t, mapped(w.product[4]), mapped(first), mapped(w.value), 0);
  }
  if (arm || issue::parallel_base()) issue::fold(p, t, a, mapped, bus, w, site, arm);
  else CHECK_REPLAY(audit);
  if (issue::experiment == issue::Supplement) issue::supplement(p, t, a, w, jobs, mapped, arm);
  if (issue::experiment == issue::Balance) issue::balance(p, a, w, jobs, mapped, arm);
  if (issue::projection_study()) issue::projections(p, mapped, w, arm);
  if (issue::router_study()) issue::route_early(p, t, a, mapped, w, site, arm);
#else
  auto omit = [&](Node n) {
    // Retain the dependency wait, grid and joins. Empty work still
    // costs a grid launch and may release subsequent readers earlier.
    auto h = params(n);
    h.func = reinterpret_cast<void*>(blank);
    h.kernelParams = nullptr;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &h));
  };
  if (issue::delivery()) {
    if (issue::residual() && arm) issue::residual_pair(p, t, a, mapped, bus, w, site, arm);
    else if (arm) issue::move_delivery(p, t, a, mapped, bus, w, site, arm);
    if (arm == 4) return;
  } else if (issue::experiment == issue::Query) {
    if (arm == 1 || arm == 2)
      change_edge(t, mapped(w.product[1]), mapped(jobs.query),
                  mapped(arm == 1 ? w.product[0] : bus[w.m+2]), 0);
    if (arm == 3) omit(jobs.query);
  } else if (arm) {
    for (Node n : jobs.cohort[arm-1]) omit(n);
  }
#endif
  fprintf(stderr, "ISSUE_PLAN %d %d %d %d %d %zu %zu %zu\n", p.rank, p.id, w.m, arm,
          int(issue::experiment), jobs.bytes[0], jobs.bytes[1], jobs.bytes[2]);
}
