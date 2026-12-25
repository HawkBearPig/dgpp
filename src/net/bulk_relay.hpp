#pragma once

// Passes the bulk traffic and the longer latency rows of two opposite nodes of
// a two-lane ring of four through the host between them.
//
// Opposite nodes share no cable. A network card can forward between them, but
// its forwarding queues hold 64 KiB at the driver's default depth and a bulk
// stripe is 256 KiB sent at line rate, so stripes that meet at a port lose
// frames. Here the sender's bulk queue pair ends at the node in between. That
// node receives each {payload, doorbell} pair whole and sends the same pair on
// over its own queue pair to the destination. The slots, sequence numbers,
// placement hashes and credits stay between the two ends, whose credits also
// bound what the relay can hold.
//
// A latency row is an RDMA WRITE into the destination's slab with an arrival
// flag behind it. Its sender hands the relay the payload and a BusRelayRow,
// and the relay posts that WRITE and flag. The write ring's own reuse rule
// bounds these. A receiver that has none posted makes the sender retry.
//
// The design follows the ring4 host relay of dgx-spark-networking (see NOTICE).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <infiniband/verbs.h>

#include "net/bus_types.hpp"
#include "net/verbs.hpp"

namespace dgpp::net {

// Receive buffers per direction: twice the bulk window. The sender may reuse a
// slot as soon as the destination credits it, which can be before the relay
// has seen its own send complete.
inline constexpr uint32_t kRelaySlots = 64;

class BulkRelay {
 public:
  explicit BulkRelay(size_t stripe_bytes) : stripe_bytes_(stripe_bytes) {}
  ~BulkRelay() { stop(); }

  BulkRelay(const BulkRelay&) = delete;
  BulkRelay& operator=(const BulkRelay&) = delete;

  // Creates a queue pair on `device` that `peer` can use on `lane` for traffic
  // to someone else. Returns its number for the rendezvous, or 0 on failure.
  // Which ports carry traffic is known once the rendezvous table is.
  uint32_t add_port(int peer, size_t lane, VerbsDevice& device, std::string* error);

  // Joins ranks a and b on `lane`: connects both ports to the ranks' bulk
  // queue pairs for each other and posts every receive.
  bool splice(size_t lane, int a, const BusLaneEndpoint& a_end, int b, const BusLaneEndpoint& b_end,
              std::string* error);

  // Frees the ports nothing was spliced to and starts the relay thread on
  // `cpu` (-1 leaves it to the scheduler). Does nothing without a splice.
  bool start(int cpu, std::string* error);

  // Lets traffic between the other two ranks finish, then tears down.
  void stop();

  bool failed() const { return failed_.load(std::memory_order_acquire); }
  std::string error() const;

  // Bulk stripes and pieces of latency rows passed on since start().
  uint64_t stripes() const;
  uint64_t rows() const;

 private:
  struct Port {
    int peer = -1;
    size_t lane = 0;
    VerbsDevice* device = nullptr;
    ibv_comp_channel* channel = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    bool inline_doorbell = false;
    Port* other = nullptr;  // the port this one is spliced to
    // What `peer` sent, and its registrations for receiving here and for
    // sending from the other port.
    uint8_t* buffer = nullptr;
    ibv_mr* receive_mr = nullptr;
    ibv_mr* send_mr = nullptr;
    uint32_t bytes[kRelaySlots] = {};
    std::atomic<uint64_t> stripes{0};
    std::atomic<uint64_t> rows{0};
    uint64_t total_bytes = 0;

    ~Port();
  };

  size_t slot_stride() const { return stripe_bytes_ + sizeof(StartSlot); }
  Port* find(int peer, size_t lane) const;
  bool prepare(Port& port, std::string* error);
  bool post_receive(Port& port, uint32_t slot, std::string* error);
  bool pass_on(Port& from, uint32_t slot, bool row, std::string* error);
  // Handles the port's completions. Returns how many there were, or -1.
  int pump(Port& port, std::string* error);
  int pump_all();
  void run(int cpu);
  void sleep_until_work();
  void fail(const std::string& reason);

  size_t stripe_bytes_;
  std::vector<std::unique_ptr<Port>> ports_;
  std::thread thread_;
  int wake_fd_ = -1;
  std::atomic<bool> stopping_{false};
  std::atomic<bool> failed_{false};
  mutable std::mutex error_mu_;
  std::string error_;
};

}  // namespace dgpp::net
