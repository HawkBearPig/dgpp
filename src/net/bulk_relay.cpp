// The host relay between opposite nodes of a two-lane ring (see bulk_relay.hpp).

#include "net/bulk_relay.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "common/log.hpp"

namespace dgpp::net {

namespace {

using Clock = std::chrono::steady_clock;

// Work-request kinds, above the slot number in the id.
enum : uint64_t { kReceivePayload = 1, kReceiveDoorbell = 2, kSendPayload = 3, kSendDoorbell = 4 };
constexpr uint64_t relay_wr_id(uint64_t kind, uint32_t slot) { return kind << 32 | slot; }

// How long the thread polls after its last completion before it sleeps on the
// completion channels. It must outlast a decode pass (27 to 37 ms): a core
// takes up to 0.4 ms to wake, and one stream lost 2 % to that with 2 ms here.
constexpr auto kSpin = std::chrono::milliseconds(100);
// The other two ranks may still be finishing a collective when this rank
// stops: stop() waits for a quiet spell, up to a limit.
constexpr auto kQuiet = std::chrono::milliseconds(100);
constexpr auto kStopLimit = std::chrono::seconds(2);

constexpr size_t kBufferAlign = 65536;  // the largest page size of a Spark kernel

std::string errno_text(const char* what) {
  return std::string(what) + " failed errno=" + std::to_string(errno);
}

}  // namespace

BulkRelay::Port::~Port() {
  if (qp) ibv_destroy_qp(qp);
  if (cq) ibv_destroy_cq(cq);
  if (channel) ibv_destroy_comp_channel(channel);
  if (receive_mr) ibv_dereg_mr(receive_mr);
  if (send_mr) ibv_dereg_mr(send_mr);
  std::free(buffer);
}

uint64_t BulkRelay::stripes() const {
  uint64_t sum = 0;
  for (const auto& port : ports_) sum += port->stripes.load(std::memory_order_relaxed);
  return sum;
}

uint64_t BulkRelay::rows() const {
  uint64_t sum = 0;
  for (const auto& port : ports_) sum += port->rows.load(std::memory_order_relaxed);
  return sum;
}

BulkRelay::Port* BulkRelay::find(int peer, size_t lane) const {
  for (const auto& port : ports_)
    if (port->peer == peer && port->lane == lane) return port.get();
  return nullptr;
}

uint32_t BulkRelay::add_port(int peer, size_t lane, VerbsDevice& device, std::string* error) {
  auto port = std::make_unique<Port>();
  port->peer = peer;
  port->lane = lane;
  port->device = &device;
  port->channel = ibv_create_comp_channel(device.ctx());
  if (!port->channel) {
    *error = errno_text("relay completion channel");
    return 0;
  }
  const int flags = fcntl(port->channel->fd, F_GETFL);
  if (flags < 0 || fcntl(port->channel->fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    *error = errno_text("relay completion channel fcntl");
    return 0;
  }
  // Two receives and two sends a slot, all of which complete when a queue
  // pair fails.
  port->cq = ibv_create_cq(device.ctx(), 4 * kRelaySlots, nullptr, port->channel, 0);
  if (!port->cq) {
    *error = errno_text("relay create_cq");
    return 0;
  }
  ibv_qp_init_attr init{};
  init.send_cq = port->cq;
  init.recv_cq = port->cq;
  init.qp_type = IBV_QPT_RC;
  init.cap.max_send_wr = 2 * kRelaySlots;
  init.cap.max_recv_wr = 2 * kRelaySlots;
  init.cap.max_send_sge = 1;
  init.cap.max_recv_sge = 1;
  init.cap.max_inline_data = static_cast<uint32_t>(sizeof(StartSlot));
  port->qp = ibv_create_qp(device.pd(), &init);
  if (!port->qp) {
    init.cap.max_inline_data = 0;
    port->qp = ibv_create_qp(device.pd(), &init);
  }
  if (!port->qp) {
    *error = errno_text("relay create_qp");
    return 0;
  }
  port->inline_doorbell = init.cap.max_inline_data >= sizeof(StartSlot);
  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = static_cast<uint8_t>(device.port());
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE;
  if (ibv_modify_qp(port->qp, &attr, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS) != 0) {
    *error = errno_text("relay qp->INIT");
    return 0;
  }
  const uint32_t qpn = port->qp->qp_num;
  ports_.push_back(std::move(port));
  return qpn;
}

bool BulkRelay::prepare(Port& port, std::string* error) {
  const size_t bytes = (kRelaySlots * slot_stride() + kBufferAlign - 1) / kBufferAlign * kBufferAlign;
  port.buffer = static_cast<uint8_t*>(std::aligned_alloc(kBufferAlign, bytes));
  if (!port.buffer) {
    *error = "relay buffer allocation failed bytes=" + std::to_string(bytes);
    return false;
  }
  std::memset(port.buffer, 0, bytes);
  port.receive_mr = port.device->register_memory(port.buffer, bytes, IBV_ACCESS_LOCAL_WRITE, "relay receive buffer", error);
  if (!port.receive_mr) return false;
  port.send_mr = port.other->device->register_memory(port.buffer, bytes, 0, "relay send buffer", error);
  if (!port.send_mr) return false;
  for (uint32_t slot = 0; slot < kRelaySlots; ++slot)
    if (!post_receive(port, slot, error)) return false;
  return true;
}

bool BulkRelay::splice(size_t lane, int a, const BusLaneEndpoint& a_end, int b, const BusLaneEndpoint& b_end,
                       std::string* error) {
  Port* const pa = find(a, lane);
  Port* const pb = find(b, lane);
  if (!pa || !pb || pa->other || pb->other) {
    *error = "relay has no free port pair for ranks " + std::to_string(a) + " and " + std::to_string(b);
    return false;
  }
  pa->other = pb;
  pb->other = pa;
  // Receives go up before the queue pairs can take traffic.
  return prepare(*pa, error) && prepare(*pb, error) &&
         connect_rc_qp(*pa->device, pa->qp, a_end.qpn_bulk, a_end.psn_bulk, a_end.gid, error) &&
         connect_rc_qp(*pb->device, pb->qp, b_end.qpn_bulk, b_end.psn_bulk, b_end.gid, error);
}

bool BulkRelay::start(int cpu, std::string* error) {
  ports_.erase(std::remove_if(ports_.begin(), ports_.end(), [](const auto& port) { return port->other == nullptr; }),
               ports_.end());
  if (ports_.empty()) return true;
  wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (wake_fd_ < 0) {
    *error = errno_text("relay eventfd");
    return false;
  }
  for (const auto& port : ports_)
    if (port->peer < port->other->peer)
      DGPP_LOG_INFO("bulk relay: passing ranks {} and {} on lane {} through this host ({} and {}, {} x {} B each way)",
                    port->peer, port->other->peer, port->lane, port->device->name(), port->other->device->name(),
                    kRelaySlots, stripe_bytes_);
  thread_ = std::thread([this, cpu] { run(cpu); });
  return true;
}

void BulkRelay::stop() {
  if (thread_.joinable()) {
    stopping_.store(true, std::memory_order_release);
    const uint64_t one = 1;
    if (write(wake_fd_, &one, sizeof(one)) != sizeof(one)) DGPP_LOG_WARN("{}", errno_text("bulk relay: wake"));
    thread_.join();
    for (const auto& port : ports_)
      DGPP_LOG_INFO("bulk relay: rank {} to rank {} on lane {}: {} bulk stripes and {} row pieces, {:.1f} GiB", port->peer,
                    port->other->peer, port->lane, port->stripes.load(), port->rows.load(),
                    static_cast<double>(port->total_bytes) / (1ULL << 30));
  }
  if (wake_fd_ >= 0) close(wake_fd_);
  wake_fd_ = -1;
  // Both queue pairs of a splice go before either buffer they share.
  for (const auto& port : ports_) {
    if (port->qp) ibv_destroy_qp(port->qp);
    port->qp = nullptr;
  }
  ports_.clear();
}

std::string BulkRelay::error() const {
  std::lock_guard<std::mutex> lock(error_mu_);
  return error_;
}

void BulkRelay::fail(const std::string& reason) {
  {
    std::lock_guard<std::mutex> lock(error_mu_);
    error_ = reason;
  }
  // Both ends must see their queue pairs fail rather than wait for a relay
  // that has stopped.
  for (const auto& port : ports_) {
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_ERR;
    ibv_modify_qp(port->qp, &attr, IBV_QP_STATE);
  }
  failed_.store(true, std::memory_order_release);
}

bool BulkRelay::post_receive(Port& port, uint32_t slot, std::string* error) {
  const uint64_t at = reinterpret_cast<uint64_t>(port.buffer + slot * slot_stride());
  ibv_sge payload{at, static_cast<uint32_t>(stripe_bytes_), port.receive_mr->lkey};
  ibv_sge doorbell{at + stripe_bytes_, static_cast<uint32_t>(sizeof(StartSlot)), port.receive_mr->lkey};
  ibv_recv_wr wr[2]{};
  wr[0].wr_id = relay_wr_id(kReceivePayload, slot);
  wr[0].sg_list = &payload;
  wr[0].num_sge = 1;
  wr[0].next = &wr[1];
  wr[1].wr_id = relay_wr_id(kReceiveDoorbell, slot);
  wr[1].sg_list = &doorbell;
  wr[1].num_sge = 1;
  ibv_recv_wr* bad = nullptr;
  if (ibv_post_recv(port.qp, wr, &bad) != 0) {
    *error = errno_text("relay post_recv");
    return false;
  }
  return true;
}

// Sends what is in `slot` to the other rank: a bulk pair as it came, or the
// WRITEs of a latency row. The last work request completes for both.
bool BulkRelay::pass_on(Port& from, uint32_t slot, bool row, std::string* error) {
  Port& to = *from.other;
  const uint64_t at = reinterpret_cast<uint64_t>(from.buffer + slot * slot_stride());
  ibv_sge payload{at, from.bytes[slot], from.send_mr->lkey};
  ibv_sge doorbell{at + stripe_bytes_, static_cast<uint32_t>(sizeof(StartSlot)), from.send_mr->lkey};
  ibv_send_wr wr[2]{};
  wr[0].wr_id = relay_wr_id(kSendPayload, slot);
  wr[0].sg_list = &payload;
  wr[0].num_sge = 1;
  wr[0].opcode = IBV_WR_SEND;
  wr[0].next = &wr[1];
  wr[1].wr_id = relay_wr_id(kSendDoorbell, slot);
  wr[1].sg_list = &doorbell;
  wr[1].num_sge = 1;
  wr[1].opcode = IBV_WR_SEND;
  wr[1].send_flags = IBV_SEND_SIGNALED | (to.inline_doorbell ? IBV_SEND_INLINE : 0);
  if (row) {
    const BusRelayRow& order = *reinterpret_cast<const BusRelayRow*>(from.buffer + slot * slot_stride() + stripe_bytes_);
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].wr.rdma.remote_addr = order.remote_addr;
    wr[0].wr.rdma.rkey = order.rkey;
    if (order.flag_remote_addr != 0) {
      doorbell.length = sizeof(order.flag);  // the descriptor's first field
      wr[1].opcode = IBV_WR_RDMA_WRITE;
      wr[1].wr.rdma.remote_addr = order.flag_remote_addr;
      wr[1].wr.rdma.rkey = order.rkey;
    } else {
      wr[0].next = nullptr;
      wr[0].wr_id = wr[1].wr_id;
      wr[0].send_flags = IBV_SEND_SIGNALED;
    }
  }
  ibv_send_wr* bad = nullptr;
  if (ibv_post_send(to.qp, wr, &bad) != 0) {
    *error = errno_text("relay post_send");
    return false;
  }
  (row ? from.rows : from.stripes).fetch_add(1, std::memory_order_relaxed);
  from.total_bytes += from.bytes[slot];
  return true;
}

int BulkRelay::pump(Port& port, std::string* error) {
  ibv_wc wc[16];
  const int n = ibv_poll_cq(port.cq, 16, wc);
  if (n < 0) {
    *error = "relay poll_cq failed";
    return -1;
  }
  for (int i = 0; i < n; ++i) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      *error = bus_wc_error(wc[i]);
      return -1;
    }
    const uint32_t slot = static_cast<uint32_t>(wc[i].wr_id);
    switch (wc[i].wr_id >> 32) {
      case kReceivePayload:
        port.bytes[slot] = wc[i].byte_len;
        break;
      case kReceiveDoorbell:
        // The payload's completion came first on this queue pair, so the
        // whole pair is in memory.
        if (!pass_on(port, slot, (wc[i].wc_flags & IBV_WC_WITH_IMM) != 0, error)) return -1;
        break;
      case kSendDoorbell:
        // This port sent what the other one received.
        if (!post_receive(*port.other, slot, error)) return -1;
        break;
      default:
        *error = "relay completion of an unknown kind";
        return -1;
    }
  }
  return n;
}

// Completions handled over all ports, or -1 after a failure.
int BulkRelay::pump_all() {
  int handled = 0;
  for (const auto& port : ports_) {
    std::string error;
    const int n = pump(*port, &error);
    if (n < 0) {
      const std::string text = "bulk relay between ranks " + std::to_string(port->peer) + " and " +
                               std::to_string(port->other->peer) + " failed on rank " + std::to_string(port->peer) +
                               "'s side: " + error;
      // At a stop the other ranks take their queue pairs down too.
      if (!stopping_.load(std::memory_order_acquire)) DGPP_LOG_ERROR("{}", text);
      fail(text);
      return -1;
    }
    handled += n;
  }
  return handled;
}

void BulkRelay::sleep_until_work() {
  std::vector<pollfd> fds;
  for (const auto& port : ports_) fds.push_back({port->channel->fd, POLLIN, 0});
  fds.push_back({wake_fd_, POLLIN, 0});
  poll(fds.data(), fds.size(), -1);
  for (const auto& port : ports_) {
    ibv_cq* cq = nullptr;
    void* context = nullptr;
    while (ibv_get_cq_event(port->channel, &cq, &context) == 0) ibv_ack_cq_events(cq, 1);
  }
}

void BulkRelay::run(int cpu) {
  pthread_setname_np(pthread_self(), "bulk-relay");
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
      DGPP_LOG_WARN("bulk relay: could not pin to cpu {} (errno {})", cpu, errno);
    else
      DGPP_LOG_INFO("bulk relay: pinned to cpu {}", cpu);
  }
  Clock::time_point last_work = Clock::now();
  Clock::time_point stop_seen{};
  for (;;) {
    const int handled = pump_all();
    if (handled < 0) return;
    const Clock::time_point now = Clock::now();
    if (handled > 0) last_work = now;
    if (stopping_.load(std::memory_order_acquire)) {
      if (stop_seen == Clock::time_point{}) stop_seen = now;
      if (now - std::max(last_work, stop_seen) >= kQuiet || now - stop_seen >= kStopLimit) return;
      continue;
    }
    if (handled > 0 || now - last_work < kSpin) continue;
    // Ask for events, then look once more: a completion from before the
    // request raises none.
    for (const auto& port : ports_) {
      if (ibv_req_notify_cq(port->cq, 0) != 0) {
        fail("bulk relay: req_notify_cq failed");
        return;
      }
    }
    const int late = pump_all();
    if (late < 0) return;
    if (late == 0) sleep_until_work();
    last_work = Clock::now();
  }
}

}  // namespace dgpp::net
