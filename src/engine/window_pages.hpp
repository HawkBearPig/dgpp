#pragma once
// Host ownership of a bounded set of physical pages behind a logical
// sliding-window block table. Active requests and saved prefixes each own
// one reference. Count distinct pinned pages separately so optional pins
// cannot consume the reserve required to advance *every* active request.
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace dgpp {

class WindowPages {
 public:
  void init(int requests, int logical, int active, int pins, int block_tokens, int history,
            int active_pool = 0) {
    if (requests <= 0 || logical <= 0 || active <= 0 || pins <= 0 || block_tokens <= 0 || history <= 0 ||
        int64_t{requests} * active + pins >= INT32_MAX || !pages_.empty())
      throw std::invalid_argument("invalid sliding page pool geometry");
    block_ = block_tokens;
    history_ = history;
    limit_ = pins;
    active_ = active;
    if (!active_pool) active_pool = requests * active;
    if (active_pool < active || active_pool > requests * active)
      throw std::invalid_argument("invalid aggregate sliding page reserve");
    pages_.resize(1 + active_pool + pins);  // zero is reserved for inactive batch rows
    free_.reserve(pages_.size());
    for (int i = static_cast<int>(pages_.size()) - 1; i > 0; --i) free_.push_back(i);
    slots_.resize(requests);
    for (auto& slot : slots_) slot.ids.resize(logical);
  }

  bool enabled() const { return !slots_.empty(); }
  int pinned() const { return pinned_; }
  int used() const { return enabled() ? static_cast<int>(pages_.size() - free_.size()) - 1 : 0; }
  int available() const { return limit_ - pinned_ - reserved_; }
  int count(int64_t pos) const { return past(pos) - begin(pos); }

  // Claims are made in cache priority order, before the walk reaches
  // any of its cuts. Earlier cuts and other writers cannot spend them.
  void reserve(int64_t pos) {
    if (count(pos) > available()) throw std::logic_error("sliding window over-reservation");
    reserved_ += count(pos);
  }
  void cancel(int64_t pos) {
    if (count(pos) > reserved_) throw std::logic_error("unbalanced sliding window reservation");
    reserved_ -= count(pos);
  }

  // The readable history starts at 'keep - history'. The next write
  // starts at 'pos'. A verify retains the extra rows back to 'keep' until
  // rollback and snapshots behind the proposed position are resolved.
  // Only a shared tail can need copying. The callbacks order the copy and
  // publication of just the changed table range on the consumer stream.
  template <class Copy, class Publish>
  void prepare(int req, int64_t keep, int64_t pos, int64_t end, Copy copy, Publish publish) {
    Slot& s = slots_.at(req);
    const int first = begin(keep), last = past(end), write = static_cast<int>(pos / block_);
    if (keep < 0 || keep > pos || pos > end || last > static_cast<int>(s.ids.size()) ||
        last - first > active_ || (pos > 0 && (s.lo > begin(pos) || s.hi < past(pos))))
      throw std::logic_error("sliding window lost live history or exceeded its reservation");
    while (s.lo < first) drop(s.ids[s.lo++]);
    // Retract unused lookahead too. A later prefill can spend the
    // aggregate append reserve released by this walk.
    while (s.hi > last) drop(s.ids[--s.hi]);
    s.shared_end = std::min(s.shared_end, s.hi);
    int dirty = s.hi;
    // Usually all of the planned writes are already private. Only blocks
    // covered by an earlier snapshot or attach can have multiple owners.
    for (int i = write; i < std::min(s.shared_end, last); ++i) {
      const int id = s.ids[i];
      if (pages_[id].refs == 1) continue;
      const int next = take();
      if (i == write && pos % block_) copy(id, next);
      drop(id);
      s.ids[i] = next;
      dirty = std::min(dirty, i);
    }
    if (last >= s.shared_end) s.shared_end = std::min(s.shared_end, write);
    while (s.hi < last) s.ids[s.hi++] = take();
    if (dirty < s.hi) publish(dirty, s.ids.data() + dirty, s.hi - dirty);
  }

  void close(int req) {
    Slot& s = slots_.at(req);
    for (int i = s.lo; i < s.hi; ++i) drop(s.ids[i]);
    s.lo = s.hi = s.shared_end = 0;
  }

  bool fits(int req, int64_t pos) const {
    if (req < 0) return count(pos) <= available();
    const Slot& s = slots_.at(req);
    if (s.lo > begin(pos) || s.hi < past(pos))
      throw std::logic_error("snapshot outside active sliding window");
    int extra = 0;
    for (int i = begin(pos); i < past(pos); ++i) extra += pages_[s.ids[i]].pins == 0;
    return extra <= available();
  }

  void pin(int req, int64_t pos, std::span<int32_t> out) {
    if (static_cast<int>(out.size()) != count(pos) || !fits(req, pos))
      throw std::logic_error("invalid sliding window pin");
    Slot& s = slots_[req];
    std::copy_n(s.ids.data() + begin(pos), out.size(), out.data());
    for (int id : out) {
      ++pages_[id].refs;
      if (++pages_[id].pins == 1) ++pinned_;
    }
    s.shared_end = std::max(s.shared_end, past(pos));
  }

  void unpin(std::span<const int32_t> ids) {
    for (int id : ids) {
      if (pages_.at(id).pins <= 0) throw std::logic_error("unbalanced sliding window pin");
      if (--pages_[id].pins == 0) --pinned_;
      drop(id);
    }
  }

  template <class Publish>
  void attach(int req, int64_t pos, std::span<const int32_t> ids, Publish publish) {
    Slot& s = slots_.at(req);
    if (s.hi || static_cast<int>(ids.size()) != count(pos) || past(pos) > static_cast<int>(s.ids.size()))
      throw std::logic_error("invalid sliding window attach");
    for (int id : ids)
      if (pages_.at(id).pins <= 0) throw std::logic_error("unowned sliding window page");
    s.lo = begin(pos);
    s.hi = s.shared_end = past(pos);
    for (int id : ids) ++pages_[id].refs;
    std::copy(ids.begin(), ids.end(), s.ids.begin() + s.lo);
    publish(s.lo, s.ids.data() + s.lo, s.hi - s.lo);
  }

 private:
  struct Page { int refs = 0, pins = 0; };
  struct Slot {
    std::vector<int32_t> ids;
    int lo = 0, hi = 0, shared_end = 0;
  };
  std::vector<Slot> slots_;
  std::vector<Page> pages_;
  std::vector<int32_t> free_;
  int block_ = 0, history_ = 0, limit_ = 0, active_ = 0, pinned_ = 0, reserved_ = 0;
  int begin(int64_t pos) const { return static_cast<int>(std::max<int64_t>(0, pos - history_) / block_); }
  int past(int64_t pos) const { return static_cast<int>((pos + block_ - 1) / block_); }
  int take() {
    if (free_.empty()) throw std::logic_error("sliding window active reserve exhausted");
    const int id = free_.back();
    free_.pop_back();
    pages_[id].refs = 1;
    return id;
  }
  void drop(int id) {
    if (--pages_[id].refs == 0) free_.push_back(id);
  }
};

}  // namespace dgpp
