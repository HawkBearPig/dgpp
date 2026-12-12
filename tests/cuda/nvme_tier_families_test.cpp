// The NVMe cold tier on the session-core families (issue #26, 2026-10-28):
// MiMo-V2.6-Flash, Flint and Qwen3.5 on their synthetic tiny checkpoints.
// For each, a snapshot at one full block plus a partial is spilled to a
// slab file and restored into another arena slot and fresh pool blocks;
// the blob and every plane of every block read back bitwise, and a
// request attached to the restored entry prefills its suffix and takes its
// first step bitwise the cold run. The geometry check at enable time
// guards a plane the family forgot to list; this guards a side table
// outside the planes, which only a restore's arithmetic would show.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "engine/nvme_tier.hpp"
#include "engine/prefix_arena.hpp"
#include "dory_fixture.hpp"
#include "ergo_fixture.hpp"
#include "flint_fixture.hpp"
#include "inkling2_fixture.hpp"
#include "mimo_fixture.hpp"
#include "models/ergo/forward.hpp"
#include "models/flint/forward.hpp"
#include "models/inkling2/forward.hpp"
#include "models/dory/forward.hpp"
#include "models/mimo/forward.hpp"
#include "engine/boundary_reducer.hpp"
#include "models/qwen/forward.hpp"
#include "models/qwen/model35.hpp"
#include "qwen35_fixture.hpp"
#include "qwen_fixture.hpp"
#include "sched/disk_cache.hpp"
#include "serve/nvme_cache_check.hpp"

namespace fs = std::filesystem;

namespace {

void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// With only linear attention and no drafter, the recurrent and convolution
// state lives entirely in the snapshot. There are no paged K/V blocks.
void check_qwen_recurrent_snapshot(const std::string& base) {
  std::string text = qwenfx::tiny_text_json();
  const std::string full = "full_attention";
  text.replace(text.find(full), full.size(), "linear_attention");
  const auto config = dgpp::minijson::parse(text);
  const auto quant = dgpp::minijson::parse(qwenfx::tiny_quant_json());
  const auto cfg = dgpp::QwenTextConfig::parse(config.root, &quant.root);
  const std::string dir = base + "/qwen-recurrent";
  qwenfx::write_fixture(cfg, dir, text.c_str());
  dgpp::QwenModel m(cfg, dir, 64, 256, dgpp::QwenResidency::Resident, nullptr, 0, 1, 2);
  require(m.kv_block_tokens() == 0 && m.cache_planes().empty(), "expected a Qwen model without a paged pool");
  dgpp::PrefixArena<dgpp::QwenModel> arena(&m, 2);
  const std::vector<int64_t> prompt{1, 2, 3, 4};
  m.session_prefill(0, prompt);
  arena.snapshot(0, 0, 4);
  const auto cold = m.session_step(0, 5);
  m.session_close(0);
  arena.attach(1, 0);
  require(bitwise(cold.logits, m.session_step(1, 5).logits), "RAM restore changed the next logits");
  m.session_close(1);

  dgpp::sched::SchedulerEngine::DiskEnable en;
  en.slab_path = base + "/qwen-recurrent.slab";
  en.capacity_bytes = size_t{64} << 20;
  en.chunk_bytes = size_t{1} << 20;
  en.allow_buffered = true;
  dgpp::NvmeTier<dgpp::QwenModel> tier(&m, &arena, en);
  const auto wait = [&](uint64_t op) {
    for (int i = 0; i < 4000; ++i) {
      tier.pump();
      for (const auto& c : tier.poll())
        if (c.op == op) return c.ok;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error("Qwen NVMe operation timed out");
  };
  dgpp::sched::SchedulerEngine::DiskSpill spill;
  spill.op = 1;
  spill.slot = 0;
  spill.blob_page = 0;
  spill.ids = prompt;
  spill.ids_page = tier.blob_pages();
  spill.ids_pages = 1;
  tier.spill_begin(spill);
  require(wait(1), "Qwen snapshot spill failed");

  dgpp::sched::SchedulerEngine::DiskRestore restore;
  restore.op = 2;
  restore.slot = 1;
  restore.position = 4;
  restore.blob_page = 0;
  restore.mtp_position = arena.meta(0).mtp_position;
  tier.restore_begin(restore);
  require(wait(2), "Qwen snapshot restore failed");
  arena.attach(1, 1);
  require(bitwise(cold.logits, m.session_step(1, 5).logits), "NVMe restore changed the next logits");
  m.session_close(1);
  std::printf("[ OK ] Qwen recurrent snapshot restored bitwise without paged K/V\n");
}

std::vector<int64_t> tokens(int vocab, int n, uint64_t seed) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = seed;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(5 + s % static_cast<uint64_t>(vocab - 5));
  }
  return t;
}

template <class Model>
void check_tier(Model& m, int vocab, const std::string& family, const std::string& slab_dir,
                size_t logical_block = 0, size_t logical_blob = 0) {
  const int64_t bt = m.kv_block_tokens();
  require(bt > 0 && bt <= 100, family + ": a paged pool with blocks of at most 100 tokens");
  const int64_t cut = bt + 4;  // one full block and a four-token partial
  const std::vector<int64_t> A = tokens(vocab, static_cast<int>(bt + 12), 0x9E3779B97F4A7C15ull);
  const std::vector<int64_t> bounds{cut};
  dgpp::PrefixArena<Model> arena(&m, /*slots=*/2);
  typename Model::SnapshotRequest snap = arena.request(0, cut);
  const typename Model::Outputs cold = m.session_prefill(0, A, bounds, &snap);
  arena.commit(0, snap);
  require(arena.filled(0) && arena.meta(0).position == cut, family + ": the snapshot is in slot 0");
  require(arena.meta(0).full_blocks.size() == 1 && arena.meta(0).partial_block >= 0,
          family + ": one full block and a partial");
  const typename Model::Outputs cold_step = m.session_step(0, A.back());
  m.session_close(0);
  const int64_t blocks_before = m.kv_blocks_in_use();

  fs::remove_all(slab_dir);
  fs::create_directories(slab_dir);
  dgpp::sched::SchedulerEngine::DiskEnable en;
  en.slab_path = slab_dir + "/rank0.slab";
  en.capacity_bytes = size_t{256} << 20;
  en.logical_block_bytes = logical_block;
  en.logical_blob_bytes = logical_blob;
  en.chunk_bytes = logical_block ? (logical_block + 4095) / 4096 * 4096 : size_t{4} << 20;
  en.rank = 0;
  en.allow_buffered = true;
  dgpp::NvmeTier<Model> tier(&m, &arena, en);
  require(tier.block_bytes() == dgpp::cache_block_bytes(m.cache_planes()), family + ": the record is the planes' bytes");
  if (logical_block) {
    require(tier.block_bytes() < logical_block, family + ": expected a smaller K/V shard");
    require(tier.page_bytes() == en.chunk_bytes, family + ": one shared page per chunk");
    require(tier.blob_pages() == static_cast<int64_t>((logical_blob + en.chunk_bytes - 1) / en.chunk_bytes),
            family + ": shared blob pages");
    require(arena.bytes() + en.chunk_bytes < logical_blob, family + ": expected at least one padding chunk");
  }
  const auto wait = [&](uint64_t op) {
    for (int i = 0; i < 4000; ++i) {
      tier.pump();
      for (const auto& c : tier.poll())
        if (c.op == op) return c.ok;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error(family + ": op " + std::to_string(op) + " never completed");
  };
  const dgpp::sched::SchedulerEngine::DiskBlocks ids = tier.entry_blocks(0);
  require(ids.identities.size() == 1 && ids.partial_identity != 0, family + ": the entry's identities");
  dgpp::sched::SchedulerEngine::DiskSpill spill;
  spill.op = 1;
  spill.slot = 0;
  spill.blob_page = 0;
  spill.pages = {tier.blob_pages()};
  spill.partial_page = tier.blob_pages() + 1;
  spill.ids.assign(A.begin(), A.begin() + cut);
  spill.ids_page = tier.blob_pages() + 2;
  spill.ids_pages = 1;
  tier.spill_begin(spill);
  require(wait(1), family + ": the spill completed");
  dgpp::sched::SchedulerEngine::DiskRestore rs;
  rs.op = 2;
  rs.slot = 1;
  rs.position = cut;
  rs.mtp_position = arena.meta(0).mtp_position;
  rs.blob_page = 0;
  rs.pages = {tier.blob_pages()};
  rs.partial_page = tier.blob_pages() + 1;
  const dgpp::sched::SchedulerEngine::DiskBlocks fresh = tier.restore_begin(rs);
  require(fresh.identities.size() == 1 && fresh.identities[0] != ids.identities[0] &&
              fresh.partial_identity != ids.partial_identity,
          family + ": the restore took fresh blocks");
  require(m.kv_blocks_in_use() == blocks_before + 2, family + ": two blocks acquired for the restore");
  require(wait(2), family + ": the restore completed");
  require(arena.filled(1) && arena.meta(1).position == cut, family + ": slot 1 adopted the restored entry");
  {
    std::vector<uint8_t> a(arena.bytes()), b(arena.bytes());
    DGPP_CUDA_OK(cudaMemcpy(a.data(), arena.slot_data(0), a.size(), cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemcpy(b.data(), arena.slot_data(1), b.size(), cudaMemcpyDeviceToHost));
    require(a == b, family + ": the restored blob differs from the spilled one");
    const auto same_block = [&](int32_t x, int32_t y) {
      for (const dgpp::CachePlane& plane : m.cache_planes()) {
        std::vector<uint8_t> p(plane.block_bytes), q(plane.block_bytes);
        DGPP_CUDA_OK(cudaMemcpy(p.data(), plane.base + static_cast<size_t>(x) * plane.block_bytes, plane.block_bytes,
                                cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(q.data(), plane.base + static_cast<size_t>(y) * plane.block_bytes, plane.block_bytes,
                                cudaMemcpyDeviceToHost));
        if (p != q) return false;
      }
      return true;
    };
    require(same_block(arena.meta(0).full_blocks[0], arena.meta(1).full_blocks[0]),
            family + ": a restored full block plane differs from the original");
    require(same_block(arena.meta(0).partial_block, arena.meta(1).partial_block),
            family + ": a restored partial block plane differs from the original");
  }
  // Attached from the restored slot, the suffix prefill and the first step
  // are bitwise the cold run's: no state outside the planes was lost.
  arena.attach(1, 1);
  const typename Model::Outputs hot =
      m.session_prefill_resume(1, std::vector<int64_t>(A.begin() + cut, A.end()), bounds);
  require(bitwise(hot.logits, cold.logits), family + ": the prefill after a restored attach differs");
  require(bitwise(m.session_step(1, A.back()).logits, cold_step.logits),
          family + ": the step after a restored attach differs");
  m.session_close(1);
  arena.release(1);
  require(m.kv_blocks_in_use() == blocks_before, family + ": the release returned the restored blocks");
  arena.release(0);
  require(m.kv_blocks_in_use() == 0, family + ": every block released");
  std::printf("[ OK ] %s: NVMe tier spill/restore bitwise, attach and step bitwise\n", family.c_str());
}

struct NoopReducer final : dgpp::BoundaryReducer {
  void reduce(uint16_t*, int, int) override {}
};

// Hybrid 4+1 EP=5 (world=5): rank 0 holds TP=4 KV planes and sliding-window
// snapshots while rank 4 (ep_only) holds zero KV planes and a 16-byte stamp.
// Both ranks must expose identical DiskCache geometry, complete spills and
// restores in lockstep (with rank 4 moving zero block/blob bytes), and agree
// on the persisted candidate_digest() across restarts.
void check_ergo_ep5_zero_plane_tier(const std::string& ckpt_dir, const std::string& slab_dir) {
  const bool prev_ep = dgpp::ErgoModel::expert_parallel();
  dgpp::ErgoModel::set_expert_parallel(true);
  try {
    const dgpp::ErgoConfig cfg = dgpp::ErgoConfig::from_checkpoint_dir(ckpt_dir);
    NoopReducer noop;
    constexpr int kWorld = 5;
    dgpp::ErgoModel m0(cfg, ckpt_dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::ErgoResidency::Resident,
                       &noop, /*tp_rank=*/0, kWorld, /*max_requests=*/2, /*mtp=*/false);
    dgpp::ErgoModel m4(cfg, ckpt_dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::ErgoResidency::Resident,
                       &noop, /*tp_rank=*/4, kWorld, /*max_requests=*/2, /*mtp=*/false);
    require(!m0.cache_planes().empty(), "Ergo 4+1 rank 0: expected non-empty KV planes");
    require(m4.cache_planes().empty(), "Ergo 4+1 rank 4 (ep_only): expected zero KV planes");

    const size_t logical_block_bytes = dgpp::ErgoModel::kv_block_bytes_static(cfg, 0, kWorld, "", dgpp::LatentFormat::kBf16);
    const size_t logical_blob_bytes = dgpp::ErgoModel::session_snapshot_bytes(cfg, kWorld, false);
    require(logical_block_bytes == dgpp::cache_block_bytes(m0.cache_planes()),
            "Ergo 4+1: static block bytes match rank 0 planes");

    const int64_t bt = m0.kv_block_tokens();
    const int64_t cut = bt + 4;
    const std::vector<int64_t> A = tokens(cfg.vocab_size, static_cast<int>(bt + 12), 0xA5A5A5A55A5A5A5Aull);
    const std::vector<int64_t> bounds{cut};

    dgpp::PrefixArena<dgpp::ErgoModel> arena0(&m0, /*slots=*/2);
    dgpp::PrefixArena<dgpp::ErgoModel> arena4(&m4, /*slots=*/2);
    auto snap0 = arena0.request(0, cut);
    auto snap4 = arena4.request(0, cut);
    (void)m0.session_prefill(0, A, bounds, &snap0);
    (void)m4.session_prefill(0, A, bounds, &snap4);
    arena0.commit(0, snap0);
    arena4.commit(0, snap4);
    m0.session_close(0);
    m4.session_close(0);
    require(m0.kv_blocks_in_use() == m4.kv_blocks_in_use(), "Ergo 4+1: lockstep pool blocks after snapshot");

    fs::remove_all(slab_dir);
    fs::create_directories(slab_dir);
    const std::string binding = "0123456789abcdef";
    const double cap_gib = 0.25;  // 256 MiB
    const size_t chunk_bytes = size_t{4} << 20;
    const auto plan0 = dgpp::serve::plan_nvme_cache(slab_dir, cap_gib, /*rank=*/0, logical_block_bytes,
                                                    logical_blob_bytes, bt, 512, /*create_directory=*/true,
                                                    /*reserve_bytes=*/0, binding, chunk_bytes, "",
                                                    /*allow_buffered=*/true);
    const auto plan4 = dgpp::serve::plan_nvme_cache(slab_dir, cap_gib, /*rank=*/4, logical_block_bytes,
                                                    logical_blob_bytes, bt, 512, /*create_directory=*/true,
                                                    /*reserve_bytes=*/0, binding, chunk_bytes, "",
                                                    /*allow_buffered=*/true);
    require(plan0.error.empty() && plan4.error.empty(), "Ergo 4+1: preflight plans succeeded");
    require(plan0.page_bytes == plan4.page_bytes && plan0.pages == plan4.pages && plan0.blob_pages == plan4.blob_pages,
            "Ergo 4+1: preflight plans match across rank 0 and rank 4");

    const auto make_cfg = [&](int rank, const dgpp::serve::NvmeCachePlan& p) {
      dgpp::sched::SchedulerEngine::DiskEnable en;
      en.slab_path = p.slab;
      en.capacity_bytes = p.capacity_bytes;
      en.chunk_bytes = chunk_bytes;
      en.rank = rank;
      en.persist = true;
      en.binding = binding;
      en.allow_buffered = true;
      en.logical_block_bytes = logical_block_bytes;
      en.logical_blob_bytes = logical_blob_bytes;
      return en;
    };
    const auto en0 = make_cfg(0, plan0);
    const auto en4 = make_cfg(4, plan4);

    const auto wait_op = [](dgpp::NvmeTier<dgpp::ErgoModel>& t, uint64_t op, const char* who) {
      for (int i = 0; i < 4000; ++i) {
        t.pump();
        for (const auto& c : t.poll())
          if (c.op == op) return c.ok;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      throw std::runtime_error(std::string(who) + ": op never completed");
    };

    {
      dgpp::NvmeTier<dgpp::ErgoModel> tier0(&m0, &arena0, en0);
      dgpp::NvmeTier<dgpp::ErgoModel> tier4(&m4, &arena4, en4);
      const auto info0 = tier0.info();
      const auto info4 = tier4.info();
      require(info0.page_bytes == plan0.page_bytes && info0.pages == plan0.pages, "Ergo 4+1 rank 0: info matches plan");
      require(info4.page_bytes == plan4.page_bytes && info4.pages == plan4.pages && info4.blob_pages == info0.blob_pages,
              "Ergo 4+1 rank 4: DiskCache geometry matches rank 0");

      dgpp::sched::SchedulerEngine::DiskSpill spill;
      spill.op = 1;
      spill.slot = 0;
      spill.blob_page = 0;
      spill.ids.assign(A.begin(), A.begin() + cut);
      spill.ids_page = info0.blob_pages;
      spill.ids_pages = 1;
      spill.pages = {info0.blob_pages + 1};
      spill.partial_page = info0.blob_pages + 2;
      tier0.spill_begin(spill);
      tier4.spill_begin(spill);
      require(wait_op(tier0, 1, "Ergo 4+1 rank 0 spill"), "Ergo 4+1 rank 0: spill ok");
      require(wait_op(tier4, 1, "Ergo 4+1 rank 4 spill"), "Ergo 4+1 rank 4: spill ok");
      require(tier4.stats().bytes_written == static_cast<int64_t>(info4.page_bytes),
              "Ergo 4+1 rank 4: zero-plane spill writes only its ids page");
      require(tier0.stats().bytes_written > tier4.stats().bytes_written,
              "Ergo 4+1 rank 0: KV rank writes blocks + blob + ids");

      // Persist an identical DiskCache index on both ranks with each rank's
      // own CRC digest.
      dgpp::sched::DiskCache::Header hdr;
      hdr.pages = static_cast<uint64_t>(info0.pages);
      hdr.page_bytes = info0.page_bytes;
      hdr.blob_pages = static_cast<uint64_t>(info0.blob_pages);
      hdr.block_tokens = static_cast<uint64_t>(bt);
      dgpp::sched::DiskCache::Record rec;
      rec.position = cut;
      rec.mtp_position = arena0.meta(0).mtp_position;
      rec.blob_page = spill.blob_page;
      rec.block_pages = spill.pages;
      rec.partial_page = spill.partial_page;
      rec.ids_pages = static_cast<uint32_t>(spill.ids_pages);
      const std::vector<int64_t> rec_pages = dgpp::sched::DiskCache::record_pages(rec, info0.blob_pages);
      const std::vector<uint8_t> idx_bytes = dgpp::sched::DiskCache::write(hdr, {rec});
      tier0.persist_index(idx_bytes, {tier0.pages_digest(rec_pages, static_cast<uint64_t>(cut))});
      tier4.persist_index(idx_bytes, {tier4.pages_digest(rec_pages, static_cast<uint64_t>(cut))});

      // Restore on both ranks and verify lockstep pool blocks + bitwise stamp.
      dgpp::sched::SchedulerEngine::DiskRestore rs;
      rs.op = 2;
      rs.slot = 1;
      rs.position = cut;
      rs.mtp_position = arena0.meta(0).mtp_position;
      rs.blob_page = spill.blob_page;
      rs.pages = spill.pages;
      rs.partial_page = spill.partial_page;
      (void)tier0.restore_begin(rs);
      (void)tier4.restore_begin(rs);
      require(m0.kv_blocks_in_use() == m4.kv_blocks_in_use(), "Ergo 4+1: lockstep blocks after restore_begin");
      require(wait_op(tier0, 2, "Ergo 4+1 rank 0 restore"), "Ergo 4+1 rank 0: restore ok");
      require(wait_op(tier4, 2, "Ergo 4+1 rank 4 restore"), "Ergo 4+1 rank 4: restore ok");
      require(tier4.stats().bytes_read == 0, "Ergo 4+1 rank 4: zero-plane restore reads 0 disk bytes");

      DGPP_CUDA_OK(cudaStreamSynchronize(m4.stream()));
      std::vector<uint8_t> s0(arena4.bytes()), s1(arena4.bytes());
      DGPP_CUDA_OK(cudaMemcpy(s0.data(), arena4.slot_data(0), s0.size(), cudaMemcpyDeviceToHost));
      DGPP_CUDA_OK(cudaMemcpy(s1.data(), arena4.slot_data(1), s1.size(), cudaMemcpyDeviceToHost));
      require(s0 == s1, "Ergo 4+1 rank 4: restored stamp matches spilled stamp");

      arena0.release(1);
      arena0.release(0);
      arena4.release(1);
      arena4.release(0);
    }

    // Reopen both tiers under the same binding: restart adoption must agree.
    require(dgpp::serve::check_nvme_cache_reuse(plan0, binding, 0, bt).empty(),
            "Ergo 4+1 rank 0: check_nvme_cache_reuse passed");
    require(dgpp::serve::check_nvme_cache_reuse(plan4, binding, 4, bt).empty(),
            "Ergo 4+1 rank 4: check_nvme_cache_reuse passed");
    {
      dgpp::NvmeTier<dgpp::ErgoModel> reopen0(&m0, &arena0, en0);
      dgpp::NvmeTier<dgpp::ErgoModel> reopen4(&m4, &arena4, en4);
      require(reopen0.candidate_digest() != "0", "Ergo 4+1 rank 0: persisted index reloaded");
      require(reopen0.candidate_digest() == reopen4.candidate_digest(),
              "Ergo 4+1: rank 0 and ep_only rank 4 agree on persisted candidate_digest");
      std::vector<uint8_t> raw0(reopen0.page_bytes()), raw4(reopen4.page_bytes());
      require(reopen0.read_pages(reopen0.blob_pages(), 1, raw0.data()), "Ergo 4+1 rank 0: read_pages ids");
      require(reopen4.read_pages(reopen4.blob_pages(), 1, raw4.data()), "Ergo 4+1 rank 4: read_pages ids");
      require(std::memcmp(raw0.data(), A.data(), static_cast<size_t>(cut) * sizeof(int64_t)) == 0 &&
                  std::memcmp(raw4.data(), A.data(), static_cast<size_t>(cut) * sizeof(int64_t)) == 0,
              "Ergo 4+1: recovered token ids match on both rank 0 and rank 4");
    }
    std::printf("[ OK ] Ergo 4+1 EP=5: NVMe tier zero-plane rank 4 spill/restore/persist matches rank 0\n");
  } catch (...) {
    dgpp::ErgoModel::set_expert_parallel(prev_ep);
    throw;
  }
  dgpp::ErgoModel::set_expert_parallel(prev_ep);
}

}  // namespace

int main() {
  try {
    const std::string base = (fs::temp_directory_path() / "dgpp_nvme_tier_families").string();
    fs::remove_all(base);
    fs::create_directories(base);
    check_qwen_recurrent_snapshot(base);
    {
      const std::string dir = base + "/dory";
      const dgpp::DoryConfig cfg = doryfx::tiny_config();
      doryfx::write_fixture(cfg, dir);
      // Exercise the serving override too: each recurrent attention layer
      // must expose all three loop planes, in addition to the fixed layers.
      dgpp::DoryModel::set_recurrent_loops(3);
      for (const auto policy : {dgpp::DoryKvPolicy::PerLoop, dgpp::DoryKvPolicy::LastLoop}) {
        dgpp::DoryModel m(cfg, dir, 128, 512, dgpp::DoryResidency::Resident, 2, 8, false, policy);
        require(dgpp::cache_block_bytes(m.cache_planes()) == dgpp::DoryModel::kv_block_bytes_static(cfg, policy),
                "Dory: planned block bytes match every allocated K/V plane");
        if (policy == dgpp::DoryKvPolicy::PerLoop)
          check_tier(m, cfg.vocab_size, "Dory", base + "/dory-slab");
      }
      dgpp::DoryModel::clear_recurrent_loops();
    }
    {
      const std::string dir = base + "/mimo";
      const dgpp::MimoTextConfig cfg = mimofx::tiny_config();
      mimofx::write_fixture(cfg, dir);
      dgpp::MimoModel m(cfg, dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::MimoResidency::Resident,
                        nullptr, 0, 1, /*max_requests=*/2, /*mtp=*/false);
      check_tier(m, cfg.vocab_size, "MiMo", base + "/mimo-slab");
    }
    {
      const std::string dir = base + "/flint";
      const dgpp::FlintTextConfig cfg = flintfx::tiny_config();
      flintfx::write_fixture(cfg, dir);
      dgpp::FlintModel m(cfg, dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::FlintResidency::Resident,
                         nullptr, 0, 1, /*max_requests=*/2, /*mtp=*/false);
      check_tier(m, cfg.vocab_size, "Flint", base + "/flint-slab");
    }
    {
      // A snapshot carries the sliding layers' windows beside the full
      // layers' blocks.
      const std::string dir = base + "/ergo";
      ergofx::write_fixture(dir);
      const dgpp::ErgoConfig cfg = dgpp::ErgoConfig::from_checkpoint_dir(dir);
      dgpp::ErgoModel m(cfg, dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::ErgoResidency::Resident, nullptr,
                        0, 1, /*max_requests=*/2, /*mtp=*/false);
      check_tier(m, cfg.vocab_size, "Ergo", base + "/ergo-slab");
      check_ergo_ep5_zero_plane_tier(dir, base + "/ergo-ep5-slab");

      // Four K/V heads at TP3 split 2/1/1. Exercise the smaller shard with
      // the widest rank's disk geometry and compare its own data bitwise.
      NoopReducer local;
      auto uneven = cfg;
      uneven.local_attention_window = 512;  // make the padding span multiple chunks
      dgpp::ErgoModel narrow(uneven, dir, 128, 512, dgpp::ErgoResidency::Resident, &local, 2, 3, 2, false);
      check_tier(narrow, cfg.vocab_size, "Ergo TP3", base + "/ergo-tp3-slab",
                 dgpp::ErgoModel::kv_block_bytes_static(uneven, 0, 3, "", dgpp::LatentFormat::kBf16),
                 dgpp::ErgoModel::session_snapshot_bytes(uneven, 3, false));
    }
    {
      // A snapshot carries the convolution rings' last three positions.
      const std::string dir = base + "/inkling2";
      const dgpp::Inkling2Config cfg = ink2fx::tiny_config();
      ink2fx::write_fixture(dir);
      dgpp::Inkling2Model m(cfg, dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::Inkling2Residency::Resident,
                            nullptr, 0, 1, /*max_requests=*/2, /*mtp=*/false);
      check_tier(m, cfg.vocab_size, "Inkling 2", base + "/inkling2-slab");
    }
    {
      const std::string dir = base + "/qwen35";
      qwen35fx::write_fixture(dir);
      const dgpp::Qwen35TextConfig cfg = dgpp::Qwen35TextConfig::from_json_file(dir + "/config.json");
      dgpp::Qwen35Model m(cfg, dir, /*max_tokens=*/128, /*max_cache_tokens=*/512, dgpp::LoaderResidency::Resident,
                          nullptr, 0, 1, /*max_requests=*/2, /*decode_rows=*/8, /*mtp=*/false);
      check_tier(m, cfg.vocab_size, "Qwen3.5", base + "/qwen35-slab");
    }
    fs::remove_all(base);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
}
