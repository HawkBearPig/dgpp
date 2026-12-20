#include "loaders/ngram_cache.hpp"
#include "loaders/ngram_gather.hpp"

#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/temp_dir.hpp"
#include "common/test.hpp"

namespace {
namespace fs = std::filesystem;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::string read_bytes(const fs::path& path, size_t bytes) {
  std::string content(bytes, '\0');
  std::ifstream f(path, std::ios::binary);
  if (!f.read(content.data(), bytes)) throw std::runtime_error("short read in test fixture");
  return content;
}

struct Table {
  dgpp::test::TempDir root{"ngram-cache-test"};
  std::string dir = root.path() / "local";
  std::string a = root.path() / "shard-a", b = root.path() / "shard-b";
  std::vector<dgpp::NgramExtent> extents{{a, 2, 5}, {b, 1, 3}, {a, 8, 2}};
  Table() {
    std::ofstream(a) << "0123456789";
    std::ofstream(b) << "abcdef";
  }
  std::string stage() const { return dgpp::cache_ngram_table(dir, extents); }
};
}  // namespace

DGPP_TEST(ngram_cache_page_budget_preserves_identity_and_checks_retained_bytes) {
  Table t;
  const auto path = t.stage();
  const auto original = t.root.path() / "original";
  fs::create_hard_link(path, original);
  for (auto keep : {1u, 10u, 4096u, 0u}) {
    const auto reused = dgpp::cache_ngram_table(t.dir, t.extents, keep);
    require(reused == path && fs::equivalent(reused, original), "page budget replaced a verified copy");
  }
  {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(9);
    file.put('x');
  }
  const auto repaired = dgpp::cache_ngram_table(t.dir, t.extents, 4096);
  require(read_bytes(repaired, 10) == "23456bcd89", "corruption in the retained region went undetected");
  require(fs::equivalent(repaired, t.stage()), "repaired image unavailable with the default budget");
}

DGPP_TEST(ngram_cache_packs_ranges_and_reuses_a_complete_file) {
  Table t;
  const auto first = t.stage();
  require(read_bytes(first, 10) == "23456bcd89", "range order or offsets lost");
  const auto witness = t.root.path() / "original";
  fs::create_hard_link(first, witness);
  require(fs::equivalent(t.stage(), witness), "cache hit rewrote a complete entry");
  // The launcher may reach the same Hub snapshot and local directory
  // through different aliases on a later boot.
  const auto alias = t.root.path() / "tables";
  fs::create_directory_symlink(t.dir, alias);
  t.dir = alias;
  fs::create_symlink(t.a, t.root.path() / "snapshot-shard-a");
  t.extents[0].path = t.root.path() / "snapshot-shard-a";
  require(fs::equivalent(t.stage(), witness), "a path alias caused an unnecessary copy");
  t.extents[0].offset++;
  require(read_bytes(t.stage(), 10) == "34567bcd89", "another rank's slice reused the entry");
  t.extents[0].offset--;
  // Same path, file size and slice geometry, different weights.
  const auto replacement = t.root.path() / "replacement";
  std::ofstream(replacement) << "uvwxyz";
  fs::rename(replacement, t.b);
  require(read_bytes(t.stage(), 10) == "23456vwx89", "updated source reused old weights");
  require(read_bytes(witness, 10) == "23456bcd89", "existing mapping was modified");
  require(read_bytes(t.a, 10) == "0123456789", "source was modified");
}

DGPP_TEST(ngram_cache_recovers_from_corruption_truncation_and_interrupted_copies) {
  Table t;
  const auto path = t.stage();
  std::fstream(path, std::ios::in | std::ios::out).put('x');
  require(read_bytes(t.stage(), 10) == "23456bcd89", "corrupt bytes survived cache validation");
  fs::resize_file(path, 3);
  require(read_bytes(t.stage(), 10) == "23456bcd89", "short entry reused");
  fs::remove(path);
  std::ofstream(path + ".partial") << "killed writer";
  auto peer = std::async(std::launch::async, [&] { return t.stage(); });
  require(read_bytes(t.stage(), 10) == "23456bcd89", "partial bytes served");
  require(peer.get() == path && !fs::exists(path + ".partial"), "concurrent writers disagreed");
}

DGPP_TEST(ngram_cache_refuses_incomplete_sources_and_bad_destinations) {
  Table t;
  t.extents[1].bytes = 12;
  bool refused = false;
  try {
    (void)t.stage();
  } catch (const std::runtime_error&) {
    refused = true;
  }
  require(refused && !fs::exists(t.dir), "oversize source published a file");
  t.extents[1].bytes = 3;
  std::ofstream(t.dir) << "occupied";
  refused = false;
  try {
    (void)t.stage();
  } catch (const std::runtime_error&) {
    refused = true;
  }
  require(refused, "unavailable local cache silently fell back to checkpoint");
}

DGPP_TEST(ngram_advice_covers_only_pages_touched_by_the_row) {
  const size_t page = dgpp::ngram::page_bytes();
  std::vector<uint8_t> bytes(5 * page);
  const auto base = reinterpret_cast<uintptr_t>(bytes.data());
  const auto aligned = (base + page - 1) / page * page;
  for (size_t offset : {size_t{0}, page / 2, page - 10, page - 1}) {
    for (size_t width : {size_t{10}, size_t{160}, page, 2 * page + 1}) {
      const auto row = dgpp::ngram::page_range(bytes.data() + (aligned - base) + offset, width);
      require(reinterpret_cast<uintptr_t>(row.iov_base) == aligned, "incorrect page start");
      require(row.iov_len == offset + width, "prefetch beyond the requested row");
    }
  }
}
