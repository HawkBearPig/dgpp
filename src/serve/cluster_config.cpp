#include "serve/cluster_config.hpp"
#include "serve/nvme_cache_check.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "common/bf16_residency.hpp"
#include "kernels/latent_format.hpp"
#include "loaders/minijson.hpp"
#include "text/word_cache.hpp"

namespace dgpp::serve {

namespace {

using dgpp::minijson::Member;
using dgpp::minijson::Value;

[[noreturn]] void fail(const std::string& what, const std::string& msg) {
  throw std::runtime_error("cluster config " + what + ": " + msg);
}

int64_t integer(const Value& v, const std::string& key, const std::string& what,
                int64_t lo, int64_t hi) {
  if (!v.is_number() || v.as_double(0.0) != static_cast<double>(v.as_int(0)))
    fail(what, "'" + key + "' must be an integer");
  const int64_t x = v.as_int(0);
  if (x < lo || x > hi)
    fail(what, "'" + key + "' must be in [" + std::to_string(lo) + ", " +
                   std::to_string(hi) + "]");
  return x;
}

double number(const Value& v, const std::string& key, const std::string& what) {
  if (!v.is_number() || !std::isfinite(v.as_double(0.0)))
    fail(what, "'" + key + "' must be a finite number");
  return v.as_double(0.0);
}

bool boolean(const Value& v, const std::string& key, const std::string& what) {
  if (!v.is_bool()) fail(what, "'" + key + "' must be true or false");
  return v.as_bool(false);
}

std::string text(const Value& v, const std::string& key, const std::string& what) {
  if (!v.is_string()) fail(what, "'" + key + "' must be a string");
  return std::string(v.as_string());
}

}  // namespace

std::string expand_home(const std::string& path) {
  if (path.empty() || path[0] != '~') return path;
  if (path.size() > 1 && path[1] != '/') return path;
  const char* home = std::getenv("HOME");
  if (home == nullptr || !*home) return path;
  return std::string(home) + path.substr(1);
}

std::string config_digest(const std::string& canonical) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const unsigned char c : canonical) {
    h ^= c;
    h *= 0x100000001b3ull;
  }
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

ClusterConfig parse_cluster_config(const std::string& json, const std::string& what) {
  dgpp::minijson::ParseResult parsed;
  try {
    parsed = dgpp::minijson::parse(json);
  } catch (const std::exception& e) {
    fail(what, std::string("invalid JSON: ") + e.what());
  }
  const Value& root = parsed.root;
  if (!root.is_object()) fail(what, "the document must be an object");
  ClusterConfig c;
  int http_override = 0;
  bool saw_model = false, saw_nodes = false;
  for (const Member& m : root.members()) {
    const std::string& k = m.key;
    const Value& v = m.value;
    if (k == "model") {
      c.model = text(v, k, what);
      if (c.model.empty()) fail(what, "'model' must not be empty");
      saw_model = true;
    } else if (k == "nodes") {
      if (!v.is_array() || v.items().empty())
        fail(what, "'nodes' must be a non-empty array of hosts (rank = index)");
      for (const Value& n : v.items()) {
        const std::string host = text(n, "nodes[]", what);
        if (host.empty()) fail(what, "'nodes' must not contain an empty host");
        c.nodes.push_back(host);
      }
      saw_nodes = true;
    } else if (k == "world_size") {
      if (root.find("nodes"))
        fail(what, "'nodes' and 'world_size' are mutually exclusive");
      const int64_t ws = integer(v, k, what, 1, 1024);
      if (ws != 1)
        fail(what, "multi-node configurations require explicit 'nodes'; "
                   "resolve the deployment through scripts/dgpp-cluster");
      c.nodes.push_back("localhost");
      saw_nodes = true;
    } else if (k == "ssh_user") {
      c.ssh_user = text(v, k, what);
    } else if (k == "release") {
      c.release = text(v, k, what);
    } else if (k == "tokenizer") {
      if (!v.is_object()) fail(what, "'tokenizer' must be an object");
      for (const Member& p : v.members()) {
        if (p.key != "word_cache_entries") fail(what, "unknown key 'tokenizer." + p.key + "'");
        if (p.value.kind() != Value::Kind::Int)
          fail(what, "'tokenizer.word_cache_entries' must be an integer in [0, 10000]");
        c.tokenizer_word_cache_entries =
            static_cast<size_t>(integer(p.value, "tokenizer.word_cache_entries", what, 0,
                                        dgpp::text::detail::WordCache::kMaxEntries));
      }
    } else if (k == "http") {
      if (!v.is_object()) fail(what, "'http' must be an object");
      for (const Member& p : v.members()) {
        if (p.key == "bind_host") {
          c.http_bind = text(p.value, "http.bind_host", what);
          in_addr address{};
          if (::inet_pton(AF_INET, c.http_bind.c_str(), &address) != 1)
            fail(what, "'http.bind_host' must be an IPv4 address");
        } else if (p.key == "port") {
          http_override = static_cast<int>(integer(p.value, "http.port", what, 1, 65535));
        } else if (p.key == "max_body_bytes") {
          // minijson falls back to double for integers outside int64; do not
          // let as_int() convert an out-of-range floating-point value.
          if (p.value.kind() != Value::Kind::Int)
            fail(what, "'http.max_body_bytes' must be an integer (positive 64-bit byte count)");
          c.http_max_body_bytes = integer(p.value, "http.max_body_bytes", what, 1,
                                          std::numeric_limits<int64_t>::max());
        } else if (p.key == "stream_flush") {
          c.stream_flush = text(p.value, "http.stream_flush", what);
          if (!valid_stream_flush(c.stream_flush))
            fail(what, "'http.stream_flush' must be pass or wake");
        } else if (p.key == "sse_ping_interval") {
          if (p.value.kind() != Value::Kind::Int || !valid_sse_ping_interval(p.value.as_int()))
            fail(what,
                 "'http.sse_ping_interval' must be -1 (disabled) or an integer in [1, 2147483647] "
                 "seconds");
          c.sse_ping_interval = static_cast<int>(p.value.as_int());
        } else
          fail(what, "unknown key 'http." + p.key + "'");
      }
    } else if (k == "node_env") {
      if (!v.is_array()) fail(what, "'node_env' must be an array");
      for (const Value& node : v.items()) {
        if (!node.is_object()) fail(what, "'node_env[]' must be an object");
        std::map<std::string, std::string> env;
        // The launcher's NODE_KEYS (scripts/site_env.py): the fabric's per-node
        // settings (the L2 weight prefetcher's knobs are engine.l2_prefetch*
        // keys since 2026-10-05).
        static const char* const kNodeKeys[] = {
            "DGPP_ROCE_DEVICES", "DGPP_ROCE_GID_INDICES", "DGPP_ROCE_PEER_DEVICES", "HF_HUB_CACHE",
            "DGPP_RESIDENT_CACHE_DIR", "DGPP_LOG_LEVEL", "DGPP_MLOCK",
            // The bus timeline switch and the dense-lowering A/B switches: every rank the same.
            "DGPP_BUS_TIMELINE", "DGPP_BUS_TIMELINE_DUMP", "DGPP_DSV41_DENSE_GEMV",
            "DGPP_DENSE_GEMV_ROWS", "DGPP_DSV41_EAGER_FOLD"};
        for (const Member& setting : node.members()) {
          bool known = false;
          for (const char* key : kNodeKeys) known = known || setting.key == key;
          if (!known) fail(what, "unknown node environment key '" + setting.key + "'");
          env[setting.key] = text(setting.value, "node_env." + setting.key, what);
        }
        c.node_env.push_back(std::move(env));
      }
    } else if (k == "ports") {
      if (!v.is_object()) fail(what, "'ports' must be an object");
      for (const Member& p : v.members()) {
        const std::string pk = "ports." + p.key;
        if (p.key == "http") c.http_port = static_cast<int>(integer(p.value, pk, what, 1, 65535));
        else if (p.key == "fabric") c.fabric_port = static_cast<int>(integer(p.value, pk, what, 1, 65535));
        else if (p.key == "journal") c.journal_port = static_cast<int>(integer(p.value, pk, what, 1, 65535));
        else if (p.key == "metrics") c.metrics_port = static_cast<int>(integer(p.value, pk, what, 0, 65535));
        else fail(what, "unknown key '" + pk + "'");
      }
    } else if (k == "engine") {
      if (!v.is_object()) fail(what, "'engine' must be an object");
      ClusterConfig::Engine& e = c.engine;
      for (const Member& p : v.members()) {
        const std::string ek = "engine." + p.key;
        const Value& x = p.value;
        if (p.key == "max_concurrency") e.max_concurrency = static_cast<int>(integer(x, ek, what, 1, 1 << 20));
        else if (p.key == "kv_capacity") e.kv_capacity = integer(x, ek, what, 1, 1ll << 40);
        else if (p.key == "kv_dtype") {
          e.kv_dtype = text(x, ek, what);
          if (!latent_format_from_string(e.kv_dtype))
            fail(what, "'" + ek + "' must be \"bf16\", \"fp8\" or \"fp4\"");
        }
        else if (p.key == "embed_sharding") {
          e.embed_sharding = text(x, ek, what);
          if (e.embed_sharding != "replicated" && e.embed_sharding != "vocab")
            fail(what, "'" + ek + "' must be \"replicated\" or \"vocab\"");
        }
        else if (p.key == "index_topk" || p.key == "candidate_topk_blocks") {
          // The DeepSeek-V4.1 index budget: 0 = the checkpoint's, else a
          // power of two the select networks serve (<= 2048).
          const int value = static_cast<int>(integer(x, ek, what, 0, 2048));
          if (value != 0 && (value & (value - 1)) != 0)
            fail(what, "'" + ek + "' must be 0 (the checkpoint's) or a power of two <= 2048");
          (p.key == "index_topk" ? e.index_topk : e.candidate_topk_blocks) = value;
        }
        else if (p.key == "candidate_block_size") e.candidate_block_size = static_cast<int>(integer(x, ek, what, 0, 1024));
        else if (p.key == "attention_weights") {
          e.attention_weights = text(x, ek, what);
          if (e.attention_weights != "checkpoint" && e.attention_weights != "int4" &&
              e.attention_weights != "glm54-split" && e.attention_weights != "glm54-o4" &&
              e.attention_weights != "glm54-split-o4" && e.attention_weights != "glm54-split-o5" &&
              e.attention_weights != "glm54-split-o6")
            fail(what, "'" + ek + "' must be checkpoint, int4, glm54-split, glm54-o4 or glm54-split-o4/o5/o6");
        }
        else if (p.key == "mtp_head") {
          e.mtp_head = text(x, ek, what);
          if (e.mtp_head != "checkpoint" && e.mtp_head != "fp8")
            fail(what, "'" + ek + "' must be \"checkpoint\" or \"fp8\"");
        }
        else if (p.key == "ngram_table") {
          e.ngram_table = text(x, ek, what);
          if (e.ngram_table != "resident" && e.ngram_table != "mmap")
            fail(what, "'" + ek + "' must be \"resident\" or \"mmap\"");
        }
        else if (p.key == "ngram_table_model") {
          e.ngram_table_model = text(x, ek, what);
          if (e.ngram_table_model.empty() || std::count(e.ngram_table_model.begin(), e.ngram_table_model.end(), '/') != 1)
            fail(what, "'" + ek + "' must be a Hugging Face ORG/NAME repository id");
        }
        else if (p.key == "engram_source") {
          e.engram_source = text(x, ek, what);
          if (e.engram_source.empty() || std::count(e.engram_source.begin(), e.engram_source.end(), '/') != 1)
            fail(what, "'" + ek + "' must be a Hugging Face ORG/NAME repository id");
        }
        else if (p.key == "dense_weights") {
          e.dense_weights = text(x, ek, what);
          if (e.dense_weights != "checkpoint" && e.dense_weights != "fp8")
            fail(what, "'" + ek + "' must be \"checkpoint\" or \"fp8\"");
        }
        else if (p.key == "qwen4_fp8_batch_parity") e.qwen4_fp8_batch_parity = boolean(x, ek, what);
        else if (p.key == "fp8_head") {
          e.fp8_head = text(x, ek, what);
          if (e.fp8_head != "gemv" && e.fp8_head != "mma")
            fail(what, "'" + ek + "' must be \"gemv\" or \"mma\"");
        }
        else if (p.key == "draft_head") {
          e.draft_head = text(x, ek, what);
          if (e.draft_head != "exact" && e.draft_head != "screen")
            fail(what, "'" + ek + "' must be \"exact\" or \"screen\"");
        }
        else if (p.key == "draft_head_blocks") {
          e.draft_head_blocks = static_cast<int>(integer(x, ek, what, 1, 64));
        }
        else if (p.key == "mtp_expert_format") {
          e.mtp_expert_format = text(x, ek, what);
          if (e.mtp_expert_format != "fp8" && e.mtp_expert_format != "bf16_fused" &&
              e.mtp_expert_format != "bf16")
            fail(what, "'" + ek + "' must be \"fp8\", \"bf16_fused\" or \"bf16\" (qwen3_5 MoE draft only)");
        }
        else if (p.key == "bf16_weights") {
          e.bf16_weights = text(x, ek, what);
          if (!parse_bf16_residency(e.bf16_weights, nullptr))
            fail(what, "'" + ek + "' must be \"checkpoint\", \"bf12\" or \"bf12+bf16\"");
        } else if (p.key == "draft_vocab") {
          e.draft_vocab = text(x, ek, what);
        } else if (p.key == "prefill_bf16_partials") {
          e.prefill_bf16_partials = boolean(x, ek, what);
        } else if (p.key == "prefill_fold_scales") {
          e.prefill_fold_scales = boolean(x, ek, what);
        } else if (p.key == "prefill_fp8_gemm") {
          e.prefill_fp8_gemm = boolean(x, ek, what);
        } else if (p.key == "prefill_fp8_experts") {
          e.prefill_fp8_experts = boolean(x, ek, what);
        } else if (p.key == "prefill_fp8_per_tensor") {
          e.prefill_fp8_per_tensor = boolean(x, ek, what);
        } else if (p.key == "prefill_activations") {
          e.prefill_activations = text(x, ek, what);
          if (e.prefill_activations != "bf16" && e.prefill_activations != "native")
            fail(what, "'" + ek + "' must be \"bf16\" or \"native\"");
        } else if (p.key == "activations") {
          e.activations = text(x, ek, what);
          if (e.activations != "bf16" && e.activations != "native")
            fail(what, "'" + ek + "' must be \"bf16\" or \"native\"");
        } else if (p.key == "windowed_kv") {
          e.windowed_kv = boolean(x, ek, what);
        } else if (p.key == "window_prefix_histories") {
          e.window_prefix_histories = static_cast<int>(integer(x, ek, what, 0, 4096));
        } else if (p.key == "loop_guidance") {
          e.loop_guidance = boolean(x, ek, what);
        } else if (p.key == "loop_guidance_strength") {
          e.loop_guidance_strength = number(x, ek, what);
          if (!(e.loop_guidance_strength >= 0.0 && e.loop_guidance_strength <= 2.0))
            fail(what, "'" + ek + "' must be in [0, 2]");
        } else if (p.key == "prefill_attention") {
          e.prefill_attention_set = true;
          e.prefill_attention = text(x, ek, what);
          if (e.prefill_attention != "bf16" && e.prefill_attention != "fp8")
            fail(what, "'" + ek + "' must be \"bf16\" or \"fp8\"");
        } else if (p.key == "decode_attention") {
          e.decode_attention_set = true;
          e.decode_attention = text(x, ek, what);
          if (e.decode_attention != "bf16" && e.decode_attention != "fp8")
            fail(what, "'" + ek + "' must be \"bf16\" or \"fp8\"");
        } else if (p.key == "expert_gemm") {
          e.expert_gemm = text(x, ek, what);
          if (e.expert_gemm != "wide" && e.expert_gemm != "wide3" && e.expert_gemm != "wide4" &&
              e.expert_gemm != "wide4r" && e.expert_gemm != "narrow")
            fail(what, "'" + ek + "' must be \"wide\", \"wide3\", \"wide4\", \"wide4r\" or \"narrow\"");
        } else if (p.key == "expert_gemm_prefetch") {
          e.expert_gemm_prefetch = static_cast<int>(integer(x, ek, what, 0, 16));
        } else if (p.key == "expert_tile_list") {
          e.expert_tile_list = boolean(x, ek, what);
        } else if (p.key == "expert_gemm_pair") {
          e.expert_gemm_pair = boolean(x, ek, what);
        } else if (p.key == "ngram_prestage") {
          e.ngram_prestage = boolean(x, ek, what);
        } else if (p.key == "ngram_cache_keep_mib") {
          e.ngram_cache_keep_mib = static_cast<int>(integer(x, ek, what, 0, 1 << 30));
        } else if (p.key == "prefill") {
          e.prefill = text(x, ek, what);
          if (e.prefill != "bounded" && e.prefill != "exact")
            fail(what, "'" + ek + "' must be \"bounded\" or \"exact\"");
        } else if (p.key == "dory_loops") {
          e.dory_loops = static_cast<int>(integer(x, ek, what, 1, 1 << 16));
        } else if (p.key == "dory_kv_cache") {
          e.dory_kv_cache = text(x, ek, what);
          if (e.dory_kv_cache != "per_loop" && e.dory_kv_cache != "last_loop")
            fail(what, "'" + ek + "' must be \"per_loop\" or \"last_loop\"");
        } else if (p.key == "prefill_dense") {
          e.prefill_dense = text(x, ek, what);
          if (e.prefill_dense != "auto" && e.prefill_dense != "tile" && e.prefill_dense != "streaming")
            fail(what, "'" + ek + "' must be \"auto\", \"tile\" or \"streaming\"");
        } else if (p.key == "prefill_fold_overlap") {
          e.prefill_fold_overlap = boolean(x, ek, what);
        } else if (p.key == "prefill_replicate_attention") {
          e.prefill_replicate_attention = boolean(x, ek, what);
        } else if (p.key == "decode_pdl") {
          e.decode_pdl = boolean(x, ek, what);
        } else if (p.key == "prefill_window") {
          e.prefill_window = text(x, ek, what);
          if (e.prefill_window != "flash" && e.prefill_window != "scalar")
            fail(what, "'" + ek + "' must be \"flash\" or \"scalar\"");
        } else if (p.key == "decode_window") {
          e.decode_window = text(x, ek, what);
          if (e.decode_window != "flash" && e.decode_window != "scalar")
            fail(what, "'" + ek + "' must be \"flash\" or \"scalar\"");
        } else if (p.key == "ergo_token_owned_decode") {
          e.ergo_token_owned_decode = boolean(x, ek, what);
        } else if (p.key == "ergo_activation_gather") {
          e.ergo_activation_gather = boolean(x, ek, what);
        } else if (p.key == "exl3_moe_up_stages" || p.key == "exl3_moe_down_stages") {
          const int cap = static_cast<int>(integer(x, ek, what, 3, 8));
          if (!Exl3MoePolicy::valid_cap(cap)) fail(what, "'" + ek + "' must be 3, 4 or 8");
          if (p.key == "exl3_moe_up_stages") e.exl3_moe.up_stages = cap;
          else e.exl3_moe.down_stages = cap;
        } else if (p.key == "exl3_moe_wide_min_rows") {
          e.exl3_moe.wide_min_rows = static_cast<int>(integer(x, ek, what, 0, Exl3MoePolicy::kWideRows));
        } else if (p.key == "profiling") {
          e.profiling = text(x, ek, what);
          if (e.profiling != "off" && e.profiling != "timing" && e.profiling != "detailed")
            fail(what, "'" + ek + "' must be off, timing or detailed");
        } else if (p.key == "collective_transport") {
          e.collective_transport = text(x, ek, what);
          if (e.collective_transport != "write" && e.collective_transport != "flag" &&
              e.collective_transport != "send")
            fail(what, "'" + ek + "' must be \"write\", \"flag\" or \"send\"");
        } else if (p.key == "rope_scaling") {
          if (!x.is_object()) fail(what, "'" + ek + "' must be an object");
          dgpp::RopeScaling rs;
          bool saw_factor = false, saw_original = false;
          for (const Member& q : x.members()) {
            const std::string rk = ek + "." + q.key;
            const Value& y = q.value;
            if (q.key == "rope_type" || q.key == "type") {
              const std::string rt = text(y, rk, what);
              if (rt != "yarn")
                fail(what, "'" + rk + "' must be \"yarn\" (the only ramp this engine builds)");
            } else if (q.key == "factor") {
              rs.factor = number(y, rk, what);
              saw_factor = true;
            } else if (q.key == "original_max_position_embeddings") {
              rs.original_max_position_embeddings = integer(y, rk, what, 1, 1ll << 40);
              saw_original = true;
            } else if (q.key == "beta_fast") {
              rs.beta_fast = number(y, rk, what);
            } else if (q.key == "beta_slow") {
              rs.beta_slow = number(y, rk, what);
            } else if (q.key == "attn_factor") {
              rs.attn_factor = number(y, rk, what);
            } else if (q.key == "mrope_cache_factor") {
              rs.mrope_cache_factor = number(y, rk, what);
            } else {
              fail(what, "unknown key '" + rk + "'");
            }
          }
          if (!saw_factor) fail(what, "'" + ek + ".factor' is required");
          if (!saw_original)
            fail(what, "'" + ek + ".original_max_position_embeddings' is required");
          try {
            rs.validate(ek);
          } catch (const std::runtime_error& err) {
            fail(what, err.what());
          }
          e.rope_scaling = rs;
        } else if (p.key == "default_max_tokens")
          e.default_max_tokens = static_cast<int>(integer(x, ek, what, 1, 1 << 30));
        else if (p.key == "file_inputs") {
          if (!x.is_object()) fail(what, "engine.file_inputs must be an object");
          for (const auto& f : x.members()) {
            const auto path = ek + "." + f.key;
            if (f.key == "directory" || f.key == "pdf_command") {
              if (!f.value.is_string()) fail(what, path + " must be a string");
              (f.key == "directory" ? e.file_inputs.directory : e.file_inputs.pdf_command) = expand_home(std::string(f.value.as_string()));
            } else if (f.key == "max_file_bytes") e.file_inputs.max_file_bytes = integer(f.value, path, what, 1, INT64_MAX);
            else if (f.key == "max_request_bytes") e.file_inputs.max_request_bytes = integer(f.value, path, what, 1, INT64_MAX);
            else if (f.key == "max_text_bytes") e.file_inputs.max_text_bytes = integer(f.value, path, what, 1, INT64_MAX);
            else if (f.key == "max_storage_bytes") e.file_inputs.max_storage_bytes = integer(f.value, path, what, 1, INT64_MAX);
            else if (f.key == "pdf_timeout_ms") e.file_inputs.pdf_timeout_ms = static_cast<int>(integer(f.value, path, what, 1, INT32_MAX));
            else if (f.key == "workers") e.file_inputs.workers = static_cast<int>(integer(f.value, path, what, 1, 256));
            else fail(what, "unknown key '" + path + "'");
          }
        }
        else if (p.key == "queue_limit") e.queue_limit = static_cast<int>(integer(x, ek, what, 1, 1 << 30));
        else if (p.key == "admission_gather_ms") e.admission_gather_ms = static_cast<int>(integer(x, ek, what, 0, 1000));
        else if (p.key == "max_connections") e.max_connections = static_cast<int>(integer(x, ek, what, 1, 1 << 20));
        else if (p.key == "no_eos") e.no_eos = boolean(x, ek, what);
        else if (p.key == "research_tools") e.research_tools = boolean(x, ek, what);
        else if (p.key == "runtime_adapters")
          e.runtime_adapters = boolean(x, ek, what);
        else if (p.key == "runtime_adapter_verify_weights")
          e.runtime_adapter_verify_weights = boolean(x, ek, what);
        else if (p.key == "runtime_adapter_path")
          e.runtime_adapter_path = expand_home(text(x, ek, what));
        else if (p.key == "decode_graph") e.decode_graph = boolean(x, ek, what);
        else if (p.key == "mtp") e.mtp = boolean(x, ek, what);
        else if (p.key == "dflash_model") e.dflash_model = text(x, ek, what);
        else if (p.key == "dflash_weights") {
          e.dflash_weights = text(x, ek, what);
          if (e.dflash_weights != "checkpoint" && e.dflash_weights != "fp8")
            fail(what, "'" + ek + "' must be checkpoint or fp8");
        }
        else if (p.key == "dflash_attention_mix") e.dflash_attention_mix = boolean(x, ek, what);
        else if (p.key == "dflash_verify_graph") e.dflash_verify_graph = boolean(x, ek, what);
        else if (p.key == "prefill_group") e.prefill_group = boolean(x, ek, what);
        else if (p.key == "l2_prefetch") e.l2_prefetch = boolean(x, ek, what);
        else if (p.key == "l2_prefetch_form") {
          e.l2_prefetch_form = text(x, ek, what);
          if (e.l2_prefetch_form != "load" && e.l2_prefetch_form != "lines" && e.l2_prefetch_form != "touch")
            fail(what, "'" + ek + "' must be load, lines or touch");
        }
        else if (p.key == "l2_prefetch_full_form") {
          e.l2_prefetch_full_form = text(x, ek, what);
          if (e.l2_prefetch_full_form != "16x8" && e.l2_prefetch_full_form != "48x4")
            fail(what, "'" + ek + "' must be 16x8 or 48x4");
        }
        else if (p.key == "l2_prefetch_window_mib") e.l2_prefetch_window_mib = static_cast<int>(integer(x, ek, what, 1, 64));
        else if (p.key == "l2_prefetch_boundary_window_mib")
          e.l2_prefetch_boundary_window_mib = static_cast<int>(integer(x, ek, what, 0, 64));
        else if (p.key == "l2_prefetch_boundary_rate" || p.key == "l2_prefetch_layer_rate" ||
                 p.key == "l2_prefetch_ffn_rate") {
          const std::string r = text(x, ek, what);
          if (r != "off" && r != "light" && r != "medium" && r != "full")
            fail(what, "'" + ek + "' must be off, light, medium or full");
          if (p.key == "l2_prefetch_ffn_rate") e.l2_prefetch_ffn_rate = r;
          else if (p.key == "l2_prefetch_boundary_rate") e.l2_prefetch_boundary_rate = r;
          else e.l2_prefetch_layer_rate = r;
        }
        else if (p.key == "l2_prefetch_merge") e.l2_prefetch_merge = boolean(x, ek, what);
        else if (p.key == "dflash_draft_batch") e.dflash_draft_batch = boolean(x, ek, what);
        else if (p.key == "dflash_depth") e.dflash_depth = static_cast<int>(integer(x, ek, what, 0, 7));
        else if (p.key == "mtp_depth") {
          e.mtp_depth = static_cast<int>(
              integer(x, ek, what, 1, 7));  // The loaded family validates its own draft width.
          e.mtp_depth_set = true;
        } else if (p.key == "compact_batches")
          e.compact_batches = boolean(x, ek, what);
        else if (p.key == "graph_batch_min_live") e.graph_batch_min_live = static_cast<int>(integer(x, ek, what, 0, 1 << 20));
        else if (p.key == "mtp_schedule") e.mtp_schedule = boolean(x, ek, what);
        else if (p.key == "mtp_schedule_row_ms") {
          e.mtp_schedule_row_ms = number(x, ek, what);
          if (!(e.mtp_schedule_row_ms > 0.0)) fail(what, "'" + ek + "' must be > 0");
        } else if (p.key == "mtp_schedule_base_ms") {
          e.mtp_schedule_base_ms = number(x, ek, what);
          if (!(e.mtp_schedule_base_ms >= 0.0)) fail(what, "'" + ek + "' must be >= 0");
        } else if (p.key == "mtp_schedule_lambda") {
          e.mtp_schedule_lambda = number(x, ek, what);
          if (!(e.mtp_schedule_lambda >= 0.0)) fail(what, "'" + ek + "' must be >= 0 (0: the reservation rate)");
        } else if (p.key == "mtp_schedule_min_depth")
          e.mtp_schedule_min_depth = static_cast<int>(integer(x, ek, what, 0, 7));
        else if (p.key == "mtp_schedule_options") e.mtp_schedule_options = static_cast<int>(integer(x, ek, what, 0, 6));
        else if (p.key == "mtp_schedule_max_live") e.mtp_schedule_max_live = static_cast<int>(integer(x, ek, what, 0, 64));
        else if (p.key == "mtp_schedule_adapt") e.mtp_schedule_adapt = boolean(x, ek, what);
        else if (p.key == "mtp_schedule_per_request") e.mtp_schedule_per_request = boolean(x, ek, what);
        else if (p.key == "mtp_schedule_best_option") e.mtp_schedule_best_option = boolean(x, ek, what);
        else if (p.key == "mtp_schedule_drawn") e.mtp_schedule_drawn = boolean(x, ek, what);
        else if (p.key == "mtp_schedule_sampled_scale") {
          e.mtp_schedule_sampled_scale = number(x, ek, what);
          if (!(e.mtp_schedule_sampled_scale >= 0.0 && e.mtp_schedule_sampled_scale <= 1.0))
            fail(what, "'" + ek + "' must be in [0, 1] (0: sampled requests verify the whole block)");
        }
        else if (p.key == "mtp_draft") {
          e.mtp_draft = text(x, ek, what);
          if (e.mtp_draft != "auto" && e.mtp_draft != "sampled" && e.mtp_draft != "greedy")
            fail(what, "'" + ek + "' must be auto, sampled or greedy");
        }
        else if (p.key == "dflash_batch_rows") e.dflash_batch_rows = static_cast<int>(integer(x, ek, what, 0, 4096));
        else if (p.key == "mtp_verify") {
          e.mtp_verify = text(x, ek, what);
          if (e.mtp_verify != "token" && e.mtp_verify != "block")
            fail(what, "'" + ek + "' must be token or block");
        }
        else if (p.key == "mtp_draft_temperature") {
          e.mtp_draft_temperature = number(x, ek, what);
          if (!(e.mtp_draft_temperature > 0.0 && e.mtp_draft_temperature <= 4.0))
            fail(what, "'" + ek + "' must be in (0, 4] (the drawn drafts' temperature as a fraction of the request's)");
        }
        else if (p.key == "lookup_draft") e.lookup_draft = boolean(x, ek, what);
        else if (p.key == "lookup_nmin") e.lookup_nmin = static_cast<int>(integer(x, ek, what, 1, 64));
        else if (p.key == "lookup_nstrong") e.lookup_nstrong = static_cast<int>(integer(x, ek, what, 1, 64));
        else if (p.key == "lookup_agree") e.lookup_agree = static_cast<int>(integer(x, ek, what, 0, 16));
        else if (p.key == "lookup_tail") e.lookup_tail = static_cast<int>(integer(x, ek, what, 0, 7));
        else if (p.key == "sampling_candidates") e.sampling_candidates = static_cast<int>(integer(x, ek, what, 1, 256));
        else if (p.key == "repetition_penalty" || p.key == "frequency_penalty" ||
                 p.key == "presence_penalty") {
          const double value = number(x, ek, what);
          if (p.key == "repetition_penalty") {
            if (!(value > 0.0 && value <= 100.0) || !(static_cast<float>(value) > 0.0f))
              fail(what, "'" + ek + "' must be in (0, 100]");
            e.repetition_penalty = static_cast<float>(value);
          } else {
            if (value < -2.0 || value > 2.0) fail(what, "'" + ek + "' must be in [-2, 2]");
            if (p.key == "frequency_penalty")
              e.frequency_penalty = static_cast<float>(value);
            else
              e.presence_penalty = static_cast<float>(value);
          }
        } else if (p.key == "prefix_cache_gib") {
          e.prefix_cache_gib = number(x, ek, what);
          if (e.prefix_cache_gib < 0.0)
            fail(what, "'" + ek + "' must be >= 0 (0 turns the cache off)");
        } else if (p.key == "memory_headroom_gib") {
          e.memory_headroom_gib = number(x, ek, what);
          if (e.memory_headroom_gib < 0.0 || e.memory_headroom_gib > 64.0)
            fail(what, "'" + ek + "' must be from 0 to 64");
        } else if (p.key == "prefix_min_tokens")
          e.prefix_min_tokens = static_cast<int>(integer(x, ek, what, 0, 1 << 30));
        else if (p.key == "prefix_pin_max_pct")
          e.prefix_pin_max_pct = static_cast<int>(integer(x, ek, what, 0, 100));
        else if (p.key == "prefix_head_snapshots") e.prefix_head_snapshots = boolean(x, ek, what);
        else if (p.key == "prefill_sparse_cuts") e.prefill_sparse_cuts = boolean(x, ek, what);
        else if (p.key == "prefix_partial_hits") e.prefix_partial_hits = boolean(x, ek, what);
        else if (p.key == "prefix_shared_read")
          e.prefix_shared_read = boolean(x, ek, what);
        else if (p.key == "prefix_tail_snapshots") e.prefix_tail_snapshots = boolean(x, ek, what);
        else if (p.key == "admission") {
          e.admission = text(x, ek, what);
          if (e.admission != "full" && e.admission != "grow")
            fail(what, "'" + ek + "' must be \"full\" or \"grow\"");
        } else if (p.key == "admission_window") e.admission_window = static_cast<int>(integer(x, ek, what, 1, 1 << 30));
        else if (p.key == "prefill_budget_tokens") e.prefill_budget_tokens = static_cast<int>(integer(x, ek, what, -1, 1 << 30));
        else if (p.key == "model_alias") e.model_alias = text(p.value, ek, what);
        else if (p.key == "prefill_idle_budget_tokens") e.prefill_idle_budget_tokens = static_cast<int>(integer(x, ek, what, 0, 1 << 30));
        else if (p.key == "prefill_chunk_tokens") e.prefill_chunk_tokens = static_cast<int>(integer(x, ek, what, 0, 1 << 20));
        else if (p.key == "nemochonk_prefill_checkpoint") e.nemochonk_prefill_checkpoint = boolean(x, ek, what);
        else if (p.key == "nemochonk_prefill_wy") e.nemochonk_prefill_wy = boolean(x, ek, what);
        else if (p.key == "nemochonk_prefill_mxfp8") e.nemochonk_prefill_mxfp8 = boolean(x, ek, what);
        else if (p.key == "decode_attention_runs") e.decode_attention_runs = boolean(x, ek, what);
        else if (p.key == "expert_parallel") e.expert_parallel = boolean(x, ek, what);
        else if (p.key == "decode_gap_target_ms") e.decode_gap_target_ms = static_cast<int>(integer(x, ek, what, 0, sched::kMaxLatencyTargetMs));
        else if (p.key == "first_token_target_ms") e.first_token_target_ms = static_cast<int>(integer(x, ek, what, 0, sched::kMaxLatencyTargetMs));
        else if (p.key == "prefill_latency_headroom_pct") e.prefill_latency.headroom_pct = static_cast<int>(integer(x, ek, what, 0, 50));
        else if (p.key == "prefill_growth_factor") e.prefill_latency.growth_factor = static_cast<int>(integer(x, ek, what, 2, 4));
        else if (p.key == "prefill_cost_recovery_pct") e.prefill_latency.recovery_pct = static_cast<int>(integer(x, ek, what, 1, 100));
        else if (p.key == "prefill_initial_tokens") e.prefill_latency.initial_tokens = static_cast<int>(integer(x, ek, what, 1, 1 << 30));
        else if (p.key == "prefill_idle_floor_tokens") e.prefill_latency.idle_floor_tokens = static_cast<int>(integer(x, ek, what, 0, 1 << 30));
        else if (p.key == "prefill_idle_initial_tokens") e.prefill_latency.idle_initial_tokens = static_cast<int>(integer(x, ek, what, 0, 1 << 30));
        else if (p.key == "prefill_early_admission") e.prefill_early_admission = boolean(x, ek, what);
        else if (p.key == "bulk_pace_gbps") e.bulk_pace_gbps = number(x, ek, what);
        else if (p.key == "bulk_inflight") e.bulk_inflight = static_cast<int>(integer(x, ek, what, -1, 1 << 20));
        else if (p.key == "rendezvous_timeout_ms") e.rendezvous_timeout_ms = static_cast<int>(integer(x, ek, what, 1, 1 << 30));
        else if (p.key == "stats_interval_s") {
          e.stats_interval_s = number(x, ek, what);
          if (e.stats_interval_s < 0.0) fail(what, "'" + ek + "' must be >= 0 (0 turns the line off)");
        } else if (p.key == "reasoning_in_content") e.reasoning_in_content = boolean(x, ek, what);
        else if (p.key == "model_call_text") e.model_call_text = boolean(x, ek, what);
        else fail(what, "unknown key '" + ek + "'");
      }
    } else if (k == "nvme_cache") {
      if (!v.is_object()) fail(what, "'nvme_cache' must be an object");
      ClusterConfig::NvmeCache& n = c.nvme_cache;
      for (const Member& p : v.members()) {
        const std::string nk = "nvme_cache." + p.key;
        if (p.key == "enabled") n.enabled = boolean(p.value, nk, what);
        else if (p.key == "path") {
          n.path = text(p.value, nk, what);
          if (n.path.empty()) fail(what, "'" + nk + "' must not be empty");
        } else if (p.key == "required_mount") {
          n.required_mount = text(p.value, nk, what);
          if ((!n.required_mount.empty() && n.required_mount.front() != '/') ||
              n.required_mount.find('\0') != std::string::npos)
            fail(what, "'" + nk + "' must be empty or an absolute mountpoint path");
        } else if (p.key == "capacity_gib") {
          n.capacity_gib = number(p.value, nk, what);
          if (n.capacity_gib < 0.0) fail(what, "'" + nk + "' must be >= 0");
        } else if (p.key == "min_tokens") n.min_tokens = integer(p.value, nk, what, 0, 1ll << 40);
        else if (p.key == "chunk_mib") n.chunk_mib = integer(p.value, nk, what, 4, 4096);
        else if (p.key == "max_ops") n.max_ops = integer(p.value, nk, what, 1, 256);
        else if (p.key == "reserve_gib") {
          n.reserve_gib = number(p.value, nk, what);
          if (n.reserve_gib < 0.0) fail(what, "'" + nk + "' must be >= 0");
        } else if (p.key == "persist") n.persist = boolean(p.value, nk, what);
        else if (p.key == "reuse_binding") {
          n.reuse_binding = text(p.value, nk, what);
          if (!n.reuse_binding.empty() && !valid_nvme_cache_binding(n.reuse_binding))
            fail(what, "'" + nk + "' must be an existing binding (16 lowercase hexadecimal digits)");
        } else if (p.key == "allow_buffered") n.allow_buffered = boolean(p.value, nk, what);
        else if (p.key == "op_timeout_s") n.op_timeout_s = integer(p.value, nk, what, 0, 86400);
        else fail(what, "unknown key '" + nk + "'");
      }
      if (n.enabled && n.capacity_gib <= 0.0)
        fail(what, "'nvme_cache.capacity_gib' must be positive when the cache is enabled");
      if (!n.reuse_binding.empty() && (!n.enabled || !n.persist))
        fail(what, "'nvme_cache.reuse_binding' requires enabled and persist to be true");
    } else if (k == "paths") {
      if (!v.is_object()) fail(what, "'paths' must be an object");
      for (const Member& p : v.members()) {
        const std::string pk = "paths." + p.key;
        if (p.key == "log_dir") c.paths.log_dir = text(p.value, pk, what);
        else if (p.key == "stage_dir") c.paths.stage_dir = text(p.value, pk, what);
        else if (p.key == "release_dir") c.paths.release_dir = text(p.value, pk, what);
        else if (p.key == "resident_cache") c.paths.resident_cache = text(p.value, pk, what);
        else fail(what, "unknown key '" + pk + "'");
      }
    } else {
      fail(what, "unknown key '" + k + "'");
    }
  }
  if (!saw_model) fail(what, "'model' is required");
  if (http_override) c.http_port = http_override;
  if (!saw_nodes) fail(what, "'nodes' is required");
  if (!c.node_env.empty() && c.node_env.size() != c.nodes.size())
    fail(what, "'node_env' must have one entry per node");
  if (c.fabric_port == c.journal_port)
    fail(what, "'ports.fabric' and 'ports.journal' must differ");
  if (c.metrics_port != 0 && (c.metrics_port == c.fabric_port || c.metrics_port == c.journal_port))
    fail(what, "'ports.metrics' must differ from 'ports.fabric' and 'ports.journal'");
  if (c.engine.exl3_moe.wide_min_rows != Exl3MoePolicy::kDefaultWideMinRows && !c.engine.ergo_activation_gather)
    fail(what, "engine.exl3_moe_wide_min_rows requires activation exchange");
  if (c.engine.profiling == "detailed" && (c.engine.collective_transport != "flag" || c.nodes.size() < 2))
    fail(what, "engine.profiling detailed requires multiple ranks and engine.collective_transport flag");
  if (!c.engine.runtime_adapter_path.empty() && !c.engine.runtime_adapters)
    fail(what, "engine.runtime_adapter_path requires engine.runtime_adapters=true");
  if (c.engine.runtime_adapter_verify_weights && !c.engine.runtime_adapters)
    fail(what, "engine.runtime_adapter_verify_weights requires engine.runtime_adapters=true");
  if (c.engine.runtime_adapters &&
      ((c.engine.kv_dtype != "bf16" && c.engine.kv_dtype != "fp8") ||
       (c.engine.bf16_weights != "checkpoint" && c.engine.bf16_weights != "bf12") ||
       c.engine.attention_weights != "checkpoint"))
    fail(what,
         "engine.runtime_adapters requires BF16/FP8 KV, checkpoint/BF12 weights and "
         "checkpoint attention weights");
  if (c.engine.runtime_adapters &&
      (c.engine.prefill_bf16_partials || c.engine.prefill_fold_scales ||
       c.engine.expert_gemm != "wide" || c.engine.expert_gemm_prefetch != 3 ||
       !c.engine.expert_tile_list || c.engine.expert_gemm_pair ||
       c.engine.collective_transport != "write"))
    fail(what, "engine.runtime_adapters requires the default expert/prefill/transport recipe");
  if (c.engine.expert_parallel && c.engine.ergo_activation_gather)
    fail(what, "engine.expert_parallel and engine.ergo_activation_gather cannot both be true");
  return c;
}

ClusterConfig load_cluster_config(const std::string& path) {
  std::ifstream in(expand_home(path));
  if (!in) throw std::runtime_error("cluster config " + path + ": cannot read");
  std::stringstream ss;
  ss << in.rdbuf();
  return parse_cluster_config(ss.str(), path);
}

}  // namespace dgpp::serve
