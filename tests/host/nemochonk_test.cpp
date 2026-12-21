#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "loaders/architecture.hpp"
#include "loaders/hf_cache.hpp"
#include "models/nemochonk/attention.hpp"
#include "models/nemochonk/forward.hpp"
#include "models/nemochonk/loader.hpp"
#include "serve/nemochonk_frontend.hpp"
#include "text/tool_grammar.hpp"

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check_index_plan() {
  using namespace dgpp::nemo;
  struct Stripes : dgpp::BoundaryReducer {
    void reduce(uint16_t*, int, int) override {}
    BoundaryReducer* prefill_shards() override { return this; }
    bool gather_dealt(int rows, size_t) const override { return rows >= 600; }
    int gather_owner(int t, int, size_t, int world) const override { return (t / 64 + 1) % world; }
  } bus;
  // A decoder, a short context, two long readers separated by a
  // transport-ineligible one and a short tail, in the same walk.
  const int32_t lens[] = {4, 768, 640, 512, 681, 17};
  const int64_t pos[] = {12345, 0, 65536 - 640, 32768, 65537 - 681, 99000};
  dgpp::RowRun run;
  run.T = 2622;
  run.span_lens = lens;
  run.span_pos0 = pos;
  run.num_spans = 6;
  run.decode_spans = 1;
  std::vector<int> visits(run.T);
  for (int rank = 0; rank < ranks; ++rank) {
    IndexPlan plan(run, &bus, rank);
    check(plan.shards.size() == 2, "index span eligibility");
    const auto& a = plan.shards[0];
    const auto& b = plan.shards[1];
    check(a.first == 772 && a.rows == 640 && a.words == topk, "unsigned index boundary");
    check(b.first == 1924 && b.rows == 681 && b.words == 2 * topk, "wide index boundary");
    for (const auto& shard : plan.shards)
      for (const auto& range : shard.owned)
        for (int i = range.first; i < range.first + range.rows; ++i) {
          check(bus.gather_owner(i - shard.first, shard.rows, shard.words, ranks) == rank, "index stripe owner");
          ++visits.at(i);
        }
  }
  for (int i = 0; i < run.T; ++i)
    check(visits[i] == ((i >= 772 && i < 1412) || (i >= 1924 && i < 2605)), "index query coverage");
  run = {};
  run.pos0 = 8192;
  run.T = 1024;
  check(IndexPlan(run, &bus, 0).shards.size() == 1, "scalar index plan");
  check(IndexPlan(run, nullptr, 0).shards.empty(), "index without transport");
  run.decode = true;
  check(IndexPlan(run, &bus, 0).shards.empty(), "decode must stay local");
  run.decode = false;
  run.capture = true;
  check(IndexPlan(run, &bus, 0).shards.empty(), "capture must stay local");
}

void check_tools(const dgpp::text::Tokenizer& tok) {
  using namespace dgpp::text;
  const auto markers = dgpp::serve::NemoChonkFrontend::controls();
  const auto vocab = GrammarVocab::from_tokenizer(tok, {2}, 262144, DsmlDialect::kV41, true, &markers);
  const auto function = dgpp::minijson::parse(
      R"({"name":"weather","strict":true,"parameters":{"type":"object","required":["city"],)"
      R"("properties":{"city":{"type":"string"}},"additionalProperties":false}})");
  GrammarSpec spec;
  spec.mode = GrammarSpec::Mode::kRequired;
  spec.tools.push_back(grammar_tool_from_function(function.root, nullptr, nullptr, true));
  GrammarState grammar(&vocab, spec, false);
  ToolCallParser::Options options;
  options.start_in_reasoning = false;
  ToolCallParser parser(markers, [&](const auto& ids) { return tok.decode(ids); }, {}, options);
  std::vector<ToolCallParser::Event> events;
  const auto feed = [&](int64_t id) {
    check(grammar.active() && grammar.allows(id), "grammar refused a Mistral tool call");
    grammar.advance(id);
    parser.feed(id, &events);
  };
  check(!grammar.allows(2), "required call allowed early EOS");
  for (int i = 0; i < 2; ++i) {
    feed(9);
    for (int64_t id : tok.encode_content("weather")) feed(id);
    feed(32);
    check(!grammar.allows(tok.encode_content("{}").front()), "strict grammar allowed a missing key");
    for (int64_t id : tok.encode_content(R"({"city":"a}b"})")) feed(id);
    check(grammar.allows(2), "completed call did not allow EOS");
  }
  parser.finish(&events);
  check(events.size() == 2, "wrong number of parallel calls");
  for (const auto& e : events) {
    check(e.kind == ToolCallParser::Event::Kind::kToolCall && e.call.name == "weather", "wrong function");
    check(dgpp::minijson::parse(e.call.arguments).root.at("city").as_string() == "a}b", "truncated arguments");
  }
}
}  // namespace

int main(int argc, char** argv) try {
  check_index_plan();
  using Flash = dgpp::nemo::Model;
  static_assert(Flash::graph_node_bound(32, 3) == 240);
  static_assert(Flash::graph_node_bound(24, 7) == 243);
  static_assert(Flash::graph_node_bound(32, 7) == 264);
  static_assert(Flash::last_chain_requests(3, 8, 23) == 8);  // only two passes
  static_assert(Flash::last_chain_requests(3, 8, 24) == 4);
  static_assert(Flash::last_chain_requests(3, 8, 27) == 7);
  static_assert(Flash::last_chain_requests(3, 8, 32) == 8);
  static_assert(Flash::last_chain_requests(3, 4, 12) == 4);
  static_assert(Flash::last_chain_requests(3, 1, 3) == 1);
  const int chunk = Flash::prefill_chunk_tokens();
  for (int size : {1024, 2048, 3072, 4096}) {
    Flash::set_prefill_chunk_tokens(size);
    check(Flash::prefill_chunk_tokens() == size, "prefill planning width");
  }
  for (int size : {0, 512, 1152, 5120}) {
    try {
      Flash::set_prefill_chunk_tokens(size);
      throw std::runtime_error("invalid prefill width accepted");
    } catch (const std::invalid_argument&) {
      check(Flash::prefill_chunk_tokens() == 4096, "invalid width changed planning");
    }
  }
  Flash::set_prefill_chunk_tokens(chunk);
  namespace nemo = dgpp::nemo;
  std::string error;
  const auto path = dgpp::hf::model_dir("mistralai/NemoChonk-Flash-422B-A24B-Preview", &error);
  if (path.empty()) {
    std::fprintf(stderr, "NemoChonk: %s\n", error.c_str());
    return 2;
  }
  check(argc == 2, "expected prompt fixture");
  check(dgpp::detect_architecture_file(path) == dgpp::ModelArchitecture::NemoChonkFlash, "checkpoint detection");
  nemo::validate(path, 4);
  bool rejected = false;
  try {
    nemo::validate(path, 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "two-way placement must fail");
  check(nemo::resident_bytes() == 65560902032ull, "unexpected placement");
  const auto tok = dgpp::text::Tokenizer::load(path + "/tekken.json", 256);
  const dgpp::serve::NemoChonkFrontend frontend(&tok);
  std::ifstream file(argv[1]);
  std::string line;
  int count = 0;
  while (std::getline(file, line)) {
    const auto doc = dgpp::minijson::parse(line);
    const auto& ref = doc.root.at("tokens").items();
    const auto input = frontend.prepare_chat(doc.root);
    const auto& got = input.tokens;
    if (doc.root.at("messages").items().front().at("content").is_array()) {
      check(input.images.size() == 1, "missing image");
      const auto& im = input.images.front();
      check(im.pixtral && im.tokens == 4 && im.width == 56 && im.height == 56 && got.at(im.offset) == 10,
            "wrong Pixtral grid");
      uint16_t red, green;
      std::memcpy(&red, im.rgb.data(), 2);
      std::memcpy(&green, im.rgb.data() + 14 * 14 * 2, 2);
      check(red == dgpp::float_to_bf16_bits((1.f - .48145466f) / .26862954f) &&
            green == dgpp::float_to_bf16_bits(-.4578275f / .26130258f), "wrong Pixtral pixel normalization");
    }
    check(ref.size() == got.size(), "wrong prompt length");
    for (size_t i = 0; i < ref.size(); ++i) check(ref[i].as_int() == got[i], "wrong prompt ID");
    check(tok.decode(got, false) == doc.root.at("rendered").as_string(), "wrong prompt decode");
    ++count;
  }
  check(count >= 12, "empty or incomplete Tekken fixture");
  check_tools(tok);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
