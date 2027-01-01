#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "../common/temp_dir.hpp"
#include "loaders/architecture.hpp"
#include "loaders/hf_cache.hpp"
#include "loaders/safetensors.hpp"
#include "models/nemochonk/attention.hpp"
#include "models/nemochonk/forward.hpp"
#include "models/nemochonk/loader.hpp"
#include "serve/checkpoint_asset.hpp"
#include "serve/nemochonk_frontend.hpp"
#include "serve/prompt_opening.hpp"
#include "text/call_text.hpp"
#include "text/tool_grammar.hpp"

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check_mxfp8() {
  // Two rows with different scales in every block, including a tie at
  // each end of the E4M3 mantissa range and saturating values of both signs.
  constexpr int stride = 256, rows = 2;
  constexpr float values[] = {0.f, -0.f, 0x1p-9f, -.5f, 1.0625f, 1.1875f, -512.f, 448.f};
  constexpr uint8_t expected[] = {0x00, 0x80, 0x01, 0xb0, 0x38, 0x3a, 0xfe, 0x7e};
  std::array<uint16_t, rows * stride> weights;
  std::array<float, rows * stride / 32> scales;
  for (int i = 0; i < rows * stride; ++i) {
    scales[i / 32] = std::ldexp(1.f, i / 32 - 10);
    weights[i] = dgpp::float_to_bf16_bits(scales[i / 32] * values[i % 8]);
  }
  std::array<uint8_t, rows * stride * 33 / 32> packed;
  for (int world : {1, 2, 4}) {
    const int cols = stride / world;
    for (int rank = 0; rank < world; ++rank) {
      const int start = rank * cols;
      dgpp::nemo::pack_mxfp8(weights.data() + start, scales.data() + start / 32,
                             stride, rows, cols, packed.data());
      for (int i = 0; i < rows * cols; ++i) {
        const int at = (i / cols) * stride + start + i % cols;
        check(packed[i] == expected[at % 8], "MXFP8 projection rounding or scale direction");
        check(packed[rows * cols + i / 32] == 117 + at / 32, "sharded projection scale");
      }
    }
  }
  for (const float invalid : {0.f, -1.f, 1.5f}) {
    scales.back() = invalid;
    try {
      dgpp::nemo::pack_mxfp8(weights.data(), scales.data(), stride, rows, stride, packed.data());
    } catch (const std::runtime_error& e) {
      check(std::string(e.what()).find("qscale_weight") != std::string::npos, "MXFP8 scale error");
      continue;
    }
    throw std::runtime_error("invalid MXFP8 scale accepted");
  }
}

void check_nano_layout() {
  using namespace dgpp::nemo;
  const auto doc = dgpp::minijson::parse(
      R"({"dim":3072,"n_layers":72,"gdp":{},"dsa":{},"moe":{},"hybrid_layer_pattern":"M"})");
  const auto arch = dgpp::detect_architecture(doc.root);
  check(arch == dgpp::ModelArchitecture::NemoChonkNano &&
            std::string(dgpp::model_architecture_name(arch)) == "nemochonk_nano", "Nano detection");
  // From the four consolidated shard headers, after conversion and 16-byte alignment.
  struct Placement {
    int world;
    size_t target, draft;
  };
  for (const auto [world, target, draft] : {Placement{1, 56717421392ull, 1799335936},
                                           Placement{2, 29356812112ull, 908013568},
                                           Placement{4, 15676506960ull, 462352384}}) {
    const auto cfg = Config::nano_config(world);
    check(cfg.recurrent_layers == 32 && cfg.sparse_layers == 8 && cfg.moe_layers == 28, "Nano pattern");
    check(cfg.heads * world == 24 && cfg.sparse_heads * world == 16 && cfg.index_heads == 4,
          "Nano head placement");
    check(cfg.state_bytes() * world == 32 * 24 * (128 * 64 * 4 + 704 * 3 * 2), "Nano state placement");
    check(resident_bytes(cfg) == target && layout(cfg.draft, cfg).bytes == draft &&
              vision_bytes(cfg) == 3339231232ull, "Nano weight placement");
    size_t tensors = 0;
    for (int i = 0; i <= cfg.vision_global; ++i) {
      const auto l = layout(i, cfg);
      tensors += l.tensors.size();
      for (size_t j = 0; j < l.tensors.size(); ++j) {
        const auto& b = l.tensors[j];
        if (!b.mxfp8) continue;
        const auto& scale = l.tensors.at(++j);
        check(b.dtype == dgpp::DType::BF16 && scale.dtype == dgpp::DType::F32 && scale.mxfp8 &&
                  scale.offset == b.offset + b.bytes() && scale.local_rows() == b.local_rows() &&
                  scale.local_cols() * 32 == b.local_cols() && scale.placement == b.placement,
              "misaligned MXFP8 projection pair");
      }
    }
    check(tensors == 60861, "incomplete Nano binding table");
  }
  check_mxfp8();
}

void check_flash_layout() {
  using namespace dgpp::nemo;
  constexpr auto cfg = Config::flash_config(3);
  // Independently sized from the 13 shard headers with 16-byte alignment.
  constexpr size_t target[] = {87466576272ull, 87466576272ull, 87465134480ull};
  constexpr size_t draft[] = {2273094144ull, 2241374720ull, 2241374720ull};
  for (int r = 0; r < 3; ++r) {
    check(resident_bytes(cfg, r) == target[r] && layout(cfg.draft, cfg, r).bytes == draft[r] &&
              vision_bytes(cfg) == 3394281472ull, "TP3 weight placement");
    const auto fusion = cfg.fusion_slice(r);
    check(fusion.begin / cfg.hidden == (fusion.begin + fusion.size - 1) / cfg.hidden,
          "TP3 fusion crosses normalization boundary");
    check(cfg.vocab_slice(r).size % 128 == 0, "partial vocabulary screen block");
  }
  // Every tensor must reconstruct exactly, with only a final padded tail.
  size_t payload = 0;
  for (int i = 0; i <= cfg.vision_global; ++i) {
    const Layout parts[] = {layout(i, cfg, 0), layout(i, cfg, 1), layout(i, cfg, 2)};
    for (size_t j = 0; j < parts[0].tensors.size(); ++j) {
      const auto& b = parts[0].tensors[j];
      payload += size_t(b.rows) * std::max(1, b.cols) * dgpp::dtype_size(b.dtype);
      if (b.placement == Split::Replicate) continue;
      const int extent = b.placement == Split::Rows ? b.rows : b.cols;
      int end = 0;
      for (const auto& l : parts) {
        const auto& t = l.tensors.at(j);
        check(t.name == b.name && t.slice.begin == end && end < extent, "noncontiguous Flash slice");
        end += t.slice.size;
      }
      check(end >= extent, "missing Flash tensor tail");
      if (b.name == "output.weight" || b.name == "mtp_linear.weight")
        check(end == extent, "unexpected padding in vocabulary or MTP fusion");
    }
  }
  check(payload == 258257436246ull, "Flash checkpoint size changed");
  check(resident_bytes() == 65560902032ull, "unexpected TP4 placement");
}

void check_padded_slices() {
  using namespace dgpp;
  using namespace dgpp::nemo;
  // The final rank owns two of its four rows/columns. Give each row a
  // distinct pattern so an incorrect source pitch cannot pass this test.
  test::TempDir root("nemochonk-tp3");
  const auto path = root.path() / "shard.safetensors";
  const std::string header = R"({"up":{"dtype":"BF16","shape":[10,2],"data_offsets":[0,40]},)"
                             R"("down":{"dtype":"U8","shape":[4,10],"data_offsets":[40,80]}})";
  const uint64_t size = header.size();
  {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out << header;
    for (int i = 1; i <= 80; ++i) out.put(char(i));
  }
  const auto shard = SafetensorsFile::open(path.string());
  TensorTable tensors;
  shard->for_each([&](const TensorInfo& t) { tensors.emplace(t.name, &t); });
  for (int r = 0; r < 3; ++r) {
    Layout part(3, r);
    part.add("up", 10, 2, Split::Rows, DType::BF16, false, {4 * r, 4});
    part.add("down", 4, 10, Split::Columns, DType::U8, false, {4 * r, 4});
    std::vector<uint8_t> data(part.bytes, 255);
    part.materialize(tensors, "", data.data());
    for (int j = 0; j < 16; ++j) {
      const int row = 4 * r + j / 4, col = 4 * r + j % 4;
      check(data[j] == (row < 10 ? 1 + 16 * r + j : 0), "padded TP3 rows");
      check(data[16 + j] == (col < 10 ? 41 + 10 * (j / 4) + col : 0), "padded TP3 columns");
    }
  }
}

void check_projection_groups() {
  using namespace dgpp::nemo;
  const int32_t lengths[] = {32, 33, 43, 31, 42, 32, 34};
  dgpp::RowRun run{};
  run.span_lens = lengths;
  run.num_spans = 7;
  run.T = 247;
  const ProjectionGroups groups(run, flash);
  check(groups.split() && groups.wide.size() == 3 && groups.rows == 152, "wide row count");
  const auto& r = groups.wide;
  check(r[0].first == 32 && r[0].count == 76 && r[0].packed == 0 &&
        r[1].first == 139 && r[1].count == 42 && r[1].packed == 76 &&
        r[2].first == 213 && r[2].count == 34 && r[2].packed == 118, "wide projection offsets");
  check(!ProjectionGroups(run, Config::flash_config(3)).split(), "three-rank projection groups");
  run.decode_spans = 1;
  check(!ProjectionGroups(run, flash).split(), "mixed verification keeps its spans");
  run.decode_spans = 0;
  run.num_spans = 4;
  run.T = 139;
  check(!ProjectionGroups(run, flash).split(), "already adjacent readers");
}

void check_index_plan(int world) {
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
  for (int rank = 0; rank < world; ++rank) {
    IndexPlan plan(run, &bus, rank, world);
    check(plan.shards.size() == 2, "index span eligibility");
    const auto& a = plan.shards[0];
    const auto& b = plan.shards[1];
    check(a.first == 772 && a.rows == 640 && a.words == topk, "unsigned index boundary");
    check(b.first == 1924 && b.rows == 681 && b.words == 2 * topk, "wide index boundary");
    for (const auto& shard : plan.shards)
      for (const auto& range : shard.owned)
        for (int i = range.first; i < range.first + range.rows; ++i) {
          check(bus.gather_owner(i - shard.first, shard.rows, shard.words, world) == rank, "index stripe owner");
          ++visits.at(i);
        }
  }
  for (int i = 0; i < run.T; ++i)
    check(visits[i] == ((i >= 772 && i < 1412) || (i >= 1924 && i < 2605)), "index query coverage");
  run = {};
  run.pos0 = 8192;
  run.T = 1024;
  check(IndexPlan(run, &bus, 0, world).shards.size() == 1, "scalar index plan");
  check(IndexPlan(run, nullptr, 0, world).shards.empty(), "index without transport");
  run.decode = true;
  check(IndexPlan(run, &bus, 0, world).shards.empty(), "decode must stay local");
  run.decode = false;
  run.capture = true;
  check(IndexPlan(run, &bus, 0, world).shards.empty(), "capture must stay local");
}

// Two conversations with the same tools and system prompt get one head
// boundary, behind both and in front of the user message.
void check_opening(const dgpp::serve::NemoChonkFrontend& frontend) {
  auto ids = frontend.boundary_token_ids();
  std::sort(ids.begin(), ids.end());
  const auto head = [&](const std::string& system, const std::string& user,
                        std::vector<int64_t>* opening) {
    const std::string json =  // the parsed values point into it
        "{\"messages\":[" +
        (system.empty() ? "" : "{\"role\":\"system\",\"content\":\"" + system + "\"},") +
        "{\"role\":\"user\",\"content\":\"" + user +
        "\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"last_tool\","
        "\"description\":\"d\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]}";
    const auto doc = dgpp::minijson::parse(json);
    const auto prompt = frontend.prepare_chat(doc.root).tokens;
    const auto cuts = dgpp::serve::role_boundaries(prompt, ids, frontend.self_opened_turn_marker());
    const int64_t at = dgpp::serve::opening_boundary(frontend, doc.root, prompt, cuts);
    check(at > 0 && at < static_cast<int64_t>(prompt.size()), "the prompt has an opening");
    opening->assign(prompt.begin(), prompt.begin() + at);
    return at;
  };
  std::vector<int64_t> a, b;
  check(head("Rules. END_OF_SYSTEM", "Explain this.", &a) ==
                head("Rules. END_OF_SYSTEM", "Rename it.", &b) &&
            a == b,
        "two conversations share one opening");
  const std::string text = frontend.decode_ids(a);
  check(text.find("END_OF_SYSTEM") != std::string::npos &&
            text.find("last_tool") != std::string::npos &&
            text.find("Explain") == std::string::npos,
        "the opening holds the system prompt and the tools, and ends before the user message");
}

void check_message_order(const dgpp::serve::NemoChonkFrontend& frontend) {
  using dgpp::minijson::parse;
  using dgpp::minijson::Value;
  const auto user = parse(R"({"role":"user","content":"Stop."})").root;
  const auto reply = parse(R"({"role":"assistant","content":"Done."})").root;
  const auto calls = parse(R"({"role":"assistant","tool_calls":[
    {"id":"a","function":{"name":"lint","arguments":{}}},
    {"id":"b","function":{"name":"test","arguments":{}}}]})")
                         .root;
  const auto a = parse(R"({"role":"tool","tool_call_id":"a","content":"clean"})").root;
  const auto b = parse(R"({"role":"tool","tool_call_id":"b","content":"passed"})").root;
  const auto reject = [&](std::vector<Value> messages, std::string_view reason) {
    const auto globals = Value::make_object({{"messages", Value::make_array(std::move(messages))}});
    try {
      frontend.prepare_chat(globals);
    } catch (const std::invalid_argument& e) {
      check(std::string_view(e.what()).find(reason) != std::string_view::npos, e.what());
      return;
    }
    throw std::runtime_error("accepted invalid NemoChonk history");
  };
  reject({user, calls, user}, "messages[2]");
  reject({user, calls, a, user}, "messages[3]");
  reject({user, calls, a}, "one result per tool call");
  reject({user, calls, a, b, a}, "messages[4]");
  reject({user, calls, a, b, user, a}, "messages[5]");
  reject({reply, user}, "messages[0]");
  reject({user, reply}, "final user message or tool result");
}

void check_reasoning(const dgpp::serve::NemoChonkFrontend& frontend) {
  using dgpp::minijson::parse;
  const auto tokens_of = [&](const char* json) { return frontend.prepare_chat(parse(json).root).tokens; };
  const auto plain = tokens_of(
      R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."},{"role":"user","content":"Next"}]})");
  check(tokens_of(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"","content":"Hello."},{"role":"user","content":"Next"}]})") ==
            plain,
        "empty reasoning_content must not emit [THINK][/THINK]");
  check(tokens_of(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":null,"content":"Hello."},{"role":"user","content":"Next"}]})") ==
            plain,
        "null reasoning_content must not emit [THINK][/THINK]");
  // Splitting a single Tekken token across parts must not change the prompt.
  const auto with_array = tokens_of(R"({"messages":[
    {"role":"user","content":"Hi"},
    {"role":"assistant","reasoning_content":"Plan.","content":[
      {"type":"text","text":"Hel"},{"type":"text","text":""},{"type":"text","text":"lo."}]},
    {"role":"user","content":"Next"}]})");
  const auto with_string = tokens_of(
      R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Plan.","content":"Hello."},{"role":"user","content":"Next"}]})");
  check(with_array == with_string, "split assistant text must tokenize as a single string");
  const auto reasoning_only = tokens_of(
      R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Plan.","content":""},{"role":"user","content":"Next"}]})");
  check(std::find(reasoning_only.begin(), reasoning_only.end(), 34) != reasoning_only.end() &&
            std::find(reasoning_only.begin(), reasoning_only.end(), 35) != reasoning_only.end(),
        "reasoning-only turn emits [THINK]...[/THINK]");
  bool rejected = false;
  try {
    (void)tokens_of(
        R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":123,"content":"Hello."},{"role":"user","content":"Next"}]})");
  } catch (const std::invalid_argument& e) {
    rejected = std::string_view(e.what()).find("messages[1]") != std::string_view::npos;
  }
  check(rejected, "non-string reasoning_content must be refused");
  bool bad_part = false;
  try {
    (void)tokens_of(
        R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"x"}}]},{"role":"user","content":"Next"}]})");
  } catch (const std::invalid_argument& e) {
    bad_part = std::string_view(e.what()).find("messages[1]") != std::string_view::npos;
  }
  check(bad_part, "non-text assistant content part must be refused");
}

// As in GenerationService::parse_chat(), only recalled calls arrive as
// strings. The parsed fields borrow the original fixture's argument text.
dgpp::minijson::Value parse_openai_arguments(const dgpp::minijson::Value& root) {
  std::vector<dgpp::minijson::Member> root_members;
  for (const auto& m : root.members()) {
    if (m.key != "messages") {
      root_members.push_back(m);
      continue;
    }
    std::vector<dgpp::minijson::Value> msgs;
    for (const auto& msg : m.value.items()) {
      const auto* tcs = msg.find("tool_calls");
      if (!tcs || !tcs->is_array()) {
        msgs.push_back(msg);
        continue;
      }
      std::vector<dgpp::minijson::Value> calls;
      for (const auto& tc : tcs->items()) {
        const auto* fn = tc.find("function");
        const auto* args = fn ? fn->find("arguments") : nullptr;
        if (!fn || !args || !args->is_string()) {
          calls.push_back(tc);
          continue;
        }
        auto parsed = dgpp::minijson::parse_document(args->as_string());
        check(parsed.root.is_object(), "fixture tool arguments require an object");
        std::vector<dgpp::minijson::Member> fn_m;
        for (const auto& fm : fn->members())
          fn_m.push_back(fm.key == "arguments"
                             ? dgpp::minijson::Member{"arguments", std::move(parsed.root)}
                             : fm);
        std::vector<dgpp::minijson::Member> tc_m;
        for (const auto& tm : tc.members())
          tc_m.push_back(tm.key == "function"
                             ? dgpp::minijson::Member{"function", dgpp::minijson::Value::make_object(std::move(fn_m))}
                             : tm);
        calls.push_back(dgpp::minijson::Value::make_object(std::move(tc_m)));
      }
      std::vector<dgpp::minijson::Member> msg_m;
      for (const auto& mm : msg.members())
        msg_m.push_back(mm.key == "tool_calls"
                            ? dgpp::minijson::Member{"tool_calls", dgpp::minijson::Value::make_array(std::move(calls))}
                            : mm);
      msgs.push_back(dgpp::minijson::Value::make_object(std::move(msg_m)));
    }
    root_members.push_back({"messages", dgpp::minijson::Value::make_array(std::move(msgs))});
  }
  return dgpp::minijson::Value::make_object(std::move(root_members));
}

void check_call_text(const dgpp::serve::NemoChonkFrontend& frontend, const dgpp::text::Tokenizer& tok) {
  using dgpp::minijson::parse;
  check(frontend.writes_call_arguments_as_given(),
        "NemoChonk must enable CallTextMemory for recalled tool arguments");
  const auto as_object = frontend.render_chat(parse(
      R"({"messages":[{"role":"user","content":"Go"},{"role":"assistant","content":"",)"
      R"("tool_calls":[{"id":"c1","type":"function","function":{"name":"edit","arguments":{"b":2,"a":1}}}]},)"
      R"({"role":"tool","tool_call_id":"c1","content":"ok"}]})").root);
  check(as_object.find(R"([ARGS]{"b": 2, "a": 1})") != std::string::npos,
        "object arguments serialize in mistral-common format");
  const auto as_string = frontend.render_chat(parse(
      R"({"messages":[{"role":"user","content":"Go"},{"role":"assistant","content":"",)"
      R"("tool_calls":[{"id":"c1","type":"function","function":{"name":"edit","arguments":"{\"a\":1,\"b\":2}"}}]},)"
      R"({"role":"tool","tool_call_id":"c1","content":"ok"}]})").root);
  check(as_string.find(R"([ARGS]{"a":1,"b":2})") != std::string::npos,
        "recalled string arguments are emitted verbatim");
  // Full roundtrip: ToolCallParser captures raw model_arguments -> CallTextMemory
  // recalls it when the client returns reordered keys -> prepare_chat repeats the
  // exact token sequence the model originally generated.
  {
    using namespace dgpp::text;
    const std::string model_args = R"({"b":2,"a":1})";
    std::vector<int64_t> emitted = {9};
    for (int64_t id : tok.encode_content("edit")) emitted.push_back(id);
    emitted.push_back(32);
    for (int64_t id : tok.encode_content(model_args)) emitted.push_back(id);
    ToolCallParser::Options options;
    options.start_in_reasoning = false;
    ToolCallParser parser(dgpp::serve::NemoChonkFrontend::controls(),
                          [&](const auto& ids) { return tok.decode(ids); }, {}, options);
    std::vector<ToolCallParser::Event> events;
    for (int64_t id : emitted) parser.feed(id, &events);
    parser.finish(&events);
    check(events.size() == 1 && events[0].kind == ToolCallParser::Event::Kind::kToolCall &&
              events[0].call.model_arguments == model_args,
          "NemoChonk ToolCallParser must capture raw model_arguments");
    CallTextMemory mem;
    mem.remember(events[0].call.name, events[0].call.model_arguments);
    const auto client_args = parse(R"({"a": 1, "b": 2})");
    const auto recalled = mem.recall("edit", client_args.root);
    check(recalled.has_value() && *recalled == model_args,
          "CallTextMemory must recall model spelling for reordered keys");
    const auto build_turn = [&](const dgpp::minijson::Value& arg_val) {
      using dgpp::minijson::Member;
      using dgpp::minijson::Value;
      Value fn = Value::make_object({Member{"name", Value::make_string("edit")}, Member{"arguments", arg_val}});
      Value tc = Value::make_object({Member{"id", Value::make_string("c1")},
                                     Member{"type", Value::make_string("function")},
                                     Member{"function", std::move(fn)}});
      Value user = Value::make_object({Member{"role", Value::make_string("user")},
                                       Member{"content", Value::make_string("Go")}});
      Value assistant = Value::make_object({Member{"role", Value::make_string("assistant")},
                                            Member{"content", Value::make_string("")},
                                            Member{"tool_calls", Value::make_array({std::move(tc)})}});
      Value tool = Value::make_object({Member{"role", Value::make_string("tool")},
                                       Member{"tool_call_id", Value::make_string("c1")},
                                       Member{"content", Value::make_string("ok")}});
      return Value::make_object({Member{"messages", Value::make_array({std::move(user), std::move(assistant), std::move(tool)})}});
    };
    const auto unrecalled_tokens = frontend.prepare_chat(build_turn(client_args.root)).tokens;
    const auto precise = parse(R"({"id":18446744073709551614,"v":[0.10000000000000001,1.00e1]})");
    check(frontend.render_chat(build_turn(precise.root)).find(
              R"([ARGS]{"id": 18446744073709551614, "v": [0.10000000000000001, 10.0]})") != std::string::npos,
          "unrecalled arguments retain exact numbers and normal mapping spacing");
    check(std::search(unrecalled_tokens.begin(), unrecalled_tokens.end(), emitted.begin(), emitted.end()) ==
              unrecalled_tokens.end(),
          "without recall, reordered client arguments diverge from emitted tokens");
    const auto recalled_tokens = frontend.prepare_chat(build_turn(dgpp::minijson::Value::make_string(*recalled))).tokens;
    check(std::search(recalled_tokens.begin(), recalled_tokens.end(), emitted.begin(), emitted.end()) !=
              recalled_tokens.end(),
          "recalled NemoChonk tool call must repeat the model's exact token IDs");
    const auto render = [&](std::string_view arguments) {
      return frontend.render_chat(build_turn(dgpp::minijson::Value::make_string(arguments)));
    };
    check(render(" \t{} \n").find("[ARGS] \t{} \n</s>") != std::string::npos,
          "whitespace around a single recalled object must be preserved");
    for (const char* invalid : {"{} trailing", "{}{}", "{\"x\":1} []"}) {
      bool refused = false;
      try {
        (void)render(invalid);
      } catch (const std::runtime_error&) {
        refused = true;
      }
      check(refused, "recalled tool arguments must end after one JSON object");
    }
  }
  bool rejected = false;
  try {
    (void)frontend.prepare_chat(parse(
        R"({"messages":[{"role":"user","content":"Go"},{"role":"assistant","content":"",)"
        R"("tool_calls":[{"id":"c1","type":"function","function":{"name":"edit","arguments":"[1,2]"}}]},)"
        R"({"role":"tool","tool_call_id":"c1","content":"ok"}]})").root);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "non-object string arguments must be refused");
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
    check(e.call.model_arguments == R"({"city":"a}b"})", "model_arguments must preserve raw call text");
  }

  // Unconstrained generation may close the object and continue in the
  // same Tekken token. Test every such ending in the loaded vocabulary.
  std::vector<int64_t> prefix{9};
  for (auto id : tok.encode_content("weather")) prefix.push_back(id);
  prefix.push_back(32);
  for (auto id : tok.encode_content("{")) prefix.push_back(id);
  int valid = 0, invalid = 0;
  for (int64_t id = 0; id <= tok.max_id(); ++id) {
    const auto tail = tok.decode(id);
    if (!tail.starts_with('}')) continue;
    ToolCallParser candidate(markers, [&](const auto& ids) { return tok.decode(ids); }, {}, options);
    events.clear();
    for (auto token : prefix) candidate.feed(token, &events);
    candidate.feed(id, &events);
    candidate.finish(&events);
    check(events.size() == 1, "a single call or its literal fallback is required");
    const auto& event = events.front();
    if (tail.find_first_not_of(" \t\r\n", 1) == std::string::npos) {
      ++valid;
      check(event.kind == ToolCallParser::Event::Kind::kToolCall && event.call.model_arguments == "{" + tail,
            "closing token lost trailing JSON whitespace");
    } else {
      ++invalid;
      check(event.kind == ToolCallParser::Event::Kind::kContent && event.text == tok.decode(prefix) + tail,
            "malformed call must fall back to literal content");
    }
  }
  check(valid && invalid, "expected both complete and malformed Tekken call endings");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--layout") {
    check_flash_layout();
    check_padded_slices();
    check_nano_layout();
    return 0;
  }
  check_projection_groups();
  check_index_plan(2);
  check_index_plan(3);
  check_index_plan(4);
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
  static_assert(Flash::next_solo_depth(5, 0) == 2);
  static_assert(Flash::next_solo_depth(5, 2) == 3);
  static_assert(Flash::next_solo_depth(7, 6) == 7);
  static_assert(Flash::batch_chain_limit(dgpp::nemo::Config::flash_config(4), 7) == 3);
  static_assert(Flash::batch_chain_limit(dgpp::nemo::Config::flash_config(4), 2) == 2);
  static_assert(Flash::batch_chain_limit(dgpp::nemo::Config::flash_config(3), 5) == 5);
  static_assert(Flash::greedy_row_ms(131071, 2.2f) == 2.2f);
  static_assert(Flash::greedy_row_ms(131072, 2.2f) == 6.5f);
  static_assert(Flash::greedy_row_ms(524288, 7.f) == 7.f);
  static_assert(Flash::grow_solo_chain(false, 1, 1, 131071));
  static_assert(!Flash::grow_solo_chain(false, 7, 7, 131072));
  static_assert(!Flash::grow_solo_chain(false, 10, 5, 524288));
  static_assert(Flash::grow_solo_chain(false, 10, 6, 524288));
  static_assert(Flash::grow_solo_chain(false, 8, 5, 131072));
  static_assert(Flash::grow_solo_chain(true, 7, 3, 524288));
  static_assert(!Flash::grow_solo_chain(false, 0, 0));
  static_assert(!Flash::grow_solo_chain(false, 24, 7));
  static_assert(Flash::grow_solo_chain(false, 18, 11));
  static_assert(!Flash::grow_solo_chain(true, 6, 6));
  static_assert(!Flash::grow_solo_chain(true, 7, 2));
  static_assert(Flash::grow_solo_chain(true, 7, 3));
  static_assert(Flash::grow_solo_chain(true, 8, 4));
  static_assert(!Flash::grow_solo_chain(true, 10, 4));
  static_assert(Flash::sampled_chain_limit(2, {}, {}) == 2);
  static_assert(Flash::sampled_chain_limit(7, {}, {}) == 3);
  static_assert(Flash::sampled_chain_limit(7, {16, 16, 16, 15, 1}, {16, 15, 15, 14, 0}) == 5);
  static_assert(Flash::sampled_chain_limit(4, {16, 16, 16, 15, 1}, {16, 15, 15, 14, 0}) == 4);
  static_assert(Flash::sampled_chain_limit(7, {16, 16, 16, 15, 1}, {16, 15, 11, 4, 0}) == 4);
  static_assert(Flash::sampled_chain_limit(7, {16, 16, 8, 8, 8, 8}, {16, 15, 8, 7, 5, 4}) == 7);
  using dgpp::nemo::Prefill;
  static_assert(!Prefill::eligible(2048) && !Prefill::eligible(4095) && !Prefill::eligible(8193));
  static_assert(Prefill::eligible(4096) && Prefill::eligible(12288) && Prefill::eligible(16384));
  static_assert(!Prefill::eligible(20480));
  const auto cfg4 = dgpp::nemo::Config::flash_config();
  check(Prefill::bytes({}, cfg4, 8192) == 0, "no extra default prefill memory");
  const auto mx_bytes = Prefill::bytes({.mxfp8 = true}, cfg4, 8192);
  check(Prefill::bytes({.mxfp8 = true}, cfg4, 16384) == mx_bytes + size_t{2} * 8192 * 5632 * 33 / 32,
        "independent MXFP8 activation buffers");
  for (auto cfg : {dgpp::nemo::Config::flash_config(3), dgpp::nemo::Config::nano_config(4)}) {
    try {
      (void)Prefill::bytes({.mxfp8 = true}, cfg, 8192);
      throw std::runtime_error("MXFP8 prefill accepted unsupported model");
    } catch (const std::invalid_argument&) {}
  }
  if (!Prefill::wy_available()) {
    try {
      (void)Prefill::bytes({.wy = true}, cfg4, 8192);
      throw std::runtime_error("WY accepted without build support");
    } catch (const std::invalid_argument&) {}
  }
  const int chunk = Flash::prefill_chunk_tokens();
  for (int size : {1024, 2048, 3072, 4096, 8192, 16384}) {
    Flash::set_prefill_chunk_tokens(size);
    check(Flash::prefill_chunk_tokens() == size, "prefill planning width");
    check(Flash::prefix_chunk_tokens() == std::min(4096, size), "cache cut independent of wide compute");
  }
  for (int size : {0, 512, 1152, 17408}) {
    try {
      Flash::set_prefill_chunk_tokens(size);
      throw std::runtime_error("invalid prefill width accepted");
    } catch (const std::invalid_argument&) {
      check(Flash::prefill_chunk_tokens() == 16384, "invalid width changed planning");
    }
  }
  Flash::set_prefill_chunk_tokens(chunk);
  {
    Flash::PrefillCursor cursor{};
    cursor.end = 8192;
    cursor.cuts = {4096};
    check(Flash::can_checkpoint(cursor, 8192), "retain the middle cut inside a full final pass");
    check(!Flash::can_checkpoint(cursor, 4096), "a smaller budget must yield at the cut");
    cursor.next = 4096;
    cursor.end = 12288;
    cursor.cuts = {8192};
    check(!Flash::can_checkpoint(cursor, 8192), "respect a fixed budget grid after attachment");
    cursor.relative_budget = true;
    check(Flash::can_checkpoint(cursor, 8192), "use the full relative budget after attachment");
    cursor.next = 0;
    cursor.end = 8192;
    cursor.cuts = {4096, 6144};
    check(!Flash::can_checkpoint(cursor, 8192), "do not bypass another boundary");
    cursor.next = 16384;
    cursor.end = 32768;
    cursor.cuts = {4096, 28672};
    cursor.cut_index = 1;
    check(Flash::can_checkpoint(cursor, 16384), "checkpoint after a previous pass");
    ++cursor.end;
    check(!Flash::can_checkpoint(cursor, 16384), "unaligned end");
    --cursor.end;
    std::vector<dgpp::ImageInput> images(1);
    cursor.images = &images;
    check(!Flash::can_checkpoint(cursor, 16384), "keep the image walk separate");
  }
  namespace nemo = dgpp::nemo;
  std::string error;
  const bool nano = argc == 3 && std::string_view(argv[2]) == "--nano";
  check(argc == 2 || nano, "expected prompt fixture and optional --nano");
  const auto path = dgpp::hf::model_dir(nano ? "mistralai/NemoChonk-Nano-95B-A7B-Preview"
                                            : "mistralai/NemoChonk-Flash-422B-A24B-Preview", &error);
  if (path.empty()) {
    std::fprintf(stderr, "NemoChonk: %s\n", error.c_str());
    return 2;
  }
  const auto arch = nano ? dgpp::ModelArchitecture::NemoChonkNano : dgpp::ModelArchitecture::NemoChonkFlash;
  check(dgpp::detect_architecture_file(path) == arch, "checkpoint detection");
  if (nano) {
    for (int world : {1, 2, 4}) {
      const auto cfg = nemo::validate(path, world);
      check(cfg.nano && cfg.ranks == world && cfg.inner * world == 4096, "Nano placement");
    }
  } else {
    for (int world : {3, 4}) {
      const auto cfg = nemo::validate(path, world);
      check(!cfg.nano && cfg.ranks == world, "Flash placement");
    }
  }
  bool rejected = false;
  try {
    nemo::validate(path, nano ? 3 : 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "unsupported placement accepted");
  const auto tokenizer = dgpp::serve::checkpoint_text_asset(path, "tokenizer.json");
  const auto tok = dgpp::text::Tokenizer::load(tokenizer.string(), 256);
  const dgpp::serve::NemoChonkFrontend frontend(&tok);
  std::ifstream file(argv[1]);
  std::string line;
  int count = 0;
  while (std::getline(file, line)) {
    const auto doc = dgpp::minijson::parse(line);
    const auto& ref = doc.root.at("tokens").items();
    const auto input = frontend.prepare_chat(parse_openai_arguments(doc.root));
    const auto& got = input.tokens;
    if (std::any_of(ref.begin(), ref.end(), [](const auto& id) { return id.as_int() == 10; })) {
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
  check(count >= 19, "empty or incomplete Tekken fixture");
  check_opening(frontend);
  check_message_order(frontend);
  check_reasoning(frontend);
  check_call_text(frontend, tok);
  check_tools(tok);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
