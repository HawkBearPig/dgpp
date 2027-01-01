// The memory of the tool calls a model wrote (text/call_text.hpp): a call's
// arguments recall the model's own text whatever spelling a client returns
// them in, and nothing but an equal value recalls a text.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/test.hpp"
#include "loaders/minijson.hpp"
#include "text/call_text.hpp"

namespace {
using dgpp::text::CallTextMemory;

void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

// The key of `text` under `name` (the text is kept alive by the caller's
// string: a parse's values view it).
std::optional<std::string> key_of(const std::string& name, const std::string& text) {
  const auto parsed = dgpp::minijson::parse(text);
  return CallTextMemory::key(name, parsed.root);
}

std::optional<std::string> recall(CallTextMemory& memory, const std::string& name, const std::string& text) {
  const auto parsed = dgpp::minijson::parse(text);
  return memory.recall(name, parsed.root);
}

// ---- a JSON value the fuzz can spell several ways --------------------------

struct Node {
  enum class Kind { kNull, kBool, kInt, kReal, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool flag = false;
  int64_t integer = 0;
  std::string real;  // a spelling of a non-integral number: digits, a point, digits
  std::string text;  // UTF-8
  std::vector<Node> items;
  std::vector<std::pair<std::string, Node>> members;  // distinct keys
};

struct Spelling {
  bool sort_keys = false;
  bool reverse_keys = false;
  bool spaces = false;       // ", " and ": "
  bool ascii = false;        // non-ASCII as \uXXXX (with surrogate pairs)
  bool slash = false;        // "/" as "\/"
  bool hex_controls = false; // \n as \u000a
};

void append_utf16_escape(std::string& out, uint32_t unit) {
  static const char kHex[] = "0123456789abcdef";
  out += "\\u";
  for (int shift = 12; shift >= 0; shift -= 4) out += kHex[(unit >> shift) & 0xf];
}

std::string spell_string(const std::string& s, const Spelling& sp) {
  std::string out = "\"";
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      if (c == '"') out += "\\\"";
      else if (c == '\\') out += "\\\\";
      else if (c == '\n') out += sp.hex_controls ? "\\u000a" : "\\n";
      else if (c == '\t') out += "\\t";
      else if (c == '/' && sp.slash) out += "\\/";
      else if (c < 0x20) append_utf16_escape(out, c);
      else out += static_cast<char>(c);
      ++i;
      continue;
    }
    const int len = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : 2;
    if (!sp.ascii) {
      out.append(s, i, static_cast<size_t>(len));
    } else {
      uint32_t cp = len == 4 ? c & 0x07 : len == 3 ? c & 0x0f : c & 0x1f;
      for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0x3f);
      if (cp >= 0x10000) {
        cp -= 0x10000;
        append_utf16_escape(out, 0xd800 + (cp >> 10));
        append_utf16_escape(out, 0xdc00 + (cp & 0x3ff));
      } else {
        append_utf16_escape(out, cp);
      }
    }
    i += static_cast<size_t>(len);
  }
  return out + "\"";
}

std::string spell(const Node& n, const Spelling& sp) {
  switch (n.kind) {
    case Node::Kind::kNull: return "null";
    case Node::Kind::kBool: return n.flag ? "true" : "false";
    case Node::Kind::kInt: return std::to_string(n.integer);
    case Node::Kind::kReal: return n.real;
    case Node::Kind::kString: return spell_string(n.text, sp);
    case Node::Kind::kArray: {
      std::string out = "[";
      for (size_t i = 0; i < n.items.size(); ++i) {
        if (i) out += sp.spaces ? ", " : ",";
        out += spell(n.items[i], sp);
      }
      return out + "]";
    }
    case Node::Kind::kObject: {
      std::vector<const std::pair<std::string, Node>*> order;
      for (const auto& m : n.members) order.push_back(&m);
      if (sp.sort_keys)
        std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) { return a->first < b->first; });
      if (sp.reverse_keys) std::reverse(order.begin(), order.end());
      std::string out = "{";
      for (size_t i = 0; i < order.size(); ++i) {
        if (i) out += sp.spaces ? ", " : ",";
        out += spell_string(order[i]->first, sp) + (sp.spaces ? ": " : ":") + spell(order[i]->second, sp);
      }
      return out + "}";
    }
  }
  return "null";
}

const char* const kWords[] = {"path", "limit", "command", "timeout", "code", "ünïcode", "日本語", "a/b", "q\"uote",
                              "back\\slash", "line\nbreak", "tab\there", "emoji \xF0\x9F\x98\x80", "", " ", "µs"};

Node random_node(std::mt19937& rng, int depth) {
  Node n;
  const int kind = static_cast<int>(rng() % (depth >= 3 ? 5 : 7));
  switch (kind) {
    case 0: n.kind = Node::Kind::kNull; break;
    case 1:
      n.kind = Node::Kind::kBool;
      n.flag = rng() % 2 != 0;
      break;
    case 2:
      n.kind = Node::Kind::kInt;
      n.integer = static_cast<int64_t>(rng() % 200001) - 100000;
      break;
    case 3:
      n.kind = Node::Kind::kReal;
      n.real = std::to_string(static_cast<int>(rng() % 1000)) + "." + std::to_string(1 + rng() % 9) +
               std::to_string(1 + rng() % 9);
      break;
    case 4:
      n.kind = Node::Kind::kString;
      for (int w = static_cast<int>(rng() % 4); w >= 0; --w) n.text += kWords[rng() % std::size(kWords)];
      break;
    case 5:
      n.kind = Node::Kind::kArray;
      for (int i = static_cast<int>(rng() % 4); i > 0; --i) n.items.push_back(random_node(rng, depth + 1));
      break;
    default:
      n.kind = Node::Kind::kObject;
      for (int i = static_cast<int>(rng() % 5); i > 0; --i) {
        std::string key = std::string(kWords[rng() % std::size(kWords)]) + std::to_string(i);
        n.members.emplace_back(std::move(key), random_node(rng, depth + 1));
      }
  }
  return n;
}

Node random_object(std::mt19937& rng) {
  Node n;
  n.kind = Node::Kind::kObject;
  for (int i = 1 + static_cast<int>(rng() % 5); i > 0; --i) {
    std::string key = std::string(kWords[rng() % std::size(kWords)]) + std::to_string(i);
    n.members.emplace_back(std::move(key), random_node(rng, 1));
  }
  return n;
}

// Changes one leaf (or the shape) so the value is another value.
void mutate(Node& n, std::mt19937& rng) {
  switch (n.kind) {
    case Node::Kind::kNull:
      n.kind = Node::Kind::kBool;
      break;
    case Node::Kind::kBool:
      n.flag = !n.flag;
      break;
    case Node::Kind::kInt:
      n.integer += 1;
      break;
    case Node::Kind::kReal:
      n.real += "5";
      break;
    case Node::Kind::kString:
      n.text += "x";
      break;
    case Node::Kind::kArray:
      if (n.items.empty() || rng() % 3 == 0) n.items.push_back(Node{});
      else mutate(n.items[rng() % n.items.size()], rng);
      break;
    case Node::Kind::kObject:
      if (n.members.empty() || rng() % 4 == 0) n.members.emplace_back("added key", Node{});
      else mutate(n.members[rng() % n.members.size()].second, rng);
      break;
  }
}

Spelling random_spelling(std::mt19937& rng) {
  Spelling sp;
  sp.sort_keys = rng() % 2 != 0;
  sp.reverse_keys = rng() % 3 == 0;
  sp.spaces = rng() % 2 != 0;
  sp.ascii = rng() % 2 != 0;
  sp.slash = rng() % 4 == 0;
  sp.hex_controls = rng() % 4 == 0;
  return sp;
}

}  // namespace

DGPP_TEST(call_text_key_follows_the_value_not_the_spelling) {
  const std::string model = R"({"path":"/tmp/a b.md","limit":500,"tags":["x","y"],"opts":{"b":true,"a":null}})";
  // Sorted keys, spaces, ASCII escapes, an escaped slash: one value.
  const std::string sorted = R"({"limit": 500, "opts": {"a": null, "b": true}, "path": "\/tmp\/a b.md", "tags": ["x", "y"]})";
  const auto k = key_of("read_file", model);
  require(k.has_value(), "an object has a key");
  require(k == key_of("read_file", sorted), "key order, spacing and escapes do not change the key");
  require(k != key_of("read_files", model), "another name is another call");
  require(k != key_of("read_file", R"({"path":"/tmp/a b.md","limit":501,"tags":["x","y"],"opts":{"b":true,"a":null}})"),
          "another number is another value");
  require(k != key_of("read_file", R"({"path":"/tmp/a b.md","limit":500,"tags":["y","x"],"opts":{"b":true,"a":null}})"),
          "an array's order is part of the value");
  require(k != key_of("read_file", R"({"path":"/tmp/a b.md","limit":500,"tags":["x","y"],"opts":{"b":true}})"),
          "a missing key is another value");
  require(key_of("f", R"({"s":"é😀"})") == key_of("f", "{\"s\":\"\xC3\xA9\xF0\x9F\x98\x80\"}"),
          "an escaped character is the character");
  require(key_of("f", R"({"n":1})") != key_of("f", R"({"n":"1"})"), "a number is not its digits as a string");
  require(key_of("f", R"({"n":true})") != key_of("f", R"({"n":1})"), "true is not one");
  // A name that ends like a value's start does not run into the value.
  require(key_of("f{", R"({"a":1})") != key_of("f", R"({"{a":1})"), "the name and the value stay apart");
  const std::string list = "[1,2]";
  const auto parsed = dgpp::minijson::parse(list);
  require(!CallTextMemory::key("f", parsed.root).has_value(), "arguments that are not an object have no key");
}

DGPP_TEST(call_text_recalls_what_the_model_wrote) {
  CallTextMemory memory;
  const std::string model = R"({"pattern":"*.md","target":"files","path":"/home/u","limit":50})";
  memory.remember("search_files", model);
  require(memory.entries() == 1 && memory.bytes() > model.size(), "one call kept");
  // What an agent client returns: compact, keys sorted.
  require(recall(memory, "search_files", R"({"limit":50,"path":"/home/u","pattern":"*.md","target":"files"})") == model,
          "sorted keys recall the model's text");
  require(recall(memory, "search_files", R"({"pattern": "*.md", "target": "files", "path": "/home/u", "limit": 50})") ==
              model,
          "a spaced spelling recalls the model's text");
  require(recall(memory, "search_files", model) == model, "the model's own text recalls itself");
  require(!recall(memory, "search_files", R"({"limit":51,"path":"/home/u","pattern":"*.md","target":"files"})"),
          "another value recalls nothing");
  require(!recall(memory, "read_file", model), "another tool recalls nothing");
  // The same value written another way later: the latest text stands.
  const std::string again = R"({"path":"/home/u","pattern":"*.md","target":"files","limit":50})";
  memory.remember("search_files", again);
  require(memory.entries() == 1 && recall(memory, "search_files", model) == again, "the latest text of a value stands");
  // What is not one JSON object is not kept.
  memory.remember("f", "[1,2]");
  memory.remember("f", R"({"a":1} trailing)");
  memory.remember("f", R"({"a":)");
  memory.remember("f", "");
  require(memory.entries() == 1, "only a JSON object is kept");
  // An empty object is a value like any other.
  memory.remember("now", "{}");
  require(recall(memory, "now", "{ }") == std::string("{}"), "an empty object recalls");
}

DGPP_TEST(call_text_does_not_substitute_a_rounded_number) {
  const auto check_pair = [](const std::string& a, const std::string& b) {
    const auto args = [](const std::string& n) { return R"({"p":[{"x":)" + n + R"(}],"id":4})"; };
    CallTextMemory first, second;
    first.remember("edit", args(a));
    require(!recall(first, "edit", args(b)), a + " recalled for " + b);
    second.remember("edit", args(b));
    require(!recall(second, "edit", args(a)), b + " recalled for " + a);
  };
  check_pair("1.0000000000000001", "1.0");
  check_pair("0.10000000000000001", "0.1");
  check_pair("18446744073709551615", "18446744073709551614");
  check_pair("-9223372036854775809", "-9223372036854775810");

  // Perturb the last digit far enough past the decimal point that the
  // values always land on the same double, across a range of magnitudes.
  std::mt19937 rng(270);
  for (int i = 0; i < 2000; ++i) {
    const std::string sign = rng() % 2 ? "-" : "";
    const std::string prefix = sign + std::to_string(1 + rng() % 9) + ".";
    const std::string exponent = "e" + std::to_string(static_cast<int>(rng() % 601) - 300);
    const std::string zeros(18 + rng() % 32, '0');
    check_pair(prefix + zeros + std::to_string(1 + rng() % 9) + exponent, prefix + "0" + exponent);
  }

  CallTextMemory memory;
  const std::string model = R"({"p":[{"x":1.00e-1}],"id":4})";
  memory.remember("edit", model);
  memory.remember("edit", R"({"p":[{"x":0.10000000000000001}],"id":4})");
  require(recall(memory, "edit", R"({"id":4, "p":[{"x":0.1}]})") == model,
          "a rounded number must not replace the text of an exactly matching call");
}

DGPP_TEST(call_text_forgets_the_least_recently_used_call_first) {
  CallTextMemory memory(4096);
  const auto text = [](int i) { return R"({"command":"echo )" + std::string(200, 'a' + static_cast<char>(i % 26)) + R"("})"; };
  for (int i = 0; i < 4; ++i) memory.remember("terminal", text(i));
  require(memory.entries() == 4, "four calls fit");
  require(recall(memory, "terminal", text(0)).has_value(), "the first call is still there (and is now the newest)");
  for (int i = 4; i < 12; ++i) {
    memory.remember("terminal", text(i));
    require(memory.bytes() <= memory.max_bytes(), "the memory stays under its bound");
    if (i == 5) require(recall(memory, "terminal", text(0)).has_value(), "a recalled call outlives the ones written before it");
  }
  require(!recall(memory, "terminal", text(1)), "the least recently used call was forgotten");
  require(recall(memory, "terminal", text(11)).has_value(), "the newest call is kept");
  // A call too large for a quarter of the memory is not kept.
  const size_t before = memory.entries();
  memory.remember("terminal", R"({"command":")" + std::string(3000, 'x') + R"("})");
  require(memory.entries() == before, "an oversized call is not kept");
  CallTextMemory off(0);
  off.remember("f", "{}");
  require(off.entries() == 0, "a memory of no bytes keeps nothing");
}

DGPP_TEST(call_text_random_values_recall_their_text_in_any_spelling_and_nothing_else_does) {
  // Random arguments objects, each written by the "model" in one spelling
  // and returned by a "client" in others: every spelling of the value
  // recalls the model's text exactly, and a value that differs anywhere
  // recalls nothing.
  std::mt19937 rng(20261205);
  int recalled = 0, refused = 0;
  for (int round = 0; round < 3000; ++round) {
    CallTextMemory memory;
    const Node value = random_object(rng);
    const std::string model = spell(value, random_spelling(rng));
    memory.remember("tool", model);
    require(memory.entries() == 1, "round " + std::to_string(round) + ": the model's call is kept: " + model);
    for (int s = 0; s < 4; ++s) {
      const std::string client = spell(value, random_spelling(rng));
      const auto got = recall(memory, "tool", client);
      require(got.has_value() && *got == model,
              "round " + std::to_string(round) + ": the client's spelling\n  " + client + "\ndoes not recall\n  " + model);
      ++recalled;
    }
    Node other = value;
    mutate(other, rng);
    const std::string changed = spell(other, random_spelling(rng));
    require(!recall(memory, "tool", changed).has_value(),
            "round " + std::to_string(round) + ": another value\n  " + changed + "\nrecalls the text of\n  " + model);
    ++refused;
  }
  std::printf("[ .. ] %d spellings recalled their model text, %d changed values recalled nothing\n", recalled, refused);
}
