#include "text/call_text.hpp"

#include <exception>
#include <utility>

#include "text/chat_template.hpp"
#include "text/json_grammar.hpp"

namespace dgpp::text {
namespace {

void append_argument(std::string& out, const minijson::Value& v, bool compact) {
  if (!v.is_object() && !v.is_array()) {
    if (!v.double_spelling().empty() && !json_numbers_round_trip(v))
      out += v.double_spelling();
    else
      out += json_text_of(v);
    return;
  }
  const char* separator = compact ? "," : ", ";
  out += v.is_object() ? '{' : '[';
  bool first = true;
  for (const auto& member : v.members()) {
    if (!first) out += separator;
    first = false;
    out += Value::string_value(member.key).to_json(false);
    out += compact ? ":" : ": ";
    append_argument(out, member.value, compact);
  }
  for (const auto& item : v.items()) {
    if (!first) out += separator;
    first = false;
    append_argument(out, item, compact);
  }
  out += v.is_object() ? '}' : ']';
}

}  // namespace

std::string format_call_arguments(const minijson::Value& arguments, bool compact) {
  std::string out;
  append_argument(out, arguments, compact);
  return out;
}

CallTextMemory::CallTextMemory(size_t max_bytes) : max_bytes_(max_bytes) {}

std::optional<std::string> CallTextMemory::key(std::string_view name, const minijson::Value& arguments) {
  if (!arguments.is_object()) return std::nullopt;
  try {
    // Both the model and the returning client can supply a number that
    // would round to the key of a different call.
    if (!json_numbers_round_trip(arguments)) return std::nullopt;
    Value::JsonStyle style;
    style.ensure_ascii = false;
    style.sort_keys = true;
    style.item_separator = ",";
    style.key_separator = ":";
    // The name's length keeps a name that ends like the start of a value
    // apart from a shorter name with a longer value.
    std::string out = std::to_string(name.size());
    out += ':';
    out += name;
    out += Value::from_minijson(arguments).to_json(style);
    return out;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

void CallTextMemory::remember(std::string_view name, std::string_view arguments_text) {
  if (max_bytes_ == 0) return;
  // The parse's values view the text they came from.
  const std::string text(arguments_text);
  std::optional<std::string> k;
  try {
    const auto parsed = minijson::parse_document(text);
    k = key(name, parsed.root);
  } catch (const std::exception&) {
    return;
  }
  if (!k) return;
  const size_t cost = k->size() + text.size();
  if (cost > max_bytes_ / 4) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (const auto it = index_.find(*k); it != index_.end()) {
    // The same value again: the latest text stands.
    // The index entry views the list node's key: it goes first.
    const Order::iterator node = it->second;
    index_.erase(it);
    bytes_ -= node->key.size() + node->text.size();
    order_.erase(node);
  }
  order_.push_front(Entry{std::move(*k), text});
  index_.emplace(order_.front().key, order_.begin());
  bytes_ += cost;
  while (bytes_ > max_bytes_ && order_.size() > 1) {
    const Entry& last = order_.back();
    bytes_ -= last.key.size() + last.text.size();
    index_.erase(last.key);
    order_.pop_back();
  }
}

std::optional<std::string> CallTextMemory::recall(std::string_view name, const minijson::Value& arguments) {
  const std::optional<std::string> k = key(name, arguments);
  if (!k) return std::nullopt;
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = index_.find(*k);
  if (it == index_.end()) return std::nullopt;
  order_.splice(order_.begin(), order_, it->second);  // the iterator stays valid
  return it->second->text;
}

size_t CallTextMemory::bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return bytes_;
}

size_t CallTextMemory::entries() const {
  std::lock_guard<std::mutex> lock(mu_);
  return order_.size();
}

}  // namespace dgpp::text
