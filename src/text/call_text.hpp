#pragma once
// The tool calls a model wrote, kept so a later prompt can repeat them.
//
// A reply's tool call reaches the client as a name and an arguments string,
// and comes back in the history of the next request. What comes back is the
// same value in the client's spelling: its JSON library's key order, spacing
// and escapes (one agent client sorts the keys of every call it returns). A
// template that writes the arguments into the prompt then writes a call the
// model did not write, the prompt parts from the cached reply at that call,
// and the turn reads the whole reply again.
//
// This memory maps a call's value to the text the model wrote for it. The
// key is the call's name and its arguments with the keys of every object in
// code point order, so spelling and key order do not matter and nothing but
// an equal value matches. A frontend whose template writes an arguments
// string as it is takes the recalled text in place of the client's.
//
// The memory holds at most `max_bytes` of keys and texts and forgets the
// least recently used call first. It is safe to use from several threads.
#include <cstddef>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "loaders/minijson.hpp"

namespace dgpp::text {

// Render a client's mapping on a recall miss, retaining the source digits
// of any number whose value would change in the usual JSON rendering.
std::string format_call_arguments(const minijson::Value& arguments, bool compact);

class CallTextMemory {
 public:
  static constexpr size_t kDefaultBytes = size_t{8} << 20;
  explicit CallTextMemory(size_t max_bytes = kDefaultBytes);

  // The key of a call. nullopt when `arguments` is not a JSON object or
  // contains a number that would change value in the key.
  static std::optional<std::string> key(std::string_view name, const minijson::Value& arguments);

  // Keeps `arguments_text`, the JSON object the model wrote as the call's
  // arguments. Text that is not one JSON object is ignored, and so is a
  // call too large to be worth a quarter of the memory.
  void remember(std::string_view name, std::string_view arguments_text);

  // The text kept for a call of this name whose arguments have this value.
  std::optional<std::string> recall(std::string_view name, const minijson::Value& arguments);

  size_t bytes() const;
  size_t entries() const;
  size_t max_bytes() const { return max_bytes_; }

 private:
  struct Entry {
    std::string key;
    std::string text;
  };
  using Order = std::list<Entry>;

  size_t max_bytes_;
  mutable std::mutex mu_;
  Order order_;  // most recently used first
  std::unordered_map<std::string_view, Order::iterator> index_;  // views of the entries' keys
  size_t bytes_ = 0;
};

}  // namespace dgpp::text
