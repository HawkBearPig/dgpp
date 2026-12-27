#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <utility>
#include <vector>

#include "serve/generation_service.hpp"

namespace dgpp::serve {

// The positions in a rendered prompt where a role marker opens a new message.
// `marker_ids` is sorted; `turn_marker` is ModelFrontend::self_opened_turn_marker.
inline std::vector<int64_t> role_boundaries(const std::vector<int64_t>& prompt,
                                            const std::vector<int64_t>& marker_ids,
                                            int64_t turn_marker) {
  std::vector<int64_t> out;
  if (marker_ids.empty()) return out;
  const auto marker = [&](int64_t id) {
    return std::binary_search(marker_ids.begin(), marker_ids.end(), id);
  };
  if (turn_marker < 0) {
    for (size_t i = 1; i < prompt.size(); ++i)
      if (marker(prompt[i])) out.push_back(static_cast<int64_t>(i));
    return out;
  }
  // The model opens its own turn. A prompt that ends "…<end of message>"
  // is answered from its last token on, and an answer's cached state stops
  // at its end-of-sampling token, which is never fed. Both are one token
  // before the marker of the speaker that follows, so that is where a
  // change of speaker cuts. A marker that continues the same speaker (the
  // blocks of one turn, a system prompt's parts) cuts at itself.
  const auto push = [&](int64_t at) {
    if (at >= 1 && (out.empty() || at > out.back())) out.push_back(at);
  };
  int64_t speaker = !prompt.empty() && marker(prompt[0]) ? prompt[0] : -1;
  for (size_t i = 1; i < prompt.size(); ++i) {
    if (!marker(prompt[i])) continue;
    push(static_cast<int64_t>(i) - (prompt[i] != speaker ? 1 : 0));
    speaker = prompt[i];
  }
  // The end of a chat prompt the model answers: its marker comes next.
  if (speaker >= 0 && speaker != turn_marker) push(static_cast<int64_t>(prompt.size()) - 1);
  return out;
}

// Where the conversation's opening ends: the last boundary before the first
// user message, after the tools and the leading system messages. 0 when the
// prompt opens with a user message, -1 when it cannot be told. Read off a
// second rendering of the same opening with another user message, so it holds
// for any order the template writes the parts in.
inline int64_t opening_boundary(const ModelFrontend& frontend, const minijson::Value& globals,
                                const std::vector<int64_t>& prompt,
                                const std::vector<int64_t>& boundaries) {
  using minijson::Member;
  using minijson::Value;
  const Value* messages = globals.find("messages");
  if (boundaries.empty() || messages == nullptr || !messages->is_array()) return -1;
  std::vector<Value> opening;
  for (const Value& m : messages->items()) {
    const Value* role = m.find("role");
    if (role == nullptr || !role->is_string() ||
        (role->as_string() != "system" && role->as_string() != "developer"))
      break;
    opening.push_back(m);
  }
  const Value* tools = globals.find("tools");
  if (opening.empty() && (tools == nullptr || !tools->is_array() || tools->items().empty()))
    return 0;
  opening.push_back(Value::make_object({{"role", Value::make_string("user")},
                                        {"content", Value::make_string("\x01 opening probe")}}));
  std::vector<Member> members;
  for (const Member& m : globals.members())
    if (m.key != "messages") members.push_back(m);
  members.push_back({"messages", Value::make_array(std::move(opening))});
  std::vector<int64_t> probe;
  try {
    probe = frontend.prepare_chat(Value::make_object(std::move(members))).tokens;
  } catch (const std::exception&) {
    return -1;  // the template needs the whole conversation
  }
  const auto shared =
      std::mismatch(prompt.begin(), prompt.end(), probe.begin(), probe.end()).first -
      prompt.begin();
  const auto after =
      std::upper_bound(boundaries.begin(), boundaries.end(), static_cast<int64_t>(shared));
  return after == boundaries.begin() ? 0 : *std::prev(after);
}

}  // namespace dgpp::serve
