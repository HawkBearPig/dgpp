#include "text/spm_bpe.hpp"

#include <cstdio>
#include <queue>
#include <stdexcept>

namespace dgpp::text::detail {
namespace {

constexpr std::string_view kMeta = "\xE2\x96\x81";  // "▁", U+2581

[[noreturn]] void reject(const std::string& what) { throw std::runtime_error("spm tokenizer: " + what); }

const minijson::Value& need(const minijson::Value& v, std::string_view key) {
  const minijson::Value* p = v.find(key);
  if (!p) reject("missing '" + std::string(key) + "'");
  return *p;
}
bool null_or_absent(const minijson::Value& v, std::string_view key) {
  const minijson::Value* p = v.find(key);
  return !p || p->is_null();
}
bool type_is(const minijson::Value& v, std::string_view type) {
  const minijson::Value* t = v.find("type");
  return t && t->is_string() && t->as_string() == type;
}
// A Replace step with a literal pattern: its two strings.
bool replace_step(const minijson::Value& v, std::string_view from, std::string_view to) {
  if (!v.is_object() || !type_is(v, "Replace")) return false;
  const minijson::Value* pattern = v.find("pattern");
  const minijson::Value* text = pattern ? pattern->find("String") : nullptr;
  const minijson::Value* content = v.find("content");
  return text && text->is_string() && text->as_string() == from && content && content->is_string() &&
         content->as_string() == to;
}

// The length of the UTF-8 character at s[i], 1 for a byte that starts none.
size_t char_len(std::string_view s, size_t i) {
  const auto b = static_cast<unsigned char>(s[i]);
  size_t len = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
  if (i + len > s.size()) return 1;
  for (size_t k = 1; k < len; ++k)
    if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return 1;
  return len;
}

std::string normalized(std::string_view text) {
  std::string out;
  out.reserve(text.size() + text.size() / 4);
  for (const char c : text) {
    if (c == ' ')
      out.append(kMeta);
    else
      out.push_back(c);
  }
  return out;
}

}  // namespace

void SpmBpe::Trie::add(std::string_view text, int64_t id) {
  int32_t node = 0;
  for (const char c : text) {
    const auto b = static_cast<unsigned char>(c);
    if (nodes[static_cast<size_t>(node)].child[b] < 0) {
      nodes[static_cast<size_t>(node)].child[b] = static_cast<int32_t>(nodes.size());
      nodes.emplace_back();
    }
    node = nodes[static_cast<size_t>(node)].child[b];
  }
  nodes[static_cast<size_t>(node)].id = id;
}

int64_t SpmBpe::Trie::longest(std::string_view text, size_t at, size_t* len) const {
  int32_t node = 0;
  int64_t best = -1;
  for (size_t k = at; k < text.size(); ++k) {
    node = nodes[static_cast<size_t>(node)].child[static_cast<unsigned char>(text[k])];
    if (node < 0) break;
    if (nodes[static_cast<size_t>(node)].id >= 0) {
      best = nodes[static_cast<size_t>(node)].id;
      *len = k - at + 1;
    }
  }
  return best;
}

bool SpmBpe::matches(const minijson::Value& root) {
  const minijson::Value* model = root.find("model");
  if (!model || !model->is_object() || !type_is(*model, "BPE")) return false;
  const minijson::Value* fallback = model->find("byte_fallback");
  return fallback && fallback->as_bool(false) && null_or_absent(root, "pre_tokenizer");
}

SpmBpe::SpmBpe(const minijson::Value& root) {
  if (!replace_step(need(root, "normalizer"), " ", kMeta))
    reject("normalizer is not Replace \" \" -> \"\xE2\x96\x81\" (the one implemented beside byte fallback)");
  if (!null_or_absent(root, "pre_tokenizer")) reject("pre_tokenizer is not null");
  if (!null_or_absent(root, "post_processor")) reject("post_processor is not null");
  {
    const minijson::Value& d = need(root, "decoder");
    const minijson::Value* steps = d.find("decoders");
    if (!type_is(d, "Sequence") || !steps || !steps->is_array() || steps->items().size() != 3 ||
        !replace_step(steps->items()[0], kMeta, " ") || !type_is(steps->items()[1], "ByteFallback") ||
        !type_is(steps->items()[2], "Fuse"))
      reject("decoder is not Sequence[Replace \"\xE2\x96\x81\" -> \" \", ByteFallback, Fuse]");
  }
  const minijson::Value& model = need(root, "model");
  if (!null_or_absent(model, "dropout")) reject("model.dropout is not null");
  if (!null_or_absent(model, "continuing_subword_prefix") || !null_or_absent(model, "end_of_word_suffix"))
    reject("model has a continuing or end-of-word affix");
  if (const minijson::Value* im = model.find("ignore_merges"); im && im->as_bool(false))
    reject("model.ignore_merges is true");

  const minijson::Value& vocab = need(model, "vocab");
  if (!vocab.is_object() || vocab.members().empty()) reject("model.vocab is not an object");
  tokens_.assign(vocab.members().size(), std::string{});
  for (const minijson::Member& m : vocab.members()) {
    const int64_t id = m.value.as_int(-1);
    if (id < 0 || id >= static_cast<int64_t>(tokens_.size()) || !tokens_[static_cast<size_t>(id)].empty() ||
        m.key.empty())
      reject("model.vocab is not a dense map of distinct ids");
    tokens_[static_cast<size_t>(id)] = m.key;
  }
  vocab_.reserve(tokens_.size() * 2);
  for (size_t id = 0; id < tokens_.size(); ++id) vocab_.emplace(std::string_view(tokens_[id]), static_cast<int32_t>(id));
  for (int b = 0; b < 256; ++b) {
    char name[8];
    std::snprintf(name, sizeof name, "<0x%02X>", b);
    const auto it = vocab_.find(std::string_view(name));
    if (it == vocab_.end()) reject(std::string("the byte token ") + name + " is missing, so a character could be unknown");
    byte_id_[b] = it->second;
  }
  for (int c = 0; c < 128; ++c) {
    const char ch = static_cast<char>(c);
    const auto it = vocab_.find(std::string_view(&ch, 1));
    ascii_[c] = it == vocab_.end() ? -1 : it->second;
  }
  bytes_.resize(tokens_.size());
  for (size_t id = 0; id < tokens_.size(); ++id) {
    std::string& out = bytes_[id];
    const std::string_view t = tokens_[id];
    for (size_t i = 0; i < t.size();) {
      if (t.compare(i, kMeta.size(), kMeta) == 0) {
        out.push_back(' ');
        i += kMeta.size();
      } else {
        out.push_back(t[i++]);
      }
    }
  }
  for (int b = 0; b < 256; ++b) bytes_[static_cast<size_t>(byte_id_[b])] = std::string(1, static_cast<char>(b));

  // The merges, in rank order: a pair of tokens and the token they make.
  const minijson::Value& merges = need(model, "merges");
  if (!merges.is_array()) reject("model.merges is not an array");
  size_t capacity = 16;
  while (capacity < merges.items().size() * 3) capacity <<= 1;
  merges_.assign(capacity, MergeSlot{});
  merge_mask_ = capacity - 1;
  std::string joined;
  uint32_t rank = 0;
  for (const minijson::Value& m : merges.items()) {
    if (!m.is_array() || m.items().size() != 2 || !m.items()[0].is_string() || !m.items()[1].is_string())
      reject("a merge is not a pair of strings");
    const std::string_view left = m.items()[0].as_string(), right = m.items()[1].as_string();
    joined.assign(left);
    joined.append(right);
    const auto a = vocab_.find(left), b = vocab_.find(right), c = vocab_.find(std::string_view(joined));
    if (a == vocab_.end() || b == vocab_.end() || c == vocab_.end())
      reject("a merge names a token outside the vocabulary: " + std::string(left) + " + " + std::string(right));
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a->second)) << 32) |
                         static_cast<uint32_t>(b->second);
    uint64_t at = (key * 0x9E3779B97F4A7C15ull) >> 20 & merge_mask_;
    while (merges_[at].id >= 0 && merges_[at].key != key) at = (at + 1) & merge_mask_;
    merges_[at] = MergeSlot{key, rank, c->second};  // a pair listed twice keeps its last entry, as the reference's map does
    ++rank;
  }

  // The added tokens.
  added_at_.assign(tokens_.size(), -1);
  if (const minijson::Value* list = root.find("added_tokens"); list && list->is_array()) {
    for (const minijson::Value& a : list->items()) {
      Added t;
      t.id = need(a, "id").as_int(-1);
      t.content = std::string(need(a, "content").as_string());
      t.special = need(a, "special").as_bool(false);
      t.normalized = need(a, "normalized").as_bool(false);
      for (const char* flag : {"single_word", "lstrip", "rstrip"})
        if (const minijson::Value* f = a.find(flag); f && f->as_bool(false))
          reject(std::string("added token '") + t.content + "' sets " + flag);
      if (t.content.empty() || t.id < 0 || t.id >= static_cast<int64_t>(tokens_.size()) ||
          tokens_[static_cast<size_t>(t.id)] != t.content)
        reject("added token '" + t.content + "' is not the vocabulary's token of its id");
      if (t.special && t.normalized) reject("special token '" + t.content + "' is matched on normalized text");
      added_at_[static_cast<size_t>(t.id)] = static_cast<int32_t>(added_.size());
      if (t.normalized)
        user_.add(normalized(t.content), t.id);
      else
        special_.add(t.content, t.id);
      added_.push_back(std::move(t));
    }
  }
}

const SpmBpe::MergeSlot* SpmBpe::merge_of(int32_t a, int32_t b) const {
  const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
  uint64_t at = (key * 0x9E3779B97F4A7C15ull) >> 20 & merge_mask_;
  while (merges_[at].id >= 0) {
    if (merges_[at].key == key) return &merges_[at];
    at = (at + 1) & merge_mask_;
  }
  return nullptr;
}

void SpmBpe::encode_word(std::string_view word, std::vector<int64_t>* out) const {
  if (word.empty()) return;
  struct Symbol {
    int32_t id;
    int32_t prev, next;
    bool live;
  };
  std::vector<Symbol> s;
  s.reserve(word.size());
  for (size_t i = 0; i < word.size();) {
    const size_t len = char_len(word, i);
    int32_t id = -1;
    if (len == 1 && static_cast<unsigned char>(word[i]) < 0x80) {
      id = ascii_[static_cast<unsigned char>(word[i])];
    } else if (len > 1) {
      const auto it = vocab_.find(word.substr(i, len));
      if (it != vocab_.end()) id = it->second;
    }
    if (id >= 0) {
      s.push_back({id, 0, 0, true});
    } else {
      for (size_t k = 0; k < len; ++k) s.push_back({byte_id_[static_cast<unsigned char>(word[i + k])], 0, 0, true});
    }
    i += len;
  }
  const int32_t n = static_cast<int32_t>(s.size());
  for (int32_t i = 0; i < n; ++i) {
    s[static_cast<size_t>(i)].prev = i - 1;
    s[static_cast<size_t>(i)].next = i + 1 < n ? i + 1 : -1;
  }
  struct Entry {
    uint32_t rank;
    int32_t pos;
    int32_t id;
  };
  // The lowest rank first, then the leftmost position.
  const auto later = [](const Entry& a, const Entry& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
  std::priority_queue<Entry, std::vector<Entry>, decltype(later)> queue(later);
  for (int32_t i = 0; i + 1 < n; ++i)
    if (const MergeSlot* m = merge_of(s[static_cast<size_t>(i)].id, s[static_cast<size_t>(i + 1)].id))
      queue.push({m->rank, i, m->id});
  while (!queue.empty()) {
    const Entry top = queue.top();
    queue.pop();
    Symbol& cur = s[static_cast<size_t>(top.pos)];
    if (!cur.live || cur.next < 0) continue;
    Symbol& right = s[static_cast<size_t>(cur.next)];
    // An entry is spent when the pair at its place no longer makes its token.
    const MergeSlot* now = merge_of(cur.id, right.id);
    if (!now || now->id != top.id) continue;
    cur.id = top.id;
    right.live = false;
    cur.next = right.next;
    if (cur.next >= 0) s[static_cast<size_t>(cur.next)].prev = top.pos;
    if (cur.prev >= 0)
      if (const MergeSlot* m = merge_of(s[static_cast<size_t>(cur.prev)].id, cur.id)) queue.push({m->rank, cur.prev, m->id});
    if (cur.next >= 0)
      if (const MergeSlot* m = merge_of(cur.id, s[static_cast<size_t>(cur.next)].id)) queue.push({m->rank, top.pos, m->id});
  }
  for (int32_t i = 0; i >= 0; i = s[static_cast<size_t>(i)].next) out->push_back(s[static_cast<size_t>(i)].id);
}

void SpmBpe::encode_piece(std::string_view piece, std::vector<int64_t>* out) const {
  if (piece.empty()) return;
  const std::string text = normalized(piece);
  const std::string_view view(text);
  if (user_.empty()) {
    encode_word(view, out);
    return;
  }
  size_t start = 0;
  for (size_t i = 0; i < view.size();) {
    size_t len = 0;
    const int64_t id = user_.longest(view, i, &len);
    if (id < 0) {
      ++i;
      continue;
    }
    encode_word(view.substr(start, i - start), out);
    out->push_back(id);
    i += len;
    start = i;
  }
  encode_word(view.substr(start), out);
}

void SpmBpe::encode(std::string_view text, bool match_special, std::vector<int64_t>* out) const {
  if (!match_special || special_.empty()) {
    encode_piece(text, out);
    return;
  }
  size_t start = 0;
  for (size_t i = 0; i < text.size();) {
    size_t len = 0;
    const int64_t id = special_.longest(text, i, &len);
    if (id < 0) {
      ++i;
      continue;
    }
    encode_piece(text.substr(start, i - start), out);
    out->push_back(id);
    i += len;
    start = i;
  }
  encode_piece(text.substr(start), out);
}

std::string SpmBpe::decode(int64_t id, bool skip_special) const {
  if (id < 0 || id >= static_cast<int64_t>(tokens_.size()))
    throw std::runtime_error("decode: id outside the vocab: " + std::to_string(id));
  // The decoder's Replace runs over every token, an added one included: a
  // user-defined run of "â" is a run of spaces.
  const int32_t a = added_at_[static_cast<size_t>(id)];
  if (a >= 0 && skip_special && added_[static_cast<size_t>(a)].special) return {};
  return bytes_[static_cast<size_t>(id)];
}

}  // namespace dgpp::text::detail
