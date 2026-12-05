#pragma once
// SentencePiece-style BPE as Hugging Face tokenizers serializes it: the
// tokenizer.json of Amazon Ergo (tokenizer_class ErgoTokenizer). The shape:
//   * normalizer: Replace " " -> "▁" (U+2581), nothing else. No prefix
//     space, no Unicode normalization.
//   * no pre-tokenizer: a stretch of text between added tokens is ONE word
//     of the BPE, however long.
//   * model: BPE with byte_fallback (a character outside the vocabulary
//     becomes its UTF-8 bytes as the tokens <0x00>..<0xFF>), fuse_unk, no
//     continuing or end-of-word affixes, ignore_merges false.
//   * decoder: Sequence[Replace "▁" -> " ", ByteFallback, Fuse].
//   * added tokens: the SentencePiece control and unknown pieces as special
//     tokens matched on the raw text, and its user-defined pieces (runs of
//     newlines and the like) as ordinary tokens matched on the normalized
//     text. Both match leftmost-longest.
// The merge order is tokenizers' Word::merge_all: the lowest rank first and,
// at one rank, the leftmost pair, with a queue entry dropped when the pair
// at its position no longer merges to the same token.
//
// Two encodes. encode() is tokenizers' own: a special token's spelling in the
// text becomes the token. encode_content() is SentencePiece's, which the
// vendor's serving stack uses for message text (tokenizer_config.json
// "sanitize_control_tokens"): text never becomes a special token, so a
// message cannot forge the chat format's control tokens. The user-defined
// pieces match in both.
//
// decode() returns a token's bytes: a byte token is its one byte, so a
// character split over byte tokens comes out whole once the bytes are joined.
//
// The object owns its strings: the parsed document it is built from can go
// once it exists. Threading: built once, then const and thread-safe.
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "loaders/minijson.hpp"

namespace dgpp::text::detail {

class SpmBpe {
 public:
  struct Added {
    int64_t id = 0;
    std::string content;
    bool special = false;     // decode skips it on request, and encode_content never produces it
    bool normalized = false;  // matched on the normalized text
  };

  // Whether the document is this kind of tokenizer (a BPE with byte
  // fallback and no pre-tokenizer). A file that is, and departs from the
  // shape above, is refused by the constructor with the field's name.
  static bool matches(const minijson::Value& root);
  explicit SpmBpe(const minijson::Value& root);

  void encode(std::string_view text, bool match_special, std::vector<int64_t>* out) const;
  std::string decode(int64_t id, bool skip_special) const;

  const std::vector<Added>& added() const { return added_; }
  int64_t vocab_size() const { return static_cast<int64_t>(tokens_.size()); }

 private:
  struct TrieNode {
    int64_t id = -1;
    int32_t child[256];
    TrieNode() {
      for (int32_t& c : child) c = -1;
    }
  };
  struct Trie {
    std::vector<TrieNode> nodes{TrieNode{}};
    void add(std::string_view text, int64_t id);
    // The longest token that starts at text[at]: its id and length, or -1.
    int64_t longest(std::string_view text, size_t at, size_t* len) const;
    bool empty() const { return nodes.size() == 1; }
  };
  struct MergeSlot {
    uint64_t key = ~uint64_t{0};
    uint32_t rank = 0;
    int32_t id = -1;
  };

  const MergeSlot* merge_of(int32_t a, int32_t b) const;
  // A normalized stretch with its added tokens taken out: the BPE's word.
  void encode_word(std::string_view word, std::vector<int64_t>* out) const;
  // A raw stretch with no special token in it.
  void encode_piece(std::string_view piece, std::vector<int64_t>* out) const;

  std::vector<std::string> tokens_;        // by id; vocab_'s keys are views into these
  std::unordered_map<std::string_view, int32_t> vocab_;
  std::vector<std::string> bytes_;         // by id: what decode returns for a base token
  int32_t ascii_[128];                     // a one-byte character's id, -1 outside the vocabulary
  int32_t byte_id_[256];                   // <0x00>..<0xFF>
  std::vector<MergeSlot> merges_;          // open addressing, a power of two
  uint64_t merge_mask_ = 0;
  std::vector<Added> added_;
  std::vector<int32_t> added_at_;          // by id: index into added_, -1 for a base token
  Trie special_;                           // the tokens matched on the raw text
  Trie user_;                              // the tokens matched on the normalized text
};

}  // namespace dgpp::text::detail
