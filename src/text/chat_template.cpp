// Chat-template interpreter. See the header for the
// design contract. This file: lexer (transformers' trim_blocks /
// lstrip_blocks semantics), recursive-descent parsers for the supported
// statement/expression subset, the Value model's operations, and the
// tree-walking renderer. Everything outside the subset refuses by name.
#include "text/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace dgpp::text {

// ---------------------------------------------------------------------------
// AST — at glm scope: the header forward-declares MacroDef (Value's
// shared member), and MacroDef/Stmt reference Expr, so all three live
// together here where the parsers, the Value operations, and the
// renderer below see one set of types.
// ---------------------------------------------------------------------------

struct Expr;
struct MacroDef;
struct Stmt;
using ExprPtr = std::unique_ptr<Expr>;
using StmtPtr = std::unique_ptr<Stmt>;

// One node shape for every expression: a tagged union with the fields the
// tags use. Small, allocation-light, and enough for a subset this size.
struct Expr {
  enum class Tag {
    Const,     // value
    ListLit,   // kids[] as elements
    DictLit,   // kids[] as key, value, key, value, ...
    Name,      // name
    Getattr,   // kids[0].name
    Getitem,   // kids[0][kids[1]]
    Call,      // kids[0](args, kwargs)
    Filter,    // kids[0]|name(args, kwargs)
    Ternary,   // kids[0] ? kids[1] : kids[2]
    Binary,    // kids[0] op kids[1]       op: '+' '-' '~'
    Compare,   // kids[0] op kids[1]       op: ==,!=,<,<=,>,>=
    And,       // kids[0] and kids[1]  (returns operands, Python-style)
    Or,        // kids[0] or kids[1]
    Not,       // not kids[0]
    Test,      // kids[0] is [not] name
    In,        // kids[0] [not] in kids[1]
    Slice,     // kids[0][kids[1]:kids[2]:kids[3]] (absent parts are null)
  };
  Tag tag;
  Value value;       // Const
  std::string name;  // Name/Getattr/Filter/Compare/Test
  std::vector<ExprPtr> kids;  // operand slots (see the tags above)
  std::vector<std::pair<std::string, ExprPtr>> kwargs;
  bool inverted = false;  // Test ("is not") / In ("not in")
};

struct MacroDef {
  std::string name;
  std::vector<std::string> params;
  std::vector<ExprPtr> defaults;  // aligned with params; null = required
  std::vector<StmtPtr> body;  // owned here so the in-scope Value shares it
  std::vector<std::string> hoisted;  // the body's scope (resolve_scopes)
};

using Frame = std::unordered_map<std::string, Value>;

struct Stmt {
  enum class Tag { Text, Output, Set, If, For, Macro, Break, Generation };
  Tag tag;
  size_t line = 1;
  std::string text;               // Text
  ExprPtr expr;                   // Output/Set value; If+elif cond; For iter
  std::string target;             // Set target name
  std::string target_attr;        // Set target attribute ({% set ns.a = %})
  std::vector<std::string> names;  // For loop variables (1 or 2)
  ExprPtr filter;                 // For: the trailing `if <cond>` inline filter
  std::shared_ptr<MacroDef> macro;      // Macro definition
  std::vector<StmtPtr> body;            // If-then / For / Macro / Generation body
  // For / block Set / Generation: the names the body's scope owns from its
  // first statement, undefined until it assigns them (resolve_scopes).
  std::vector<std::string> hoisted;
  std::vector<std::pair<ExprPtr, std::vector<StmtPtr>>> elifs;
  std::vector<StmtPtr> else_body;
};

namespace {

// The house FNV-1a-64 (glm_loader.cpp / glm_tokenizer.cpp) — not the FNV
// standard basis; the golden corpus keys are defined by it.
uint64_t fnv1a64(const char* data, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<unsigned char>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

[[noreturn]] void fail(size_t line, const std::string& what) {
  throw std::runtime_error("chat-template: line " + std::to_string(line) +
                           ": " + what);
}

// Structural safeguards, not an all-allocation budget or CPU deadline.
constexpr size_t kSourceBytes = 1024 * 1024;
constexpr size_t kExpressionTokens = 512;
constexpr size_t kParseDepth = 64;
constexpr size_t kRenderDepth = 256;
constexpr size_t kRenderSteps = 10000000;
constexpr size_t kStringBytes = 16 * 1024 * 1024;
constexpr size_t kEmittedBytes = 64 * 1024 * 1024;
constexpr size_t kRangeElements = 262144;

struct DepthGuard {
  size_t& depth;
  DepthGuard(size_t& d, size_t limit, size_t line, const char* reason) : depth(d) {
    if (depth == limit) fail(line, reason);
    ++depth;
  }
  ~DepthGuard() { --depth; }
  DepthGuard(const DepthGuard&) = delete;
  DepthGuard& operator=(const DepthGuard&) = delete;
};

bool checked_add(int64_t a, int64_t b, int64_t* result) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b))
    return false;
  *result = a + b;
  return true;
}

bool checked_subtract(int64_t a, int64_t b, int64_t* result) {
  if ((b > 0 && a < std::numeric_limits<int64_t>::min() + b) ||
      (b < 0 && a > std::numeric_limits<int64_t>::max() + b))
    return false;
  *result = a - b;
  return true;
}

size_t utf8_length(std::string_view s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    ++n;
  }
  return n;
}

// Python repr(float) (str and json.dumps print the same): the shortest
// round-trip digits, in positional notation with a mandatory fraction while
// the decimal exponent lies in [-4, 16) ("1.0", "0.5", "100000.0", "0.0001",
// "1000000000000000.0") and in exponent notation outside it ("1e+16",
// "1e-05", "1.5e+30"). The choice is Python's — by the exponent, not by
// which spelling is shorter (std::to_chars alone prints 100000.0 as
// "1e+05" and 0.0001 as "1e-04"; fixed 2026-10-01).
std::string format_double(double d) {
  char buf[64];
  if (!std::isfinite(d)) {
    const auto res = std::to_chars(buf, buf + sizeof(buf), d);
    return std::string(buf, res.ptr - buf);
  }
  // The shortest digits as D[.DDD]e±XX.
  const auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
  const std::string sci(buf, res.ptr - buf);
  const size_t e = sci.find('e');
  const int exponent = std::atoi(sci.c_str() + e + 1);
  if (exponent < -4 || exponent >= 16) return sci;
  const bool negative = sci[0] == '-';
  std::string digits;
  for (size_t i = negative ? 1 : 0; i < e; ++i)
    if (sci[i] != '.') digits.push_back(sci[i]);
  std::string out = negative ? "-" : "";
  if (exponent < 0) {
    out += "0.";
    out.append(static_cast<size_t>(-exponent - 1), '0');
    out += digits;
    return out;
  }
  const size_t whole = static_cast<size_t>(exponent) + 1;
  if (digits.size() <= whole) {
    out += digits;
    out.append(whole - digits.size(), '0');
    out += ".0";
  } else {
    out.append(digits, 0, whole);
    out.push_back('.');
    out.append(digits, whole, std::string::npos);
  }
  return out;
}

bool is_all_digits(std::string_view s) {
  if (s.empty()) return false;
  for (const char c : s)
    if (c < '0' || c > '9') return false;
  return true;
}

// ---------------------------------------------------------------------------
// Lexer: text / {{ output }} / {% block %} / {# comment #} with the
// transformers whitespace semantics (trim_blocks, lstrip_blocks, and the
// explicit '-' markers).
// ---------------------------------------------------------------------------

struct Tok {
  enum class Kind { Text, Output, Block };
  Kind kind;
  std::string body;
  size_t line;
};

// Scans for the tag's closing delimiter, skipping quoted string bodies so
// "{{ '}' }}" and friends cannot terminate early.
size_t find_tag_end(std::string_view src, size_t from, char close1,
                    size_t line) {
  char quote = 0;
  for (size_t k = from; k + 1 < src.size(); ++k) {
    const char c = src[k];
    if (quote) {
      if (c == '\\' && k + 1 < src.size())
        ++k;
      else if (c == quote)
        quote = 0;
    } else if (c == '\'' || c == '"') {
      quote = c;
    } else if (c == close1 && src[k + 1] == '}') {
      return k;
    }
  }
  fail(line, "unterminated tag");
}

std::vector<Tok> lex(std::string_view src) {
  std::vector<Tok> out;
  size_t i = 0, line = 1;
  std::string text;
  auto flush_text = [&]() {
    if (!text.empty()) {
      out.push_back({Tok::Kind::Text, std::move(text), line});
      text.clear();
    }
  };
  while (i < src.size()) {
    const bool is_out = src.compare(i, 2, "{{") == 0;
    const bool is_block = !is_out && src.compare(i, 2, "{%") == 0;
    const bool is_comment = !is_out && !is_block && src.compare(i, 2, "{#") == 0;
    if (!is_out && !is_block && !is_comment) {
      if (src[i] == '\n') ++line;
      text.push_back(src[i++]);
      continue;
    }
    const bool ltrim = i + 2 < src.size() && src[i + 2] == '-';
    if (ltrim) {
      // The explicit marker strips ALL whitespace (spaces, tabs,
      // newlines) before the tag.
      const size_t last_ws = text.find_last_not_of(" \t\r\n");
      if (last_ws == std::string::npos)
        text.clear();
      else
        text.resize(last_ws + 1);
    } else if (is_block || is_comment) {
      // lstrip_blocks: strip the spaces/tabs between the last newline and
      // the tag (the newline itself stays — that one belongs to
      // trim_blocks).
      const size_t last_nl = text.find_last_of('\n');
      const size_t tail = last_nl == std::string::npos ? 0 : last_nl + 1;
      bool only_ws = true;
      for (size_t k = tail; k < text.size(); ++k)
        if (text[k] != ' ' && text[k] != '\t') {
          only_ws = false;
          break;
        }
      if (only_ws) text.resize(tail);
    }
    flush_text();

    const size_t body_start = i + 2 + (ltrim ? 1 : 0);
    // A comment body runs to the first `#}`: unlike an expression, it can
    // hold an apostrophe ("processor's") that must not open a quoted
    // string, so it is scanned literally rather than through find_tag_end.
    const char close1 = is_out ? '}' : (is_comment ? '#' : '%');
    size_t body_end;
    if (is_comment) {
      body_end = src.find("#}", body_start);
      if (body_end == std::string::npos) fail(line, "unterminated tag");
    } else {
      body_end = find_tag_end(src, body_start, close1, line);
    }
    // A trailing '-' right before the closing delimiter is the trim
    // marker, not part of the expression.
    const bool rtrim = body_end > body_start && src[body_end - 1] == '-';
    const size_t body_len =
        rtrim ? body_end - 1 - body_start : body_end - body_start;
    const std::string body(src.substr(body_start, body_len));
    if (!is_comment)
      out.push_back(
          {is_out ? Tok::Kind::Output : Tok::Kind::Block, body, line});
    // Whitespace after the tag: the explicit marker strips everything;
    // trim_blocks (block tags) strips exactly one newline; output tags
    // trim only with the marker.
    for (size_t k = i; k < body_end; ++k)
      if (src[k] == '\n') ++line;
    i = body_end + 2;
    if (rtrim) {
      while (i < src.size() && (src[i] == ' ' || src[i] == '\t' ||
                               src[i] == '\r' || src[i] == '\n')) {
        if (src[i] == '\n') ++line;
        ++i;
      }
    } else if (is_block) {
      if (i + 1 < src.size() && src[i] == '\r' && src[i + 1] == '\n') {
        i += 2;
        ++line;
      } else if (i < src.size() && src[i] == '\n') {
        ++i;
        ++line;
      }
    }
  }
  flush_text();
  return out;
}

// ---------------------------------------------------------------------------
// Expression parsing
// ---------------------------------------------------------------------------

struct ETok {
  enum class T { Ident, Int, Str, Sym, End, Float } t;
  std::string s;
  int64_t i = 0;
  double d = 0.0;
};

std::vector<ETok> lex_expr(std::string_view s, size_t line) {
  std::vector<ETok> out;
  size_t i = 0;
  while (i < s.size()) {
    const char c = s[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      ++i;
      continue;
    }
    // Bound left-associated ASTs before construction as well as recursive
    // syntax: parse-depth guards alone do not bound AST destruction depth.
    if (out.size() == kExpressionTokens) fail(line, "resource limit: expression tokens");
    if (c == '\'' || c == '"') {
      std::string str;
      ++i;
      while (i < s.size() && s[i] != c) {
        if (s[i] == '\\' && i + 1 < s.size()) {
          const char e = s[i + 1];
          auto hex_run = [&](size_t at, size_t n, uint32_t* v) {
            if (at + n > s.size()) return false;
            uint32_t acc = 0;
            for (size_t k = 0; k < n; ++k) {
              const char h = s[at + k];
              const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
              if (d < 0) return false;
              acc = acc * 16 + static_cast<uint32_t>(d);
            }
            *v = acc;
            return true;
          };
          auto push_utf8 = [&](uint32_t cp) {
            if (cp < 0x80) str.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
              str.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              str.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              str.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              str.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              str.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
          };
          uint32_t code = 0;
          switch (e) {
            case 'n': str.push_back('\n'); break;
            case 't': str.push_back('\t'); break;
            case 'r': str.push_back('\r'); break;
            case 'b': str.push_back('\b'); break;
            case 'f': str.push_back('\f'); break;
            // Python's \xHH (one byte / codepoint < 0x100) and \uHHHH
            // escapes (the Flint template's "\x00"), as UTF-8.
            case 'x':
              if (!hex_run(i + 2, 2, &code)) fail(line, "string: \\x needs two hex digits");
              push_utf8(code);
              i += 2;
              break;
            case 'u':
              if (!hex_run(i + 2, 4, &code)) fail(line, "string: \\u needs four hex digits");
              push_utf8(code);
              i += 4;
              break;
            default: str.push_back(e);
          }
          i += 2;
        } else {
          str.push_back(s[i++]);
        }
      }
      if (i >= s.size()) fail(line, "unterminated string literal");
      ++i;
      out.push_back({ETok::T::Str, std::move(str), 0});
      continue;
    }
    if ((c >= '0' && c <= '9') ||
        (c == '-' && i + 1 < s.size() && s[i + 1] >= '0' &&
         s[i + 1] <= '9' && out.empty())) {
      // Negative literals only in prefix position; a bare '-'/'+'
      // between operands is a binary operator handled at parse level.
      const size_t start = c == '-' ? i + 1 : i;
      int64_t v = 0;
      const auto res = std::from_chars(s.data() + start, s.data() + s.size(), v);
      if (res.ec != std::errc()) fail(line, "bad number literal");
      // A float literal is digits, a point and digits (Jinja's rule: `1.`
      // and `.5` are not literals, and `foo.0` stays an attribute).
      const size_t after = static_cast<size_t>(res.ptr - s.data());
      if (after + 1 < s.size() && s[after] == '.' && s[after + 1] >= '0' && s[after + 1] <= '9') {
        double d = 0.0;
        const auto fres = std::from_chars(s.data() + start, s.data() + s.size(), d);
        if (fres.ec != std::errc()) fail(line, "bad number literal");
        i = fres.ptr - s.data();
        ETok tok{ETok::T::Float, "", 0};
        tok.d = c == '-' ? -d : d;
        out.push_back(std::move(tok));
        continue;
      }
      if (c == '-') v = -v;
      i = res.ptr - s.data();
      out.push_back({ETok::T::Int, "", v});
      continue;
    }
    const bool two_char =
        (c == '=' || c == '!' || c == '<' || c == '>') && i + 1 < s.size() &&
        s[i + 1] == '=';
    if (two_char) {
      out.push_back(ETok{ETok::T::Sym, std::string(s.substr(i, 2)), 0});
      i += 2;
      continue;
    }
    if (std::strchr("()[]{},.+-~|<>=:", c)) {
      out.push_back({ETok::T::Sym, std::string(1, c), 0});
      ++i;
      continue;
    }
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
      size_t j = i + 1;
      while (j < s.size() && ((s[j] >= 'a' && s[j] <= 'z') ||
                              (s[j] >= 'A' && s[j] <= 'Z') ||
                              (s[j] >= '0' && s[j] <= '9') || s[j] == '_'))
        ++j;
      out.push_back({ETok::T::Ident, std::string(s.substr(i, j - i)), 0});
      i = j;
      continue;
    }
    fail(line, std::string("unexpected character '") + c + "' in expression");
  }
  out.push_back({ETok::T::End, "", 0});
  return out;
}

class ExprParser {
 public:
  ExprParser(std::string_view src, size_t line)
      : toks_(lex_expr(src, line)), line_(line) {}

  ExprPtr parse() {
    ExprPtr e = ternary();
    expect_end();
    return e;
  }

 private:
  const ETok& peek() const { return toks_[pos_]; }
  bool accept_sym(const char* s) {
    if (peek().t == ETok::T::Sym && peek().s == s) {
      ++pos_;
      return true;
    }
    return false;
  }
  bool accept_kw(const char* s) {
    if (peek().t == ETok::T::Ident && peek().s == s) {
      ++pos_;
      return true;
    }
    return false;
  }
  void expect_sym(const char* s, const char* what) {
    if (!accept_sym(s))
      fail(line_, std::string(what) + ": expected '" + s + "'");
  }
  void expect_end() {
    if (peek().t != ETok::T::End) fail(line_, "trailing tokens in expression");
  }

  static ExprPtr make(Expr::Tag t) {
    auto e = std::make_unique<Expr>();
    e->tag = t;
    return e;
  }

  ExprPtr ternary() {
    DepthGuard guard(depth_, kParseDepth, line_, "resource limit: parse depth");
    ExprPtr a = or_();
    if (accept_kw("if")) {
      ExprPtr cond = or_();
      if (!accept_kw("else")) fail(line_, "ternary: expected 'else'");
      ExprPtr b = ternary();
      ExprPtr e = make(Expr::Tag::Ternary);
      e->kids.push_back(std::move(cond));
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      return e;
    }
    return a;
  }

  ExprPtr or_() {
    ExprPtr a = and_();
    while (accept_kw("or")) {
      ExprPtr b = and_();
      ExprPtr e = make(Expr::Tag::Or);
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      a = std::move(e);
    }
    return a;
  }

  ExprPtr and_() {
    ExprPtr a = not_();
    while (accept_kw("and")) {
      ExprPtr b = not_();
      ExprPtr e = make(Expr::Tag::And);
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      a = std::move(e);
    }
    return a;
  }

  ExprPtr not_() {
    DepthGuard guard(depth_, kParseDepth, line_, "resource limit: parse depth");
    if (accept_kw("not")) {
      ExprPtr e = make(Expr::Tag::Not);
      e->kids.push_back(not_());
      return e;
    }
    return compare();
  }

  ExprPtr compare() {
    ExprPtr a = concat();
    const ETok& t = peek();
    if (t.t == ETok::T::Sym && (t.s == "==" || t.s == "!=" || t.s == "<" ||
                                 t.s == "<=" || t.s == ">" || t.s == ">=")) {
      const std::string op = t.s;
      ++pos_;
      ExprPtr b = concat();
      ExprPtr e = make(Expr::Tag::Compare);
      e->name = op;
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      return e;
    }
    if (accept_kw("is")) {
      const bool inv = accept_kw("not");
      if (peek().t != ETok::T::Ident) fail(line_, "'is' needs a test name");
      static const char* kTests[] = {"defined",  "undefined", "none", "string", "mapping",
                                     "iterable", "sequence",  "true", "false",  "boolean", "integer"};
      ExprPtr e = make(Expr::Tag::Test);
      e->name = peek().s;
      e->inverted = inv;
      ++pos_;
      e->kids.push_back(std::move(a));
      // Identity with either boolean singleton is the corresponding
      // strict boolean test, including for undefined namespace members.
      if (e->name == "sameas") {
        if (accept_kw("false")) e->name = "false";
        else if (accept_kw("true")) e->name = "true";
        else fail(line_, "sameas requires a boolean literal");
      }
      bool known = false;
      for (const char* k : kTests)
        if (e->name == k) known = true;
      if (!known) fail(line_, "unsupported test 'is " + e->name + "'");
      return e;
    }
    const size_t save = pos_;
    if (accept_kw("in")) {
      ExprPtr e = make(Expr::Tag::In);
      e->kids.push_back(std::move(a));
      e->kids.push_back(concat());
      return e;
    }
    if (accept_kw("not") && accept_kw("in")) {
      ExprPtr e = make(Expr::Tag::In);
      e->inverted = true;
      e->kids.push_back(std::move(a));
      e->kids.push_back(concat());
      return e;
    }
    pos_ = save;
    return a;
  }

  ExprPtr concat() {
    ExprPtr a = add();
    while (accept_sym("~")) {
      ExprPtr b = add();
      ExprPtr e = make(Expr::Tag::Binary);
      e->name = "~";
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      a = std::move(e);
    }
    return a;
  }

  ExprPtr add() {
    ExprPtr a = filter_chain();
    while (peek().t == ETok::T::Sym && (peek().s == "+" || peek().s == "-")) {
      const std::string op = peek().s;
      ++pos_;
      ExprPtr b = filter_chain();
      ExprPtr e = make(Expr::Tag::Binary);
      e->name = op;
      e->kids.push_back(std::move(a));
      e->kids.push_back(std::move(b));
      a = std::move(e);
    }
    return a;
  }

  ExprPtr filter_chain() {
    ExprPtr a = unary();
    while (accept_sym("|")) {
      if (peek().t != ETok::T::Ident) fail(line_, "expected filter name after '|'");
      ExprPtr e = make(Expr::Tag::Filter);
      e->name = peek().s;
      ++pos_;
      if (accept_sym("(")) parse_call_args(&e->kwargs, &e->kids);
      e->kids.insert(e->kids.begin(), std::move(a));  // kids[0] = filtered value
      if (e->name != "capitalize" && e->name != "lower" && e->name != "join" && e->name != "tojson" &&
          e->name != "replace" && e->name != "length" && e->name != "trim" &&
          e->name != "default" && e->name != "string" && e->name != "safe" &&
          e->name != "items" && e->name != "float" && e->name != "dictsort" &&
          e->name != "unique" && e->name != "list" && e->name != "sort" && e->name != "map")
        fail(line_, "unsupported filter '" + e->name + "'");
      a = std::move(e);
    }
    return a;
  }

  ExprPtr unary() {
    if (accept_sym("-")) {
      if (peek().t != ETok::T::Int && peek().t != ETok::T::Float)
        fail(line_, "unary '-' is only supported on number literals");
      ExprPtr e = make(Expr::Tag::Const);
      e->value = peek().t == ETok::T::Int ? Value::integer(-peek().i) : Value::number(-peek().d);
      ++pos_;
      return e;
    }
    return postfix();
  }

  ExprPtr postfix() {
    ExprPtr a = primary();
    for (;;) {
      if (accept_sym(".")) {
        // An attribute is an identifier or a digits-only token (foo.0 —
        // Jinja compiles digit attributes as indexes).
        if (peek().t != ETok::T::Ident && peek().t != ETok::T::Int)
          fail(line_, "expected attribute name after '.'");
        const std::string attr = peek().t == ETok::T::Ident
                                     ? peek().s
                                     : std::to_string(peek().i);
        ++pos_;
        ExprPtr e = make(Expr::Tag::Getattr);
        e->name = attr;
        e->kids.push_back(std::move(a));
        a = std::move(e);
      } else if (accept_sym("[")) {
        // A subscript, or a slice [start:stop:step] with any part absent
        // (the template's messages[::-1]).
        ExprPtr start, stop, step;
        bool slice = false;
        if (!(peek().t == ETok::T::Sym && peek().s == ":")) start = ternary();
        if (accept_sym(":")) {
          slice = true;
          if (!(peek().t == ETok::T::Sym && (peek().s == ":" || peek().s == "]")))
            stop = ternary();
          if (accept_sym(":")) {
            if (!(peek().t == ETok::T::Sym && peek().s == "]")) step = ternary();
          }
        }
        expect_sym("]", "subscript");
        if (slice) {
          ExprPtr e = make(Expr::Tag::Slice);
          e->kids.push_back(std::move(a));
          e->kids.push_back(std::move(start));
          e->kids.push_back(std::move(stop));
          e->kids.push_back(std::move(step));
          a = std::move(e);
        } else {
          ExprPtr e = make(Expr::Tag::Getitem);
          e->kids.push_back(std::move(a));
          e->kids.push_back(std::move(start));
          a = std::move(e);
        }
      } else if (accept_sym("(")) {
        ExprPtr e = make(Expr::Tag::Call);
        parse_call_args(&e->kwargs, &e->kids);
        e->kids.insert(e->kids.begin(), std::move(a));  // kids[0] = callee
        a = std::move(e);
      } else {
        break;
      }
    }
    return a;
  }

  ExprPtr primary() {
    const ETok& t = peek();
    if (t.t == ETok::T::Str) {
      ExprPtr e = make(Expr::Tag::Const);
      e->value = Value::string_value(t.s);
      ++pos_;
      return e;
    }
    if (t.t == ETok::T::Int) {
      ExprPtr e = make(Expr::Tag::Const);
      e->value = Value::integer(t.i);
      ++pos_;
      return e;
    }
    if (t.t == ETok::T::Float) {
      ExprPtr e = make(Expr::Tag::Const);
      e->value = Value::number(t.d);
      ++pos_;
      return e;
    }
    if (t.t == ETok::T::Ident) {
      if (t.s == "true" || t.s == "True") {
        ++pos_;
        return const_bool(true);
      }
      if (t.s == "false" || t.s == "False") {
        ++pos_;
        return const_bool(false);
      }
      if (t.s == "none" || t.s == "None") {
        ++pos_;
        ExprPtr e = make(Expr::Tag::Const);
        e->value = Value::null_value();
        return e;
      }
      ExprPtr e = make(Expr::Tag::Name);
      e->name = t.s;
      ++pos_;
      return e;
    }
    if (accept_sym("[")) {
      // List literal ('[a, b]' — the `in [...]` membership tests).
      ExprPtr e = make(Expr::Tag::ListLit);
      if (!accept_sym("]")) {
        for (;;) {
          e->kids.push_back(ternary());
          if (accept_sym(",")) continue;
          expect_sym("]", "list literal");
          break;
        }
      }
      return e;
    }
    if (accept_sym("{")) {
      // A dict literal ('{"k": v, ...}', a trailing comma allowed).
      ExprPtr e = make(Expr::Tag::DictLit);
      while (!accept_sym("}")) {
        e->kids.push_back(ternary());
        expect_sym(":", "dict literal");
        e->kids.push_back(ternary());
        if (accept_sym(",")) continue;
        expect_sym("}", "dict literal");
        break;
      }
      return e;
    }
    if (accept_sym("(")) {
      // A parenthesized expression, or a tuple literal ('(a, b)' — the
      // template's `not in ('xhigh', 'medium', 'low')`).
      ExprPtr e = ternary();
      if (accept_sym(",")) {
        ExprPtr t = make(Expr::Tag::ListLit);
        t->kids.push_back(std::move(e));
        while (!(peek().t == ETok::T::Sym && peek().s == ")")) {
          t->kids.push_back(ternary());
          if (!accept_sym(",")) break;
        }
        expect_sym(")", "tuple literal");
        return t;
      }
      expect_sym(")", "parenthesized expression");
      return e;
    }
    fail(line_, "expected an expression");
  }

  static ExprPtr const_bool(bool b) {
    ExprPtr e = make(Expr::Tag::Const);
    e->value = Value::boolean(b);
    return e;
  }

  // Parses "arg, ..., name=arg, ...)" — the caller consumed '('. Positional
  // args land in `args`, named ones in `kwargs` (only tojson uses kwargs).
  void parse_call_args(std::vector<std::pair<std::string, ExprPtr>>* kwargs,
                       std::vector<ExprPtr>* args) {
    if (accept_sym(")")) return;
    for (;;) {
      const size_t save = pos_;
      if (peek().t == ETok::T::Ident) {
        const std::string nm = peek().s;
        ++pos_;
        if (accept_sym("=")) {
          kwargs->emplace_back(nm, ternary());
          if (accept_sym(",")) continue;
          expect_sym(")", "call arguments");
          return;
        }
        pos_ = save;  // a positional expression starting with a name
      }
      args->push_back(ternary());
      if (accept_sym(",")) continue;
      expect_sym(")", "call arguments");
      return;
    }
  }

  std::vector<ETok> toks_;
  size_t pos_ = 0;
  size_t line_;
  size_t depth_ = 0;
};

// ---------------------------------------------------------------------------
// Statement parsing
// ---------------------------------------------------------------------------

class StmtParser {
 public:
  explicit StmtParser(const std::vector<Tok>& toks) : toks_(toks) {}

  // Parses statements until one of the `terminators` (empty list = to the
  // end). The terminator's keyword is reported through `ended`.
  std::vector<StmtPtr> parse_statements(const char* const* terminators,
                                        size_t n_term, std::string* ended) {
    DepthGuard guard(depth_, kParseDepth, last_line_, "resource limit: parse depth");
    std::vector<StmtPtr> out;
    for (;;) {
      if (pos_ >= toks_.size()) {
        if (n_term == 0) return out;
        fail(last_line_,
              "unexpected end of template (missing '" +
                  std::string(terminators[0]) + "')");
      }
      const Tok& t = toks_[pos_];
      if (t.kind == Tok::Kind::Text) {
        auto s = std::make_unique<Stmt>();
        s->tag = Stmt::Tag::Text;
        s->line = t.line;
        s->text = t.body;
        out.push_back(std::move(s));
        ++pos_;
        continue;
      }
      if (t.kind == Tok::Kind::Output) {
        auto s = std::make_unique<Stmt>();
        s->tag = Stmt::Tag::Output;
        s->line = t.line;
        s->expr = ExprParser(t.body, t.line).parse();
        out.push_back(std::move(s));
        ++pos_;
        continue;
      }
      last_line_ = t.line;
      // Normalize: strip the leading whitespace (the lexer keeps the
      // space that follows a '-%' or '{%' opener) so the keyword
      // dispatch sees '{%- set' and '{% set' identically.
      std::string body = t.body;
      const size_t body_b = body.find_first_not_of(" \t");
      if (body_b == std::string::npos) fail(t.line, "empty block tag");
      body = body.substr(body_b);
      const size_t sp = body.find_first_of(" \t");
      const std::string kw =
          sp == std::string::npos ? body : body.substr(0, sp);
      for (size_t k = 0; k < n_term; ++k) {
        if (kw == terminators[k]) {
          *ended = kw;
          ++pos_;
          return out;
        }
      }
      const std::string rest =
          sp == std::string::npos ? std::string() : body.substr(sp + 1);
      if (kw == "set") {
        // {% set name %} ... {% endset %}: the body's render is the value
        // (the Flint template's tool preamble); {% set name = expr %}
        // otherwise.
        const size_t rb = rest.find_first_not_of(" \t");
        const std::string target = rb == std::string::npos ? std::string() : rest.substr(rb, rest.find_last_not_of(" \t") - rb + 1);
        if (!target.empty() && target.find('=') == std::string::npos) {
          if (target.find_first_of(" \t.,") != std::string::npos) fail(t.line, "set: block set target must be one name");
          auto s = std::make_unique<Stmt>();
          s->tag = Stmt::Tag::Set;
          s->line = t.line;
          s->target = target;
          ++pos_;
          static const char* kSetTerm[] = {"endset"};
          std::string ended;
          s->body = parse_statements(kSetTerm, 1, &ended);
          out.push_back(std::move(s));
        } else {
          out.push_back(parse_set(rest, t.line));
        }
      } else if (kw == "if") {
        out.push_back(parse_if(t.line, rest));
      } else if (kw == "for") {
        out.push_back(parse_for(t.line, rest));
      } else if (kw == "macro") {
        out.push_back(parse_macro(t.line, rest));
      } else if (kw == "break") {
        auto s = std::make_unique<Stmt>();
        s->tag = Stmt::Tag::Break;
        s->line = t.line;
        out.push_back(std::move(s));
        ++pos_;
      } else if (kw == "generation") {
        // {% generation %} ... {% endgeneration %}: transformers' marker
        // for the span an assistant turn generates (its assistant-token
        // mask). A render takes the body as written. The reference parses
        // it as a call block, so the body reads the enclosing scope, its
        // own assignments end with it, and a break may not leave it.
        if (rest.find_first_not_of(" \t") != std::string::npos)
          fail(t.line, "generation: the tag takes no arguments");
        auto s = std::make_unique<Stmt>();
        s->tag = Stmt::Tag::Generation;
        s->line = t.line;
        ++pos_;
        static const char* kGenerationTerm[] = {"endgeneration"};
        std::string ended;
        s->body = parse_statements(kGenerationTerm, 1, &ended);
        if (breaks_out(s->body)) fail(t.line, "generation: 'break' outside loop");
        out.push_back(std::move(s));
      } else {
        fail(t.line, "unsupported statement '" + kw + "'");
      }
    }
  }

 private:
  static ExprPtr parse_expr_str(std::string_view src, size_t line) {
    return ExprParser(src, line).parse();
  }

  // Whether a break in these statements would leave them: one outside any
  // loop of theirs. A nested generation block was checked when it closed.
  static bool breaks_out(const std::vector<StmtPtr>& stmts) {
    for (const StmtPtr& s : stmts) {
      if (s->tag == Stmt::Tag::Break) return true;
      if (s->tag == Stmt::Tag::Set && breaks_out(s->body)) return true;
      if (s->tag != Stmt::Tag::If) continue;
      if (breaks_out(s->body) || breaks_out(s->else_body)) return true;
      for (const auto& [cond, branch] : s->elifs)
        if (breaks_out(branch)) return true;
    }
    return false;
  }

  StmtPtr parse_set(std::string rest, size_t line) {
    auto s = std::make_unique<Stmt>();
    s->tag = Stmt::Tag::Set;
    s->line = line;
    const size_t b = rest.find_first_not_of(" \t");
    if (b == std::string::npos) fail(line, "set: missing target");
    const size_t e = rest.find_last_not_of(" \t");
    rest = rest.substr(b, e - b + 1);
    const size_t eq = rest.find('=');
    if (eq == std::string::npos || (eq + 1 < rest.size() && rest[eq + 1] == '='))
      fail(line, "set: expected '=' after target");
    std::string target = rest.substr(0, eq);
    if (target.find(',') != std::string::npos)
      fail(line, "set: tuple targets are not supported");
    const size_t tb = target.find_first_not_of(" \t");
    const size_t te = target.find_last_not_of(" \t");
    target = target.substr(tb, te - tb + 1);
    const size_t dot = target.find('.');
    if (dot != std::string::npos) {
      s->target = target.substr(0, dot);
      s->target_attr = target.substr(dot + 1);
    } else {
      s->target = target;
    }
    s->expr = parse_expr_str(rest.substr(eq + 1), line);
    ++pos_;  // past the set tag (parsed from its text above)
    return s;
  }

  StmtPtr parse_if(size_t line, const std::string& rest) {
    auto s = std::make_unique<Stmt>();
    s->tag = Stmt::Tag::If;
    s->line = line;
    s->expr = parse_expr_str(rest, line);
    ++pos_;
    static const char* kBranchTerm[] = {"elif", "else", "endif"};
    std::string ended;
    s->body = parse_statements(kBranchTerm, 3, &ended);
    while (ended == "elif") {
      const Tok& et = toks_[pos_ - 1];  // the elif tag just consumed
      // Strip the leading whitespace and the 'elif' keyword itself.
      const size_t b = et.body.find_first_not_of(" \t");
      const size_t sp = et.body.find_first_of(" \t", b);
      const std::string cond_src = et.body.substr(
          sp == std::string::npos ? et.body.size() : sp + 1);
      auto cond = parse_expr_str(cond_src, et.line);
      std::vector<StmtPtr> branch = parse_statements(kBranchTerm, 3, &ended);
      s->elifs.emplace_back(std::move(cond), std::move(branch));
    }
    if (ended == "else") {
      static const char* kElseTerm[] = {"endif"};
      s->else_body = parse_statements(kElseTerm, 1, &ended);
    }
    if (ended != "endif") fail(line, "if: missing endif");
    return s;
  }

  StmtPtr parse_for(size_t line, const std::string& rest) {
    auto s = std::make_unique<Stmt>();
    s->tag = Stmt::Tag::For;
    s->line = line;
    const size_t in = rest.find(" in ");
    if (in == std::string::npos) fail(line, "for: expected 'in'");
    const std::string names = rest.substr(0, in);
    const size_t comma = names.find(',');
    if (comma != std::string::npos) {
      const std::string a = names.substr(0, comma);
      const std::string b = names.substr(comma + 1);
      const size_t ab = a.find_first_not_of(" \t");
      const size_t ae = a.find_last_not_of(" \t");
      const size_t bb = b.find_first_not_of(" \t");
      const size_t be = b.find_last_not_of(" \t");
      if (ab == std::string::npos || bb == std::string::npos)
        fail(line, "for: malformed tuple target");
      s->names.push_back(a.substr(ab, ae - ab + 1));
      s->names.push_back(b.substr(bb, be - bb + 1));
    } else {
      const size_t nb = names.find_first_not_of(" \t");
      const size_t ne = names.find_last_not_of(" \t");
      if (nb == std::string::npos) fail(line, "for: missing loop variable");
      s->names.push_back(names.substr(nb, ne - nb + 1));
    }
    const size_t ib = rest.find_first_not_of(" \t", in + 4);
    if (ib == std::string::npos) fail(line, "for: missing iterable");
    const std::string es = rest.substr(ib);
    try {
      s->expr = parse_expr_str(es, line);  // the whole string, if it parses whole
    } catch (const std::exception&) {
      // e.g. a filter's `x if cond` with no else: a legal inline-if, tried below.
    }
    // The trailing inline filter, `for x in ys if cond` (the generic
    // transformers template's render_extra_keys uses it). jinja consumes
    // the iterable as one expression, so the split is the LAST top-level
    // `if` whose two halves each parse: a `a if b else c` iterable leaves
    // an `else` in the tail that no filter expression swallows, and the
    // whole string stays the ternary it is.
    std::vector<size_t> ifs;
    int depth = 0;
    char quote = 0;
    for (size_t p = 0; p < es.size(); ++p) {
      const char c = es[p];
      if (quote) {
        if (c == '\\') ++p;
        else if (c == quote) quote = 0;
        continue;
      }
      if (c == '\'' || c == '"') quote = c;
      else if (c == '(' || c == '[' || c == '{') ++depth;
      else if (c == ')' || c == ']' || c == '}') --depth;
      else if (depth == 0 && c == 'i' && es.compare(p, 2, "if") == 0 &&
               (p == 0 || es[p - 1] == ' ' || es[p - 1] == '\t') &&
               (p + 2 >= es.size() || es[p + 2] == ' ' || es[p + 2] == '\t'))
        ifs.push_back(p);
    }
    for (auto it = ifs.rbegin(); it != ifs.rend(); ++it) {
      try {
        ExprPtr f = parse_expr_str(es.substr(*it + 2), line);
        ExprPtr e = parse_expr_str(es.substr(0, *it), line);
        s->expr = std::move(e);
        s->filter = std::move(f);
        break;
      } catch (const std::exception&) {
      }
    }
    if (!s->expr) s->expr = parse_expr_str(es, line);  // the whole's own error message
    ++pos_;
    static const char* kForTerm[] = {"endfor"};
    std::string ended;
    s->body = parse_statements(kForTerm, 1, &ended);
    return s;
  }

  StmtPtr parse_macro(size_t line, const std::string& rest) {
    auto s = std::make_unique<Stmt>();
    s->tag = Stmt::Tag::Macro;
    s->line = line;
    const size_t lp = rest.find('(');
    const size_t rp = rest.find_last_of(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp)
      fail(line, "macro: expected name and '(params)'");
    {
      const size_t nb = rest.find_first_not_of(" \t");
      if (nb == lp || nb == std::string::npos)
        fail(line, "macro: missing name");
    }
    s->macro = std::make_shared<MacroDef>();
    s->macro->name = rest.substr(0, lp);
    const std::string params = rest.substr(lp + 1, rp - lp - 1);
    size_t start = 0;
    while (start < params.size()) {
      const size_t comma = params.find(',', start);
      const std::string p =
          params.substr(start, comma == std::string::npos
                                   ? std::string::npos
                                   : comma - start);
      const size_t pb = p.find_first_not_of(" \t");
      const size_t pe = p.find_last_not_of(" \t");
      if (pb == std::string::npos) break;
      const std::string decl = p.substr(pb, pe - pb + 1);
      // name, or name=default (the default parsed as an expression and
      // evaluated at call time when the argument is absent).
      const size_t eq = decl.find('=');
      if (eq == std::string::npos) {
        s->macro->params.push_back(decl);
        s->macro->defaults.push_back(nullptr);
      } else {
        const size_t ne = decl.find_last_not_of(" \t", eq - 1);
        s->macro->params.push_back(decl.substr(0, ne + 1));
        s->macro->defaults.push_back(parse_expr_str(decl.substr(eq + 1), line));
      }
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
    ++pos_;
    static const char* kMacroTerm[] = {"endmacro"};
    std::string ended;
    s->macro->body = parse_statements(kMacroTerm, 1, &ended);
    return s;
  }

  const std::vector<Tok>& toks_;
  size_t pos_ = 0;
  size_t last_line_ = 1;
  size_t depth_ = 0;
};

}  // namespace

// ---------------------------------------------------------------------------
// Value operations
// ---------------------------------------------------------------------------

bool Value::truthy() const {
  switch (kind_) {
    case Kind::Undefined:
    case Kind::Null:
      return false;
    case Kind::Bool:
      return b_;
    case Kind::Int:
      return i_ != 0;
    case Kind::Double:
      return d_ != 0.0;
    case Kind::String:
      return !s_.empty();
    case Kind::List:
      return !list_.empty();
    case Kind::Map:
    case Kind::Namespace:
      return !object_->empty();
    case Kind::Macro:
    case Kind::Method:
      return true;
  }
  return false;
}

bool Value::equals(const Value& o) const {
  if (kind_ == Kind::Int && o.kind_ == Kind::Int) return i_ == o.i_;
  if ((kind_ == Kind::Int || kind_ == Kind::Double) &&
      (o.kind_ == Kind::Int || o.kind_ == Kind::Double)) {
    const double a = kind_ == Kind::Int ? static_cast<double>(i_) : d_;
    const double b = o.kind_ == Kind::Int ? static_cast<double>(o.i_) : o.d_;
    return a == b;
  }
  if (kind_ != o.kind_)
    return false;  // (undefined == undefined lands here as kind == kind)
  switch (kind_) {
    case Kind::Undefined:
    case Kind::Null:
      return true;
    case Kind::Bool:
      return b_ == o.b_;
    case Kind::String:
      return s_ == o.s_;
    case Kind::List: {
      if (list_.size() != o.list_.size()) return false;
      for (size_t k = 0; k < list_.size(); ++k)
        if (!list_[k].equals(o.list_[k])) return false;
      return true;
    }
    case Kind::Map:
    case Kind::Namespace: {
      if (object_->size() != o.object_->size()) return false;
      for (const auto& [k, v] : *object_) {
        const Value* found = nullptr;
        for (const auto& m : *o.object_)
          if (m.first == k) {
            found = &m.second;
            break;
          }
        if (!found || !v.equals(*found)) return false;
      }
      return true;
    }
    default:
      return false;
  }
}

std::string Value::to_output_string() const {
  switch (kind_) {
    case Kind::Undefined:
      return std::string();
    case Kind::Null:
      return "None";
    case Kind::Bool:
      return b_ ? "True" : "False";
    case Kind::Int:
      return std::to_string(i_);
    case Kind::Double:
      return format_double(d_);
    case Kind::String:
      return s_;
    default:
      throw std::runtime_error(
          std::string("chat-template: cannot render a ") +
          (kind_ == Kind::List
               ? "list"
               : kind_ == Kind::Map
                     ? "map"
                     : kind_ == Kind::Namespace ? "namespace" : "callable") +
          " as text");
  }
}

static void json_escape(std::string_view s, std::string& out,
                        bool ensure_ascii) {
  out.push_back('"');
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else if (ensure_ascii && c >= 0x80) {
          // Decode one UTF-8 sequence and emit it as \uXXXX (a surrogate
          // pair above the BMP), matching json.dumps(ensure_ascii=True).
          uint32_t cp = c;
          size_t len = 1;
          if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            len = 2;
          } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) |
                 (s[i + 2] & 0x3F);
            len = 3;
          } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) |
                 ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            len = 4;
          }
          i += len - 1;
          if (cp > 0xFFFF) {
            const uint32_t hi = 0xD800 + ((cp - 0x10000) >> 10);
            const uint32_t lo = 0xDC00 + ((cp - 0x10000) & 0x3FF);
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
            out += buf;
          } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
            out += buf;
          }
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

std::string Value::to_json(bool ensure_ascii) const {
  JsonStyle style;
  style.ensure_ascii = ensure_ascii;
  return to_json(style);
}

std::string Value::to_json(const JsonStyle& style) const {
  switch (kind_) {
    case Kind::Undefined:
      throw std::runtime_error("chat-template: tojson of an undefined value");
    case Kind::Null:
      return "null";
    case Kind::Bool:
      return b_ ? "true" : "false";
    case Kind::Int:
      return std::to_string(i_);
    case Kind::Double:
      if (!std::isfinite(d_))
        throw std::runtime_error("chat-template: tojson of non-finite number");
      return format_double(d_);
    case Kind::String: {
      std::string out;
      json_escape(s_, out, style.ensure_ascii);
      return out;
    }
    case Kind::List: {
      std::string out = "[";
      for (size_t k = 0; k < list_.size(); ++k) {
        if (k) out += style.item_separator;
        out += list_[k].to_json(style);
      }
      out += "]";
      return out;
    }
    case Kind::Map: {
      // sort_keys: Python compares the keys as strings, by code point,
      // which is the byte order of their UTF-8.
      std::vector<const std::pair<std::string, Value>*> order;
      order.reserve(object_->size());
      for (const auto& m : *object_) order.push_back(&m);
      if (style.sort_keys)
        std::stable_sort(order.begin(), order.end(), [](const auto* x, const auto* y) { return x->first < y->first; });
      std::string out = "{";
      for (size_t k = 0; k < order.size(); ++k) {
        if (k) out += style.item_separator;
        json_escape(order[k]->first, out, style.ensure_ascii);
        out += style.key_separator;
        out += order[k]->second.to_json(style);
      }
      out += "}";
      return out;
    }
    default:
      throw std::runtime_error(
          "chat-template: tojson of a non-serializable value");
  }
}

Value Value::get_attr(std::string_view name) const {
  // Jinja compiles foo.0 as foo[0]: digit attributes are indexes.
  if (is_all_digits(name)) {
    int64_t idx = 0;
    std::from_chars(name.data(), name.data() + name.size(), idx);
    return get_item(Value::integer(idx));
  }
  switch (kind_) {
    case Kind::Map:
      if (name == "items") {  // the dict method, never a key
        Value v;
        v.kind_ = Kind::Method;
        v.method_ = 1;
        return v;
      }
      if (name == "get") {  // dict.get(key[, default])
        Value v;
        v.kind_ = Kind::Method;
        v.method_ = 8;
        return v;
      }
      for (const auto& m : *object_)
        if (m.first == name) return m.second;
      return Value();
    case Kind::Namespace:
      for (const auto& m : *object_)
        if (m.first == name) return m.second;
      return Value();
    case Kind::List:
      if (name == "count" || name == "index") {
        Value v;
        v.kind_ = Kind::Method;
        v.method_ = name == "count" ? 9 : 10;
        return v;
      }
      return Value();
    case Kind::String:
      if (name == "split" || name == "strip" || name == "startswith" ||
          name == "endswith" || name == "rstrip" || name == "lstrip") {
        Value v;
        v.kind_ = Kind::Method;
        v.method_ = name == "split" ? 2 : name == "strip" ? 3 : name == "startswith" ? 4
                    : name == "endswith" ? 5 : name == "rstrip" ? 6 : 7;
        return v;
      }
      return Value();
    default:
      return Value();
  }
}

void Value::set_attr(std::string_view name, Value v) const {
  if (kind_ != Kind::Namespace && kind_ != Kind::Map)
    throw std::runtime_error("chat-template: set target is not a namespace");
  for (auto& m : *object_) {
    if (m.first == name) {
      m.second = std::move(v);
      return;
    }
  }
  object_->emplace_back(std::string(name), std::move(v));
}

Value Value::get_item(const Value& index) const {
  if (kind_ == Kind::List && index.kind_ == Kind::Int) {
    const int64_t i = index.i_;
    const int64_t len = static_cast<int64_t>(list_.size());
    if (i >= 0 && i < len) return list_[i];
    if (i < 0 && i >= -len) return list_[static_cast<size_t>(len + i)];
    return Value();
  }
  if (kind_ == Kind::Map && index.kind_ == Kind::String) {
    for (const auto& m : *object_)
      if (m.first == index.s_) return m.second;
    return Value();
  }
  if (kind_ == Kind::String && index.kind_ == Kind::Int) {
    // Python indexes strings by codepoint; out of range → undefined.
    const int64_t len = static_cast<int64_t>(utf8_length(s_));
    int64_t i = index.i_;
    if (i < 0) i += len;
    if (i < 0 || i >= len) return Value();
    size_t byte_pos = 0;
    for (int64_t k = 0; k < i; ++k) {
      const unsigned char c = static_cast<unsigned char>(s_[byte_pos]);
      byte_pos += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    }
    const unsigned char c = static_cast<unsigned char>(s_[byte_pos]);
    const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    return Value::string_value(s_.substr(byte_pos, n));
  }
  return Value();
}

Value Value::from_minijson(const minijson::Value& v) {
  switch (v.kind()) {
    case minijson::Value::Kind::Null:
      return null_value();
    case minijson::Value::Kind::Bool:
      return boolean(v.as_bool());
    case minijson::Value::Kind::Int:
      return integer(v.as_int());
    case minijson::Value::Kind::Double:
      return number(v.as_double());
    case minijson::Value::Kind::String:
      return string_value(std::string(v.as_string()));
    case minijson::Value::Kind::Array: {
      std::vector<Value> items;
      items.reserve(v.items().size());
      for (const auto& item : v.items()) items.push_back(from_minijson(item));
      return list_value(std::move(items));
    }
    case minijson::Value::Kind::Object: {
      Members members;
      members.reserve(v.members().size());
      for (const auto& m : v.members())
        members.emplace_back(m.key, from_minijson(m.value));
      return map_value(std::move(members));
    }
  }
  return Value();
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

namespace {

enum class Flow { Next, Break };

struct Ctx {
  Frame* root = nullptr;    // the render's global frame (macro closure)
  std::vector<Frame> stack; // a frame for each scope inside the top level (push_scope)
  size_t line = 1;          // current statement, for error messages

  const Value* find(std::string_view name) const {
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
      auto f = it->find(std::string(name));
      if (f != it->end()) return &f->second;
    }
    const auto f = root->find(std::string(name));
    return f == root->end() ? nullptr : &f->second;
  }

  void set(const std::string& name, Value v) {
    if (!stack.empty())
      (*stack.rbegin())[name] = std::move(v);
    else
      (*root)[name] = std::move(v);
  }
};

// Python's str.strip() with no argument removes the characters str.isspace()
// names, and Jinja's trim filter is that call: space, the ASCII controls
// \t \n \v \f \r and 0x1c to 0x1f, NEL (U+0085), the no-break space
// (U+00A0) and the Unicode space separators (U+1680, U+2000 to U+200A,
// U+2028, U+2029, U+202F, U+205F, U+3000). The byte length of such a
// character at s[i], or 0.
size_t python_space_at(std::string_view s, size_t i) {
  const auto at = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = at(i);
  if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) return 1;
  if (c == 0xC2 && i + 1 < s.size()) return (at(i + 1) == 0x85 || at(i + 1) == 0xA0) ? 2 : 0;
  if (i + 2 >= s.size()) return 0;
  const unsigned char d = at(i + 1), e = at(i + 2);
  if (c == 0xE1) return (d == 0x9A && e == 0x80) ? 3 : 0;
  if (c == 0xE2) {
    if (d == 0x80 && ((e >= 0x80 && e <= 0x8A) || e == 0xA8 || e == 0xA9 || e == 0xAF)) return 3;
    return (d == 0x81 && e == 0x9F) ? 3 : 0;
  }
  if (c == 0xE3) return (d == 0x80 && e == 0x80) ? 3 : 0;
  return 0;
}

// s without the Python whitespace at its left end, its right end, or both.
std::string python_strip(std::string_view s, bool left, bool right) {
  size_t b = 0, e = s.size();
  if (left)
    while (b < e) {
      const size_t n = python_space_at(s, b);
      if (n == 0) break;
      b += n;
    }
  if (right)
    while (e > b) {
      // The last character starts at most three continuation bytes back.
      size_t start = e - 1;
      while (start > b && e - start < 4 && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) --start;
      if (python_space_at(s.substr(0, e), start) != e - start) break;
      e = start;
    }
  return std::string(s.substr(b, e - b));
}

struct Renderer {
  // Owned by this renderer, outside Ctx: macro frame replacement never resets
  // these counters. Each render() creates its own Renderer, including on error.
  size_t depth_ = 0, steps_ = 0, emitted_ = 0;
  void step() {
    if (steps_ == kRenderSteps) fail(ctx_.line, "resource limit: render steps");
    ++steps_;
  }
  void check_string(size_t size, size_t extra = 0) {
    if (size > kStringBytes || extra > kStringBytes - size)
      fail(ctx_.line, "resource limit: string bytes");
  }
  void append(std::string& out, std::string_view text) {
    check_string(out.size(), text.size());
    out.append(text);
  }
  void emit(std::string& out, std::string_view text) {
    // Counts final output, block captures and macro buffers, including output
    // later discarded or emitted again. Never refunded when a buffer is freed.
    if (text.size() > kEmittedBytes - emitted_) fail(ctx_.line, "resource limit: emitted bytes");
    emitted_ += text.size();
    append(out, text);
  }

  // Enters a scope: a frame of its own in which the names the scope owns
  // from its first statement are present and undefined (resolve_scopes). A
  // read of one stops here, where a lookup that only knew the assignments
  // made so far would go on to an enclosing value or the global.
  Frame& push_scope(const std::vector<std::string>& hoisted) {
    Frame& frame = ctx_.stack.emplace_back();
    for (const std::string& name : hoisted) frame[name] = Value();
    return frame;
  }

  // A macro call renders its body into a fresh buffer with a stack of
  // just the parameter frame: macros close over the root frame only
  // (this template's macros reference nothing else across scopes).
  Value call_macro(const MacroDef& def, const std::vector<Value>& args) {
    DepthGuard guard(depth_, kRenderDepth, ctx_.line, "resource limit: render depth");
    step();
    if (args.size() > def.params.size())
      fail(ctx_.line, "macro '" + def.name + "': expected at most " +
                     std::to_string(def.params.size()) +
                     " argument(s), got " + std::to_string(args.size()));
    Frame params;
    for (const std::string& name : def.hoisted) params[name] = Value();
    for (size_t k = 0; k < args.size(); ++k) params[def.params[k]] = args[k];
    // A parameter without a default is required. An absent one with a
    // default is the macro's own name from the start, undefined until its
    // default is evaluated below.
    for (size_t k = args.size(); k < def.params.size(); ++k) {
      if (!def.defaults[k])
        fail(ctx_.line, "macro '" + def.name + "': missing argument '" + def.params[k] + "'");
      params[def.params[k]] = Value();
    }
    std::vector<Frame> saved = std::move(ctx_.stack);
    ctx_.stack.clear();
    ctx_.stack.push_back(std::move(params));
    // Defaults in order, in the macro's own scope: one reads the parameters
    // before it and the top level, never a name of the caller's.
    for (size_t k = args.size(); k < def.params.size(); ++k) {
      Value value = eval(*def.defaults[k]);
      ctx_.stack.front()[def.params[k]] = std::move(value);
    }
    std::string buf;
    if (exec(def.body, &buf) == Flow::Break)
      fail(ctx_.line, "'break' outside of a loop");
    ctx_.stack = std::move(saved);
    return Value::string_value(std::move(buf));
  }

  Value call_method(int method, const Value& recv,
                    const std::vector<Value>& args) {
    if (method == 9 || method == 10) {
      if (args.size() != 1) fail(ctx_.line, "list.count() and list.index() take one argument");
      int64_t count = 0;
      const auto& items = recv.as_list();
      for (size_t i = 0; i < items.size(); ++i) {
        step();
        if (!items[i].equals(args[0])) continue;
        if (method == 10) return Value::integer(static_cast<int64_t>(i));
        ++count;
      }
      if (method == 10) fail(ctx_.line, "list.index(): value is absent");
      return Value::integer(count);
    }
    if (method == 1) {  // items()
      if (recv.kind() != Value::Kind::Map)
        fail(ctx_.line, "'items' called on a non-map");
      if (!args.empty()) fail(ctx_.line, "items() takes no arguments");
      std::vector<Value> out;
      out.reserve(recv.as_members()->size());
      for (const auto& m : *recv.as_members()) {
        std::vector<Value> pair;
        pair.push_back(Value::string_value(m.first));
        pair.push_back(m.second);
        out.push_back(Value::list_value(std::move(pair)));
      }
      return Value::list_value(std::move(out));
    }
    if (method == 8) {  // get(key[, default])
      if (recv.kind() != Value::Kind::Map)
        fail(ctx_.line, "'get' called on a non-map");
      if (args.empty() || args.size() > 2 || args[0].kind() != Value::Kind::String)
        fail(ctx_.line, "get() takes a string key and an optional default");
      for (const auto& m : *recv.as_members())
        if (m.first == args[0].as_string()) return m.second;
      // Python's dict.get returns None, not Undefined, when the key is
      // absent and no default is given (so `x.get(k) is none` holds and
      // `|default` does not substitute without the boolean form).
      return args.size() == 2 ? args[1] : Value::null_value();
    }
    if (method == 2) {  // split(sep)
      if (recv.kind() != Value::Kind::String)
        fail(ctx_.line, "'split' called on a non-string");
      if (args.size() != 1 || args[0].kind() != Value::Kind::String ||
          args[0].as_string().empty())
        fail(ctx_.line, "split() takes one non-empty separator");
      const std::string& sep = args[0].as_string();
      const std::string& s = recv.as_string();
      std::vector<Value> out;
      size_t start = 0;
      for (;;) {
        const size_t hit = s.find(sep, start);
        if (hit == std::string::npos) break;
        out.push_back(Value::string_value(s.substr(start, hit - start)));
        start = hit + sep.size();
      }
      out.push_back(Value::string_value(s.substr(start)));
      return Value::list_value(std::move(out));
    }
    if (method == 4 || method == 5) {  // startswith / endswith
      if (recv.kind() != Value::Kind::String)
        fail(ctx_.line, "'startswith'/'endswith' called on a non-string");
      if (args.size() != 1 || args[0].kind() != Value::Kind::String)
        fail(ctx_.line, "startswith()/endswith() take one string");
      const std::string& s = recv.as_string();
      const std::string& p = args[0].as_string();
      if (p.size() > s.size()) return Value::boolean(false);
      return Value::boolean(method == 4 ? s.compare(0, p.size(), p) == 0
                                        : s.compare(s.size() - p.size(), p.size(), p) == 0);
    }
    // strip() / rstrip() / lstrip() — Python's: over the whitespace
    // str.isspace() names without an argument (python_strip), over the
    // argument's characters with one (the GLM-4.7 template's rstrip('\n') /
    // lstrip('\n'), 2026-09-10).
    const char* what = method == 6 ? "rstrip" : method == 7 ? "lstrip" : "strip";
    if (recv.kind() != Value::Kind::String) {
      std::string dbg = "kind=";
      dbg += std::to_string(static_cast<int>(recv.kind()));
      if (recv.kind() == Value::Kind::Undefined) dbg += " (undefined)";
      fail(ctx_.line, std::string("'") + what + "' called on a non-string (" + dbg + ")");
    }
    if (args.size() > 1 || (args.size() == 1 && args[0].kind() != Value::Kind::String))
      fail(ctx_.line, std::string(what) + "() takes at most one string argument");
    if (args.empty()) return Value::string_value(python_strip(recv.as_string(), method != 6, method != 7));
    const std::string chars = args[0].as_string();
    const std::string& s = recv.as_string();
    size_t b = 0, e = s.size();
    if (method != 6) b = std::min(s.find_first_not_of(chars), s.size());
    if (method != 7) {
      const size_t last = s.find_last_not_of(chars);
      e = last == std::string::npos ? 0 : last + 1;
    }
    if (b >= e) return Value::string_value(std::string());
    return Value::string_value(s.substr(b, e - b));
  }

  Value apply_filter(const Expr& e, const Value& v,
                     const std::vector<Value>& args) {
    const std::string& name = e.name;
    if (name == "map") {
      // Ling orders tool responses by mapping both lists to their call IDs.
      if (!args.empty() || v.kind() != Value::Kind::List)
        fail(ctx_.line, "map: expected a list and keyword arguments");
      if (v.as_list().size() > kRangeElements) fail(ctx_.line, "resource limit: collection elements");
      Value attribute, fallback;
      for (const auto& [key, expr] : e.kwargs) {
        if (key == "attribute" && !attribute.is_defined()) attribute = eval(*expr);
        else if (key == "default" && !fallback.is_defined()) fallback = eval(*expr);
        else fail(ctx_.line, "map: unsupported or repeated argument '" + key + "'");
      }
      if (attribute.kind() != Value::Kind::String || attribute.as_string().empty() ||
          attribute.as_string().find('.') != std::string::npos || is_all_digits(attribute.as_string()))
        fail(ctx_.line, "map: attribute must be a single map key");
      std::vector<Value> out;
      out.reserve(v.as_list().size());
      for (const auto& item : v.as_list()) {
        step();
        Value mapped = item.get_item(attribute);
        if (!mapped.is_defined() && fallback.kind() != Value::Kind::Null) mapped = fallback;
        out.push_back(std::move(mapped));
      }
      return Value::list_value(std::move(out));
    }
    if (name == "list") {
      if (!args.empty() || !e.kwargs.empty()) fail(ctx_.line, "list: takes no arguments");
      if (v.kind() == Value::Kind::List) return v;
      std::vector<Value> out;
      const auto push = [&](Value item) {
        step();
        if (out.size() == kRangeElements) fail(ctx_.line, "resource limit: collection elements");
        out.push_back(std::move(item));
      };
      if (v.kind() == Value::Kind::Map) {
        for (const auto& [key, value] : *v.as_members()) push(Value::string_value(key));
      } else if (v.kind() == Value::Kind::String) {
        const std::string& s = v.as_string();
        for (size_t i = 0; i < s.size();) {
          const unsigned char c = static_cast<unsigned char>(s[i]);
          const size_t n = std::min<size_t>(c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4, s.size() - i);
          push(Value::string_value(s.substr(i, n)));
          i += n;
        }
      } else if (v.kind() != Value::Kind::Undefined) {
        fail(ctx_.line, "list: not a list/map/string");
      }
      return Value::list_value(std::move(out));
    }
    if (name == "unique" || name == "sort") {
      // Tool-response ordering in newer GLM templates: unique string IDs,
      // then stable sorts by ID and by the original integer call position.
      // Keep the supported subset explicit, as for dictsort below.
      if (v.kind() != Value::Kind::List) fail(ctx_.line, name + ": not a list");
      if (v.as_list().size() > kRangeElements) fail(ctx_.line, "resource limit: collection elements");
      const bool sorting = name == "sort";
      const std::vector<std::string> names = sorting
          ? std::vector<std::string>{"reverse", "case_sensitive", "attribute"}
          : std::vector<std::string>{"case_sensitive"};
      if (args.size() > names.size()) fail(ctx_.line, name + ": too many arguments");
      std::vector<Value> options(names.size(), Value::null_value());
      std::vector<bool> assigned(names.size(), false);
      for (size_t i = 0; i < args.size(); ++i) {
        options[i] = args[i];
        assigned[i] = true;
      }
      for (const auto& [key, expr] : e.kwargs) {
        const auto found = std::find(names.begin(), names.end(), key);
        if (found == names.end()) fail(ctx_.line, name + ": unsupported argument '" + key + "'");
        const size_t i = static_cast<size_t>(found - names.begin());
        if (assigned[i]) fail(ctx_.line, name + ": repeated argument '" + key + "'");
        options[i] = eval(*expr);
        assigned[i] = true;
      }
      const bool case_sensitive = options[sorting ? 1 : 0].truthy();
      const auto string_key = [&](std::string key) {
        if (!case_sensitive)
          for (char& ch : key) {
            if (static_cast<unsigned char>(ch) >= 0x80)
              fail(ctx_.line, name + ": a key outside ASCII needs case_sensitive=true");
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
          }
        return key;
      };
      std::vector<Value> out;
      out.reserve(v.as_list().size());
      if (!sorting) {
        std::unordered_set<std::string> seen;
        for (const auto& item : v.as_list()) {
          step();
          if (item.kind() != Value::Kind::String) fail(ctx_.line, "unique: only string lists are supported");
          if (seen.insert(string_key(item.as_string())).second) out.push_back(item);
        }
        return Value::list_value(std::move(out));
      }
      const Value& attribute = options[2];
      if (attribute.kind() != Value::Kind::Null &&
          (attribute.kind() != Value::Kind::String || attribute.as_string().empty() ||
           attribute.as_string().find_first_of(".,") != std::string::npos))
        fail(ctx_.line, "sort: attribute must be a single map key or none");
      struct Entry {
        std::string text;
        long double number = 0;
        const Value* item;
      };
      std::vector<Entry> order;
      order.reserve(v.as_list().size());
      bool strings = false;
      for (const auto& item : v.as_list()) {
        step();
        const Value key = attribute.kind() == Value::Kind::Null ? item : item.get_item(attribute);
        const bool is_string = key.kind() == Value::Kind::String;
        const bool is_number = key.kind() == Value::Kind::Int || key.kind() == Value::Kind::Double ||
                               key.kind() == Value::Kind::Bool;
        if (!is_string && !is_number) fail(ctx_.line, "sort: keys must be strings or numbers");
        if (!order.empty() && is_string != strings) fail(ctx_.line, "sort: cannot mix string and numeric keys");
        strings = is_string;
        Entry entry{{}, 0, &item};
        if (is_string) entry.text = string_key(key.as_string());
        else {
          entry.number = key.kind() == Value::Kind::Int ? static_cast<long double>(key.as_int())
                         : key.kind() == Value::Kind::Bool ? (key.truthy() ? 1 : 0) : key.as_double();
          if (!std::isfinite(entry.number)) fail(ctx_.line, "sort: non-finite numeric key");
        }
        order.push_back(std::move(entry));
      }
      const bool reverse = options[0].truthy();
      std::stable_sort(order.begin(), order.end(), [&](const Entry& a, const Entry& b) {
        step();
        if (strings) return reverse ? a.text > b.text : a.text < b.text;
        return reverse ? a.number > b.number : a.number < b.number;
      });
      for (const auto& entry : order) out.push_back(*entry.item);
      return Value::list_value(std::move(out));
    }
    if (name == "join") {
      if (v.kind() != Value::Kind::List || args.size() > 1 ||
          (!args.empty() && args[0].kind() != Value::Kind::String) || !e.kwargs.empty())
        fail(ctx_.line, "join: expected a list and optional string separator");
      std::string out;
      bool first = true;
      for (const auto& elem : v.as_list()) {
        if (!first && !args.empty()) {
          check_string(out.size(), args.front().as_string().size());
          out += args.front().as_string();
        }
        first = false;
        const auto text = elem.to_output_string();
        check_string(out.size(), text.size());
        out += text;
      }
      return Value::string_value(std::move(out));
    }
    if (name == "capitalize" || name == "lower") {
      if (v.kind() != Value::Kind::String)
        fail(ctx_.line, "case filter: not a string");
      // ASCII case mapping (the effort values are ASCII; other bytes
      // pass through untouched).
      std::string s = v.as_string();
      if (!s.empty()) {
        if (name == "capitalize" && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 32);
        for (size_t k = name == "lower" ? 0 : 1; k < s.size(); ++k)
          if (s[k] >= 'A' && s[k] <= 'Z')
            s[k] = static_cast<char>(s[k] + 32);
      }
      return Value::string_value(std::move(s));
    }
    if (name == "tojson") {
      // transformers' override: tojson(x, ensure_ascii=False, ...) — the
      // template always passes ensure_ascii=False (raw UTF-8 output).
      // sort_keys and separators are json.dumps' own. An argument this
      // does not implement (indent) is refused: ignoring it would print
      // another string than the reference.
      Value::JsonStyle style;
      for (const auto& [k, kv] : e.kwargs) {
        if (k == "ensure_ascii") {
          style.ensure_ascii = eval(*kv).truthy();
        } else if (k == "sort_keys") {
          style.sort_keys = eval(*kv).truthy();
        } else if (k == "separators") {
          const Value seps = eval(*kv);
          if (seps.kind() == Value::Kind::Null) continue;
          if (seps.kind() != Value::Kind::List || seps.as_list().size() != 2 ||
              seps.as_list()[0].kind() != Value::Kind::String || seps.as_list()[1].kind() != Value::Kind::String)
            fail(ctx_.line, "tojson: separators is not a pair of strings");
          style.item_separator = seps.as_list()[0].as_string();
          style.key_separator = seps.as_list()[1].as_string();
        } else if (k == "indent") {
          if (eval(*kv).kind() != Value::Kind::Null) fail(ctx_.line, "tojson: indent is not supported");
        } else {
          fail(ctx_.line, "tojson: unsupported argument '" + k + "'");
        }
      }
      if (!args.empty()) fail(ctx_.line, "tojson: positional arguments are not supported");
      return Value::string_value(v.to_json(style));
    }
    if (name == "float") {
      // Jinja's float filter: float(x), and 0.0 for what float() refuses.
      switch (v.kind()) {
        case Value::Kind::Double: return v;
        case Value::Kind::Int: return Value::number(static_cast<double>(v.as_int()));
        case Value::Kind::Bool: return Value::number(v.truthy() ? 1.0 : 0.0);
        case Value::Kind::String: {
          // Python accepts surrounding whitespace and a leading '+'.
          const std::string& text = v.as_string();
          const char* ws = " \t\n\r\x0b\x0c";
          const size_t b = text.find_first_not_of(ws);
          if (b == std::string::npos) return Value::number(0.0);
          const size_t last = text.find_last_not_of(ws);
          std::string_view body(text.data() + b, last - b + 1);
          if (!body.empty() && body[0] == '+') body.remove_prefix(1);
          double d = 0.0;
          const auto res = std::from_chars(body.data(), body.data() + body.size(), d);
          if (res.ec != std::errc() || res.ptr != body.data() + body.size()) return Value::number(0.0);
          return Value::number(d);
        }
        default: return Value::number(0.0);
      }
    }
    if (name == "dictsort") {
      // The map's items as [key, value] pairs sorted by key. Jinja folds
      // case unless case_sensitive is set. Folding here is ASCII: a key
      // outside ASCII under the folding order is refused, not guessed.
      if (v.kind() != Value::Kind::Map) fail(ctx_.line, "dictsort: not a map");
      bool case_sensitive = !args.empty() && args[0].truthy();
      bool reverse = args.size() > 2 && args[2].truthy();
      if (args.size() > 1 && !(args[1].kind() == Value::Kind::String && args[1].as_string() == "key"))
        fail(ctx_.line, "dictsort: only by='key' is supported");
      if (args.size() > 3) fail(ctx_.line, "dictsort: too many arguments");
      for (const auto& [k, kv] : e.kwargs) {
        if (k == "case_sensitive") {
          case_sensitive = eval(*kv).truthy();
        } else if (k == "reverse") {
          reverse = eval(*kv).truthy();
        } else if (k == "by") {
          const Value by = eval(*kv);
          if (!(by.kind() == Value::Kind::String && by.as_string() == "key"))
            fail(ctx_.line, "dictsort: only by='key' is supported");
        } else {
          fail(ctx_.line, "dictsort: unsupported argument '" + k + "'");
        }
      }
      std::vector<std::pair<std::string, const std::pair<std::string, Value>*>> order;
      order.reserve(v.as_members()->size());
      for (const auto& m : *v.as_members()) {
        std::string key = m.first;
        if (!case_sensitive)
          for (char& ch : key) {
            if (static_cast<unsigned char>(ch) >= 0x80)
              fail(ctx_.line, "dictsort: a key outside ASCII needs case_sensitive=true");
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
          }
        order.emplace_back(std::move(key), &m);
      }
      // reverse flips the comparison, not the output: equal keys keep
      // their insertion order in both directions, as Python's
      // sorted(..., reverse=True) does.
      std::stable_sort(order.begin(), order.end(), [&](const auto& x, const auto& y) {
        return reverse ? y.first < x.first : x.first < y.first;
      });
      std::vector<Value> out;
      out.reserve(order.size());
      for (const auto& [key, m] : order) {
        std::vector<Value> pair;
        pair.push_back(Value::string_value(m->first));
        pair.push_back(m->second);
        out.push_back(Value::list_value(std::move(pair)));
      }
      return Value::list_value(std::move(out));
    }
    if (name == "replace") {
      if (v.kind() != Value::Kind::String || args.size() != 2 ||
          args[0].kind() != Value::Kind::String ||
          args[1].kind() != Value::Kind::String)
        fail(ctx_.line, "replace: needs a string and two string arguments");
      const std::string& from = args[0].as_string();
      const std::string& to = args[1].as_string();
      const std::string& s = v.as_string();
      std::string out;
      if (from.empty()) {
        // Python inserts at every codepoint boundary, including both ends.
        if (to.empty()) return v;
        const size_t boundaries = utf8_length(s) + 1;
        if (to.size() > (out.max_size() - s.size()) / boundaries)
          fail(ctx_.line, "replace result is too large");
        check_string(s.size(), boundaries * to.size());
        out.reserve(s.size() + boundaries * to.size());
        out += to;
        for (size_t i = 0; i < s.size();) {
          const unsigned char c = static_cast<unsigned char>(s[i]);
          const size_t n = std::min<size_t>(c < 0x80   ? 1
                                            : c < 0xE0 ? 2
                                            : c < 0xF0 ? 3
                                                       : 4,
                                            s.size() - i);
          out.append(s, i, n);
          out += to;
          i += n;
        }
        return Value::string_value(std::move(out));
      }
      size_t start = 0;
      for (;;) {
        const size_t hit = s.find(from, start);
        if (hit == std::string::npos) break;
        append(out, std::string_view(s).substr(start, hit - start));
        append(out, to);
        start = hit + from.size();
      }
      append(out, std::string_view(s).substr(start));
      return Value::string_value(std::move(out));
    }
    if (name == "length") {
      if (v.kind() == Value::Kind::List)
        return Value::integer(static_cast<int64_t>(v.as_list().size()));
      if (v.kind() == Value::Kind::Map)
        return Value::integer(static_cast<int64_t>(v.as_members()->size()));
      if (v.kind() == Value::Kind::String)
        return Value::integer(static_cast<int64_t>(utf8_length(v.as_string())));
      fail(ctx_.line, "length: not a list/map/string");
    }
    if (name == "trim") {  // Python str.strip(): the whitespace str.isspace() names
      if (v.kind() != Value::Kind::String) fail(ctx_.line, "trim: not a string");
      return Value::string_value(python_strip(v.as_string(), true, true));
    }
    if (name == "default") {  // undefined -> the default; the two-value
                              // form (fallback, true) adds the truthiness
                              // test — falsy wraps take the fallback too
                              // (Dory's `content | default('', true)`).
      if (args.empty() || args.size() > 2)
        fail(ctx_.line, "default: takes one or two arguments");
      if (args.size() == 2 && args[1].truthy() && !v.truthy()) return args[0];
      return v.is_defined() ? v : args[0];
    }
    if (name == "string") {  // str(x); strings stay themselves
      if (v.kind() == Value::Kind::String) return v;
      return Value::string_value(v.to_output_string());
    }
    if (name == "safe") return v;  // no autoescape: the identity
    if (name == "items") {
      if (v.kind() != Value::Kind::Map) fail(ctx_.line, "items: not a map");
      std::vector<Value> out;
      out.reserve(v.as_members()->size());
      for (const auto& m : *v.as_members()) {
        std::vector<Value> pair;
        pair.push_back(Value::string_value(m.first));
        pair.push_back(m.second);
        out.push_back(Value::list_value(std::move(pair)));
      }
      return Value::list_value(std::move(out));
    }
    fail(ctx_.line, "unsupported filter '" + name + "'");
  }

  Value eval(const Expr& e) {
    DepthGuard guard(depth_, kRenderDepth, ctx_.line, "resource limit: render depth");
    step();
    switch (e.tag) {
      case Expr::Tag::Const:
        return e.value;
      case Expr::Tag::ListLit: {
        std::vector<Value> items;
        items.reserve(e.kids.size());
        for (const auto& k : e.kids) items.push_back(eval(*k));
        return Value::list_value(std::move(items));
      }
      case Expr::Tag::DictLit: {
        // Python's dict: a repeated key keeps its first position and takes
        // the last value.
        Value::Members members;
        members.reserve(e.kids.size() / 2);
        for (size_t k = 0; k + 1 < e.kids.size(); k += 2) {
          const Value key = eval(*e.kids[k]);
          if (key.kind() != Value::Kind::String) fail(ctx_.line, "dict literal: a key is not a string");
          Value value = eval(*e.kids[k + 1]);
          bool replaced = false;
          for (auto& m : members)
            if (m.first == key.as_string()) {
              m.second = value;
              replaced = true;
              break;
            }
          if (!replaced) members.emplace_back(key.as_string(), std::move(value));
        }
        return Value::map_value(std::move(members));
      }
      case Expr::Tag::Name: {
        const Value* v = ctx_.find(e.name);
        return v ? *v : Value();
      }
      case Expr::Tag::Getattr:
        return eval(*e.kids[0]).get_attr(e.name);
      case Expr::Tag::Getitem: {
        const Value base = eval(*e.kids[0]);
        return base.get_item(eval(*e.kids[1]));
      }
      case Expr::Tag::Slice: {
        const Value base = eval(*e.kids[0]);
        int64_t step = e.kids[3] ? eval(*e.kids[3]).as_int(1) : 1;
        if (step == 0) fail(ctx_.line, "slice step cannot be zero");
        const bool is_list = base.kind() == Value::Kind::List;
        if (!is_list && base.kind() != Value::Kind::String)
          fail(ctx_.line, "slice of a non-list/string");
        std::vector<Value> items;
        if (is_list) items = base.as_list();
        else {  // codepoints
          const std::string& x = base.as_string();
          for (size_t i = 0; i < x.size();) {
            const unsigned char c = static_cast<unsigned char>(x[i]);
            const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            items.push_back(Value::string_value(x.substr(i, n)));
            i += n;
          }
        }
        const int64_t len = static_cast<int64_t>(items.size());
        // Python's slice index normalization.
        auto norm = [&](const ExprPtr& k, int64_t dflt_pos, int64_t dflt_neg) {
          if (!k) return step > 0 ? dflt_pos : dflt_neg;
          int64_t i = eval(*k).as_int(0);
          if (i < 0) i += len;
          if (step > 0) return std::max<int64_t>(0, std::min<int64_t>(i, len));
          return std::max<int64_t>(-1, std::min<int64_t>(i, len - 1));
        };
        const int64_t start = norm(e.kids[1], 0, len - 1);
        const int64_t stop = norm(e.kids[2], len, -1);
        std::vector<Value> out;
        for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
          out.push_back(items[static_cast<size_t>(i)]);
          // An unrepresentable next index is past any int64 stop bound.
          if (!checked_add(i, step, &i)) break;
        }
        if (is_list) return Value::list_value(std::move(out));
        std::string joined;
        for (const Value& c : out) joined += c.as_string();
        return Value::string_value(std::move(joined));
      }
      case Expr::Tag::Call: {
        const Expr& callee = *e.kids[0];
        if (callee.tag == Expr::Tag::Getattr && callee.name == "format") {
          // Hy4.1 builds its control-token names from a literal and one
          // suffix. Accept only that shape, with no field evaluation.
          const Expr& fmt = *callee.kids[0];
          if (fmt.tag != Expr::Tag::Const || fmt.value.kind() != Value::Kind::String ||
              e.kids.size() != 2 || !e.kwargs.empty())
            fail(ctx_.line, "format() needs a string literal and one positional argument");
          const std::string& s = fmt.value.as_string();
          const size_t pos = s.find_first_of("{}");
          if (pos == std::string::npos || s.compare(pos, 2, "{}") != 0 ||
              s.find_first_of("{}", pos + 2) != std::string::npos)
            fail(ctx_.line, "format() supports exactly one empty {} placeholder");
          const Value arg = eval(*e.kids[1]);
          if (arg.kind() != Value::Kind::String) fail(ctx_.line, "format() needs a string argument");
          check_string(s.size() - 2, arg.as_string().size());
          std::string out = s;
          out.replace(pos, 2, arg.as_string());
          return Value::string_value(std::move(out));
        }
        if (callee.tag == Expr::Tag::Name && callee.name == "raise_exception") {
          // transformers' raise_exception global: the template's own
          // validation errors (bad roles, unsupported content) surface as
          // render errors with the message.
          if (e.kids.size() != 2) fail(ctx_.line, "raise_exception(message) only");
          throw std::runtime_error("chat-template: " + eval(*e.kids[1]).to_output_string());
        }
        if (callee.tag == Expr::Tag::Name && callee.name == "range") {
          // range(n), range(a, b) and range(a, b, step) — python's, over
          // integers (GLM-5.3-Flash's template uses the two-argument form,
          // the full GLM-5.3's the one-argument form too).
          if (e.kids.size() < 2 || e.kids.size() > 4) fail(ctx_.line, "range takes one to three arguments");
          std::vector<Value> args;
          for (size_t i = 1; i < e.kids.size(); ++i) {
            args.push_back(eval(*e.kids[i]));
            if (args.back().kind() != Value::Kind::Int) fail(ctx_.line, "range: bounds must be integers");
          }
          const int64_t a = args.size() == 1 ? 0 : args[0].as_int(0);
          const int64_t b = args.size() == 1 ? args[0].as_int(0) : args[1].as_int(0);
          const int64_t step = args.size() == 3 ? args[2].as_int(0) : 1;
          if (step == 0) fail(ctx_.line, "range: step must not be zero");
          std::vector<Value> out;
          const bool nonempty = step > 0 ? a < b : a > b;
          // Unsigned arithmetic covers the full int64 distance and INT64_MIN
          // stride. Reject before reserve or materializing the first element.
          const uint64_t distance =
              step > 0 ? uint64_t(b) - uint64_t(a) : uint64_t(a) - uint64_t(b);
          const uint64_t stride = step > 0 ? uint64_t(step) : uint64_t(0) - uint64_t(step);
          const uint64_t count = nonempty ? 1 + (distance - 1) / stride : 0;
          if (count > kRangeElements) fail(ctx_.line, "resource limit: range elements");
          out.reserve(static_cast<size_t>(count));
          for (int64_t k = a; step > 0 ? k < b : k > b;) {
            out.push_back(Value::integer(k));
            // Overflow means the next value has passed the finite stop bound.
            if (!checked_add(k, step, &k)) break;
          }
          return Value::list_value(std::move(out));
        }
        if (callee.tag == Expr::Tag::Name && callee.name == "namespace") {
          if (e.kids.size() != 1)  // kids[0] is 'namespace' itself
            fail(ctx_.line, "namespace(...) takes only keyword arguments");
          Value::Members attrs;
          for (const auto& [k, v] : e.kwargs)
            attrs.emplace_back(k, eval(*v));
          return Value::namespace_value(std::move(attrs));
        }
        const Value target = eval(callee);
        std::vector<Value> args;
        args.reserve(e.kids.size() - 1);
        for (size_t k = 1; k < e.kids.size(); ++k)
          args.push_back(eval(*e.kids[k]));
        // A method call (obj.m()): the receiver is the OBJECT the
        // attribute was fetched from, not the bound method itself.
        if (callee.tag == Expr::Tag::Getattr) {
          const Value recv = eval(*callee.kids[0]);
          const Value m = recv.get_attr(callee.name);
          if (m.kind() == Value::Kind::Method)
            return call_method(m.as_method(), recv, args);
          fail(ctx_.line, "cannot call a non-callable value");
        }
        if (target.kind() == Value::Kind::Macro)
          return call_macro(*target.as_macro(), args);
        fail(ctx_.line, "cannot call a non-callable value");
      }
      case Expr::Tag::Filter: {
        const Value v = eval(*e.kids[0]);
        std::vector<Value> args;
        args.reserve(e.kids.size() - 1);
        for (size_t k = 1; k < e.kids.size(); ++k)
          args.push_back(eval(*e.kids[k]));
        return apply_filter(e, v, args);
      }
      case Expr::Tag::Ternary: {
        // Jinja evaluates only the taken branch (the undefined-guard
        // ternaries depend on the laziness).
        const Value cond = eval(*e.kids[0]);
        return cond.truthy() ? eval(*e.kids[1]) : eval(*e.kids[2]);
      }
      case Expr::Tag::Binary: {
        const Value a = eval(*e.kids[0]);
        const Value b = eval(*e.kids[1]);
        if (e.name == "~") {
          if (a.kind() == Value::Kind::String) check_string(a.as_string().size());
          if (b.kind() == Value::Kind::String) check_string(b.as_string().size());
          std::string out = a.to_output_string();
          append(out, b.to_output_string());
          return Value::string_value(std::move(out));
        }
        // '+' with two strings concatenates (Python semantics); otherwise
        // both operands must be numbers.
        if (a.kind() == Value::Kind::String && b.kind() == Value::Kind::String) {
          check_string(a.as_string().size(), b.as_string().size());
          std::string out = a.as_string();
          out += b.as_string();
          return Value::string_value(std::move(out));
        }
        // '+' with two lists concatenates into a new list.
        if (e.name == "+" && a.kind() == Value::Kind::List && b.kind() == Value::Kind::List) {
          std::vector<Value> items = a.as_list();
          items.insert(items.end(), b.as_list().begin(), b.as_list().end());
          return Value::list_value(std::move(items));
        }
        const bool a_num =
            a.kind() == Value::Kind::Int || a.kind() == Value::Kind::Double;
        const bool b_num =
            b.kind() == Value::Kind::Int || b.kind() == Value::Kind::Double;
        if (!a_num || !b_num)
          fail(ctx_.line, std::string("'") + e.name +
                         "' needs two numbers (or, for '+', two strings or two lists)");
        if (e.name == "+") {
          if (a.kind() == Value::Kind::Int && b.kind() == Value::Kind::Int) {
            int64_t result;
            if (!checked_add(a.as_int(), b.as_int(), &result))
              fail(ctx_.line, "integer addition overflow");
            return Value::integer(result);
          }
          const double x = a.as_double(0);
          const double y = b.as_double(0);
          return Value::number(x + y);
        }
        if (e.name == "-") {
          if (a.kind() == Value::Kind::Int && b.kind() == Value::Kind::Int) {
            int64_t result;
            if (!checked_subtract(a.as_int(), b.as_int(), &result))
              fail(ctx_.line, "integer subtraction overflow");
            return Value::integer(result);
          }
          const double x = a.as_double(0);
          const double y = b.as_double(0);
          return Value::number(x - y);
        }
        fail(ctx_.line, "unsupported operator '" + e.name + "'");
      }
      case Expr::Tag::Compare: {
        const Value a = eval(*e.kids[0]);
        const Value b = eval(*e.kids[1]);
        const std::string& op = e.name;
        if (op == "==") return Value::boolean(a.equals(b));
        if (op == "!=") return Value::boolean(!a.equals(b));
        const bool a_num =
            a.kind() == Value::Kind::Int || a.kind() == Value::Kind::Double;
        const bool b_num =
            b.kind() == Value::Kind::Int || b.kind() == Value::Kind::Double;
        if (a_num && b_num) {
          const double x = a.as_double(0);
          const double y = b.as_double(0);
          if (op == "<") return Value::boolean(x < y);
          if (op == "<=") return Value::boolean(x <= y);
          if (op == ">") return Value::boolean(x > y);
          return Value::boolean(x >= y);
        }
        if (a.kind() == Value::Kind::String && b.kind() == Value::Kind::String) {
          const std::string& x = a.as_string();
          const std::string& y = b.as_string();
          if (op == "<") return Value::boolean(x < y);
          if (op == "<=") return Value::boolean(x <= y);
          if (op == ">") return Value::boolean(x > y);
          return Value::boolean(x >= y);
        }
        fail(ctx_.line, "ordering comparison needs numbers or strings");
      }
      case Expr::Tag::And: {
        // Python and/or return the operand, not a boolean.
        const Value a = eval(*e.kids[0]);
        return a.truthy() ? eval(*e.kids[1]) : a;
      }
      case Expr::Tag::Or: {
        const Value a = eval(*e.kids[0]);
        return a.truthy() ? a : eval(*e.kids[1]);
      }
      case Expr::Tag::Not:
        return Value::boolean(!eval(*e.kids[0]).truthy());
      case Expr::Tag::Test: {
        const Value v = eval(*e.kids[0]);
        bool r;
        if (e.name == "defined")
          r = v.is_defined();
        else if (e.name == "undefined")
          r = !v.is_defined();
        else if (e.name == "true")
          r = v.kind() == Value::Kind::Bool && v.truthy();
        else if (e.name == "false")
          r = v.kind() == Value::Kind::Bool && !v.truthy();
        else if (e.name == "none")
          r = v.kind() == Value::Kind::Null;
        else if (e.name == "string")
          r = v.kind() == Value::Kind::String;
        else if (e.name == "boolean")
          r = v.kind() == Value::Kind::Bool;
        else if (e.name == "integer")
          r = v.kind() == Value::Kind::Int;
        else if (e.name == "mapping")
          r = v.kind() == Value::Kind::Map;  // namespaces are not mappings
        else if (e.name == "sequence")
          r = v.kind() == Value::Kind::String || v.kind() == Value::Kind::List;  // Python truth: a str is a sequence, a map is not
        else  // iterable (strings, lists and maps — Python truth)
          r = v.kind() == Value::Kind::String || v.kind() == Value::Kind::List ||
              v.kind() == Value::Kind::Map;
        return Value::boolean(e.inverted ? !r : r);
      }
      case Expr::Tag::In: {
        const Value a = eval(*e.kids[0]);
        const Value b = eval(*e.kids[1]);
        bool r;
        if (a.kind() == Value::Kind::String && b.kind() == Value::Kind::String)
          r = b.as_string().find(a.as_string()) != std::string::npos;
        else if (b.kind() == Value::Kind::List) {
          r = false;
          for (const auto& item : b.as_list())
            if (item.equals(a)) {
              r = true;
              break;
            }
        } else if (b.kind() == Value::Kind::Map &&
                   a.kind() == Value::Kind::String) {
          r = b.get_attr(a.as_string()).is_defined();
        } else {
          fail(ctx_.line, "'in' needs string/string, or list/map containment");
        }
        return Value::boolean(e.inverted ? !r : r);
      }
    }
    fail(ctx_.line, "unhandled expression");
  }

  Flow exec(const std::vector<StmtPtr>& stmts, std::string* out) {
    DepthGuard guard(depth_, kRenderDepth, ctx_.line, "resource limit: render depth");
    for (const auto& s : stmts) {
      ctx_.line = s->line;
      step();
      switch (s->tag) {
        case Stmt::Tag::Text:
          emit(*out, s->text);
          break;
        case Stmt::Tag::Output:
          // Check a string before to_output_string() would copy it.
          if (Value value = eval(*s->expr); value.kind() == Value::Kind::String)
            emit(*out, value.as_string());
          else
            emit(*out, value.to_output_string());
          break;
        case Stmt::Tag::Set:
          if (!s->expr) {  // the block form: the body's render is the value
            // The body is a scope of its own, and a break in it ends the
            // enclosing loop before the name is assigned.
            std::string captured;
            push_scope(s->hoisted);
            const Flow f = exec(s->body, &captured);
            ctx_.stack.pop_back();
            if (f == Flow::Break) return f;
            ctx_.set(s->target, Value::string_value(std::move(captured)));
          } else if (s->target_attr.empty()) {
            ctx_.set(s->target, eval(*s->expr));
          } else {
            const Value* base = ctx_.find(s->target);
            if (!base || (base->kind() != Value::Kind::Namespace &&
                          base->kind() != Value::Kind::Map))
              fail(s->line,
                   "set target '" + s->target + "' is not a namespace");
            // Mutate through the shared object so every alias sees it.
            base->set_attr(s->target_attr, eval(*s->expr));
          }
          break;
        case Stmt::Tag::If: {
          if (eval(*s->expr).truthy()) {
            const Flow f = exec(s->body, out);
            if (f == Flow::Break) return f;
            break;
          }
          bool done = false;
          for (const auto& [cond, branch] : s->elifs) {
            if (eval(*cond).truthy()) {
              const Flow f = exec(branch, out);
              if (f == Flow::Break) return f;
              done = true;
              break;
            }
          }
          if (!done && !s->else_body.empty()) {
            const Flow f = exec(s->else_body, out);
            if (f == Flow::Break) return f;
          }
          break;
        }
        case Stmt::Tag::For: {
          const Value iter = eval(*s->expr);
          // Items: a list's elements or a map's KEYS (jinja iterates a
          // mapping by keys — the generic template's render_extra_keys).
          // The inline `if` filter drops items BEFORE the walk, so the loop
          // metadata and the body see the filtered sequence (the generic
          // template reads no loop.* inside a filtered loop).
          std::vector<const Value*> items;
          std::vector<Value> keys;  // storage for map-key iteration (reserved first)
          if (iter.kind() == Value::Kind::List) {
            for (const Value& it : iter.as_list()) items.push_back(&it);
          } else if (iter.kind() == Value::Kind::Map) {
            keys.reserve(iter.as_members()->size());
            for (const auto& m : *iter.as_members()) {
              keys.push_back(Value::string_value(m.first));
              items.push_back(&keys.back());
            }
          } else {
            fail(s->line, "for: cannot iterate a non-list");
          }
          if (s->filter) {
            std::vector<const Value*> kept;
            for (const Value* it : items) {
              ctx_.stack.emplace_back();
              Frame& fframe = *ctx_.stack.rbegin();
              const bool ftuple = s->names.size() == 2;
              if (ftuple) {
                if (it->kind() != Value::Kind::List || it->as_list().size() != 2)
                  fail(s->line, "for: tuple target needs 2-element items");
                fframe[s->names[0]] = it->as_list()[0];
                fframe[s->names[1]] = it->as_list()[1];
              } else {
                fframe[s->names[0]] = *it;
              }
              const bool keep = eval(*s->filter).truthy();
              ctx_.stack.pop_back();
              if (keep) kept.push_back(it);
            }
            items.swap(kept);
          }
          const bool tuple = s->names.size() == 2;
          for (size_t idx = 0; idx < items.size(); ++idx) {
            step();
            Frame& frame = push_scope(s->hoisted);
            if (tuple) {
              const Value& item = *items[idx];
              if (item.kind() != Value::Kind::List || item.as_list().size() != 2)
                fail(s->line, "for: tuple target needs 2-element items");
              frame[s->names[0]] = item.as_list()[0];
              frame[s->names[1]] = item.as_list()[1];
            } else {
              frame[s->names[0]] = *items[idx];
            }
            // Fresh loop metadata each iteration (index0/index/first/
            // last/length).
            Value::Members lm;
            lm.emplace_back("index0", Value::integer(static_cast<int64_t>(idx)));
            lm.emplace_back("index",
                            Value::integer(static_cast<int64_t>(idx) + 1));
            lm.emplace_back("first", Value::boolean(idx == 0));
            lm.emplace_back("last", Value::boolean(
                                        static_cast<int64_t>(idx) + 1 ==
                                        static_cast<int64_t>(items.size())));
            lm.emplace_back("length",
                            Value::integer(static_cast<int64_t>(items.size())));
            // previtem / nextitem: undefined at the ends.
            lm.emplace_back("previtem", idx > 0 ? *items[idx - 1] : Value());
            lm.emplace_back("nextitem",
                            idx + 1 < items.size() ? *items[idx + 1] : Value());
            frame["loop"] = Value::namespace_value(std::move(lm));
            const Flow f = exec(s->body, out);
            ctx_.stack.pop_back();
            if (f == Flow::Break) break;
          }
          break;
        }
        case Stmt::Tag::Macro:
          ctx_.set(s->macro->name, Value::macro_value(s->macro));
          break;
        case Stmt::Tag::Break:
          return Flow::Break;
        case Stmt::Tag::Generation: {
          // The body in a frame of its own: it reads every enclosing name,
          // and what it sets ends with the block (a namespace attribute is
          // shared storage and stays set).
          push_scope(s->hoisted);
          exec(s->body, out);
          ctx_.stack.pop_back();
          break;
        }
      }
    }
    return Flow::Next;
  }

  Ctx ctx_;
};

// Calls `f` with every name an expression reads. Every other tag's `name` is
// a member, filter or test name, never a variable; only its operands can
// read one.
template <typename F>
void each_name(const Expr& e, F&& f) {
  if (e.tag == Expr::Tag::Name) {
    f(e.name);
    return;
  }
  for (const ExprPtr& k : e.kids)
    if (k) each_name(*k, f);
  for (const auto& [key, v] : e.kwargs)
    if (v) each_name(*v, f);
}

// ---------------------------------------------------------------------------
// Which scope owns a name — resolved once at compile, from the syntax tree,
// as jinja2 does (idtracking.py). The top level, a for body, a macro body,
// the body of a block set and a generation block are each a scope. A scope
// that assigns a name keeps its own copy of it for its whole extent, and
// every scope nested in it reads that copy. How the copy starts follows the
// scope's own statements in order:
//   - a parameter (a loop variable, `loop`, a macro parameter) is bound;
//   - a name an enclosing scope mentions starts as that scope's value;
//   - a name the scope reads before it assigns it, or assigns only under an
//     `if`, starts as the global;
//   - any other name the scope assigns starts UNDEFINED and stays so until
//     the assignment runs.
// The last kind is what a lookup of "the frames assigned so far, then the
// globals" gets wrong: a nested scope that reads the name before the
// assignment would see the global, where the reference sees nothing.
// `hoisted` lists those names for each scope, and the renderer puts them in
// the scope's frame when it enters (push_scope; the top level's go in the
// root frame).
//
// A scope's own statements stop at a nested scope. Of a loop the parent
// reads the iterable, of a block set and a macro definition it assigns the
// name, and it sees nothing of their bodies or of a generation block. So
// one statement further down the parent decides how a nested scope reads a
// name: the parent is scanned whole before the scopes inside it.
// ---------------------------------------------------------------------------

struct Scope {
  const Scope* enclosing;
  std::unordered_set<std::string> names;  // the names this scope keeps a copy of
  std::vector<std::string> hoisted;       // of those, the ones that start undefined

  explicit Scope(const Scope* enclosing_scope = nullptr) : enclosing(enclosing_scope) {}

  bool knows(const std::string& name) const {
    for (const Scope* s = this; s; s = s->enclosing)
      if (s->names.count(name)) return true;
    return false;
  }
  void bind(const std::string& name) { names.insert(name); }
  void read(const std::string& name) {
    if (!knows(name)) names.insert(name);
  }
  void read(const Expr& e) {
    each_name(e, [this](const std::string& name) { read(name); });
  }
  // `conditional`: under an `if` of this scope, where the assignment may
  // not run, so the copy cannot start undefined.
  void assign(const std::string& name, bool conditional) {
    if (names.count(name)) return;
    const bool outer = enclosing && enclosing->knows(name);
    names.insert(name);
    if (!outer && !conditional) hoisted.push_back(name);
  }
};

void scan_scope(const std::vector<StmtPtr>& stmts, Scope& scope, bool conditional) {
  for (const StmtPtr& s : stmts) {
    switch (s->tag) {
      case Stmt::Tag::Text:
      case Stmt::Tag::Break:
      case Stmt::Tag::Generation:
        break;
      case Stmt::Tag::Output:
        scope.read(*s->expr);
        break;
      case Stmt::Tag::Set:
        if (s->expr) scope.read(*s->expr);  // the value, before the target
        if (s->target_attr.empty()) scope.assign(s->target, conditional);
        else scope.read(s->target);  // {% set ns.attr = value %} reads ns
        break;
      case Stmt::Tag::If:
        scope.read(*s->expr);
        scan_scope(s->body, scope, true);
        for (const auto& [cond, branch] : s->elifs) {
          scope.read(*cond);
          scan_scope(branch, scope, true);
        }
        scan_scope(s->else_body, scope, true);
        break;
      case Stmt::Tag::For:
        scope.read(*s->expr);  // the iterable; the filter and the body are the loop's
        break;
      case Stmt::Tag::Macro:
        scope.assign(s->macro->name, conditional);
        break;
    }
  }
}

void resolve_nested(std::vector<StmtPtr>& stmts, const Scope& scope);

// Resolves a scope from its statements, `scope` holding its parameters:
// its own statements first, then the scopes nested in them.
void resolve_scopes(std::vector<StmtPtr>& stmts, Scope& scope,
                    std::vector<std::string>& hoisted) {
  scan_scope(stmts, scope, false);
  hoisted = scope.hoisted;
  resolve_nested(stmts, scope);
}

void resolve_nested(std::vector<StmtPtr>& stmts, const Scope& scope) {
  for (StmtPtr& s : stmts) {
    switch (s->tag) {
      case Stmt::Tag::Text:
      case Stmt::Tag::Output:
      case Stmt::Tag::Break:
        break;
      case Stmt::Tag::If:
        resolve_nested(s->body, scope);
        for (auto& [cond, branch] : s->elifs) resolve_nested(branch, scope);
        resolve_nested(s->else_body, scope);
        break;
      case Stmt::Tag::Set:
        if (!s->expr) {  // the block form
          Scope body(&scope);
          resolve_scopes(s->body, body, s->hoisted);
        }
        break;
      case Stmt::Tag::Generation: {
        Scope body(&scope);
        resolve_scopes(s->body, body, s->hoisted);
        break;
      }
      case Stmt::Tag::For: {
        Scope body(&scope);
        body.bind("loop");
        for (const std::string& name : s->names) body.bind(name);
        resolve_scopes(s->body, body, s->hoisted);
        break;
      }
      case Stmt::Tag::Macro: {
        Scope body(&scope);
        for (const std::string& param : s->macro->params) body.bind(param);
        for (const ExprPtr& d : s->macro->defaults)
          if (d) body.read(*d);
        resolve_scopes(s->macro->body, body, s->macro->hoisted);
        break;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Which globals the program reads — ChatTemplate::reads, resolved once at
// compile. The service's knob gate must ask "can this render depend on the
// global", which is a question about the syntax tree: a search of the source
// text counts a {# comment #}, a word the template prints, an attribute
// (m.preserve_thinking), a loop variable or a {% set %} that shadows the
// global as a knob the template has, and every one of those is how a
// request's flag ends up silently ignored.
// ---------------------------------------------------------------------------

// `bound` names what the current scope already rebinds (a {% set %} target,
// a {% for %} target, a macro parameter, a name a scope owns from its first
// statement), which is what separates a read of the global from a read of a
// local with the same spelling.
void collect_name_reads(const Expr& e, const std::vector<std::string>& bound,
                        std::vector<std::string>& out) {
  each_name(e, [&](const std::string& name) {
    if (std::find(bound.begin(), bound.end(), name) == bound.end()) out.push_back(name);
  });
}

// `bound` and the names a scope owns from its first statement.
std::vector<std::string> with_hoisted(std::vector<std::string> bound,
                                      const std::vector<std::string>& hoisted) {
  bound.insert(bound.end(), hoisted.begin(), hoisted.end());
  return bound;
}

// `top`: the names the top level owns from its first statement, which hide
// the global of the same name from the whole program.
void collect_global_reads(const std::vector<StmtPtr>& body,
                          std::vector<std::string> bound,
                          const std::vector<std::string>& top,
                          std::vector<std::string>& out) {
  for (const StmtPtr& s : body) {
    if (!s) continue;
    switch (s->tag) {
      case Stmt::Tag::Text:
      case Stmt::Tag::Break:
        break;
      case Stmt::Tag::Output:
        collect_name_reads(*s->expr, bound, out);
        break;
      case Stmt::Tag::Set:
        if (s->expr) collect_name_reads(*s->expr, bound, out);
        else collect_global_reads(s->body, with_hoisted(bound, s->hoisted), top, out);  // the block form
        // From here down the scope, this name is the template's own.
        // (A {% set ns.attr = value %} target binds no name.)
        if (s->target_attr.empty()) bound.push_back(s->target);
        break;
      case Stmt::Tag::If:
        collect_name_reads(*s->expr, bound, out);
        collect_global_reads(s->body, bound, top, out);
        for (const auto& [cond, branch] : s->elifs) {
          collect_name_reads(*cond, bound, out);
          collect_global_reads(branch, bound, top, out);
        }
        collect_global_reads(s->else_body, bound, top, out);
        break;
      case Stmt::Tag::For: {
        collect_name_reads(*s->expr, bound, out);  // the iterable is the parent's
        std::vector<std::string> inner = bound;
        for (const std::string& n : s->names) inner.push_back(n);
        if (s->filter) collect_name_reads(*s->filter, inner, out);  // the loop's own
        collect_global_reads(s->body, with_hoisted(std::move(inner), s->hoisted), top, out);
        break;
      }
      case Stmt::Tag::Macro:
        if (s->macro) {
          // A macro closes over the root frame only (call_macro), so its
          // scope is its parameters and what it owns itself — not the
          // definition site's. What the top level owns is never the global.
          // A parameter's default is evaluated in that scope too.
          std::vector<std::string> inner = with_hoisted(top, s->macro->hoisted);
          for (const std::string& p : s->macro->params) inner.push_back(p);
          for (const ExprPtr& d : s->macro->defaults)
            if (d) collect_name_reads(*d, inner, out);
          collect_global_reads(s->macro->body, std::move(inner), top, out);
        }
        break;
      case Stmt::Tag::Generation:
        // The block's own bindings end with it (`bound` is this call's copy).
        collect_global_reads(s->body, with_hoisted(bound, s->hoisted), top, out);
        break;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// ChatTemplate
// ---------------------------------------------------------------------------

struct ChatTemplate::Impl {
  std::string source;
  uint64_t hash = 0;
  std::vector<StmtPtr> root;
  // The names the top level owns from its first statement (resolve_scopes).
  std::vector<std::string> hoisted;
  // Sorted, unique: every global the program can read (reads()'s table).
  std::vector<std::string> globals_read;
};

ChatTemplate::ChatTemplate(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
ChatTemplate::~ChatTemplate() = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;

ChatTemplate ChatTemplate::compile(std::string source) {
  if (source.size() > kSourceBytes) fail(1, "resource limit: source bytes");
  if (source.empty())
    throw std::runtime_error("chat-template: empty source");
  const std::vector<Tok> toks = lex(source);
  StmtParser parser(toks);
  static const char* kNone[] = {""};
  std::string ended;
  std::vector<StmtPtr> root = parser.parse_statements(kNone, 0, &ended);
  auto impl = std::make_unique<Impl>();
  impl->source = std::move(source);
  impl->hash = fnv1a64(impl->source.data(), impl->source.size());
  impl->root = std::move(root);
  Scope top;
  resolve_scopes(impl->root, top, impl->hoisted);
  collect_global_reads(impl->root, impl->hoisted, impl->hoisted, impl->globals_read);
  std::sort(impl->globals_read.begin(), impl->globals_read.end());
  impl->globals_read.erase(std::unique(impl->globals_read.begin(),
                                       impl->globals_read.end()),
                           impl->globals_read.end());
  return ChatTemplate(std::move(impl));
}

ChatTemplate ChatTemplate::load(const std::string& chat_template_path) {
  FILE* f = std::fopen(chat_template_path.c_str(), "rb");
  if (!f)
    throw std::runtime_error("chat-template: cannot open " +
                             chat_template_path);
  std::string data;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    if (n > kSourceBytes - data.size()) {
      std::fclose(f);
      fail(1, "resource limit: source bytes");
    }
    data.append(buf, n);
  }
  std::fclose(f);
  return compile(std::move(data));
}

std::string ChatTemplate::render(const Value& globals) const {
  const Value::Members* members = globals.as_members();
  if (!members)
    throw std::runtime_error("chat-template: render globals must be a map");
  Frame root;
  for (const auto& [k, v] : *members) root[k] = v;
  // A name the top level owns from its first statement hides the global of
  // the same name for the whole render.
  for (const std::string& name : impl_->hoisted) root[name] = Value();
  Renderer r;
  r.ctx_.root = &root;
  std::string out;
  out.reserve(4096);
  if (r.exec(impl_->root, &out) == Flow::Break)
    throw std::runtime_error("chat-template: 'break' outside of a loop");
  return out;
}

uint64_t ChatTemplate::source_hash() const { return impl_->hash; }

bool ChatTemplate::reads(std::string_view name) const {
  return std::binary_search(impl_->globals_read.begin(),
                            impl_->globals_read.end(), std::string(name));
}

}  // namespace dgpp::text
