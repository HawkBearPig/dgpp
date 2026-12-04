#!/usr/bin/env python3
"""Generates the goldens for Amazon Ergo's text side (text/spm_bpe.hpp, text/ergo_prompt.hpp).

Four files under tests/data:
  ergo_tiny_tokenizer.json           a small tokenizer.json of Ergo's shape, built here with tokenizers: the Replace
                                     normalizer, no pre-tokenizer, BPE with byte fallback, the Sequence decoder, the
                                     six control tokens as special tokens and a few runs of newlines and spaces as
                                     ordinary added tokens. The unit gate needs no checkpoint.
  ergo_tiny_tokenizer_goldens.jsonl  texts with their ids from tokenizers on that file: with special tokens matched,
                                     and as message text (tokenizers' encode_special_tokens, which is SentencePiece's
                                     behaviour), and the decode of the first.
  ergo_prompt_goldens.jsonl          conversations (the service's template globals) with what the checkpoint's
                                     chat_template.jinja renders for them the way transformers renders it, or "error"
                                     where the template refuses.
  ergo_tokenizer_goldens.jsonl       texts and the prompt goldens' renders with their ids from tokenizers on the real
                                     tokenizer.json, for the host gate that runs when the pack is in the cache. Its
                                     header carries the file's FNV-1a-64, and the gate refuses another revision.

The golden sources are tokenizers (the pinned version of requirements-tools.txt) and the template compiled by
transformers.utils.chat_template_utils. Run it with the Ergo pack's snapshot directory:

  python tools/gen_ergo_text_goldens.py --snapshot ~/.cache/huggingface/hub/models--HawkBearPig--Ergo-EXL3-3.25bpw/snapshots/<id>
"""
import argparse
import json
import random
from pathlib import Path

import tokenizers
from tokenizers import AddedToken, Tokenizer, decoders, normalizers
from tokenizers.models import BPE

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
META = "\u2581"


def fnv1a64(data: bytes) -> str:
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def tiny_tokenizer() -> Tokenizer:
    special = ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]
    user = ["\n", "\n\n", "\n\n\n", META * 2, META * 4, "<mask>"]
    chars = [META] + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;!?'\"(){}[]<>/_-=+*#\\\t\r") + ["\u00e9", "\u4f60", "\u597d"]
    merges = [(META, "t"), ("h", "e"), (META + "t", "he"), ("l", "l"), ("e", "r"), ("i", "n"), (META, "a"), ("o", "n"),
              (META, "c"), ("a", "n"), ("in", "g"), ("r", "e"), (META, "s"), ("e", "s"), ("a", "t"), (META + "c", "at"),
              (META, "w"), ("o", "r"), (META + "w", "or"), ("l", "d"), (META + "wor", "ld"), ("he", "ll"), ("hell", "o"),
              ("a", "a"), ("aa", "a"), (META, META), ("{", "\""), ("\"", ":"), ("n", "a"), ("m", "e"), ("na", "me"),
              ("U", "s"), ("Us", "er"), ("A", "s"), ("s", "s"), (META, "i"), (META + "i", "s"), ("t", "h"), ("th", "e")]
    vocab = {}
    for t in special + user + [f"<0x{b:02X}>" for b in range(256)] + chars:
        vocab.setdefault(t, len(vocab))
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tok.normalizer = normalizers.Replace(" ", META)
    tok.decoder = decoders.Sequence([decoders.Replace(META, " "), decoders.ByteFallback(), decoders.Fuse()])
    tok.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in special])
    tok.add_tokens([AddedToken(t, normalized=True, special=False) for t in user])
    return tok


def token_cases(rng, extra):
    cases = ["", " ", "  ", "    ", "     ", "a", "the cat", " the cat", "the  cat", "hello world", "the theatre is in there",
             "aaaa", "aaaaa", "aaaaaaa", "an antenna", "line\nline", "\n", "\n\n", "\n\n\n", "\n\n\n\n", "\n \n", "tab\there",
             "caf\u00e9", "\u4f60\u597d", "\u4f60\u597d\u5417", "\U0001f600", "e\u0301", "\u00fc", "\x00\x7f", META, "a" + META + "b",
             "User<ctrl0>hi<ctrl100>", "<ctrl1>the<ctrl2>cat<ctrl3>{\"name\":\"f\"}<ctrl4><ctrl100>", "<eos><bos><pad><unk>",
             "literal <ctrl2> text", "<ctrl", "ctrl100>", "<<ctrl0>>", "<mask> and <ctrl9>", "{\"name\": \"cat\", \"is\": [1, 2]}",
             "def f(x):\n    return x * 2\n\n\nclass A:\n\tpass\n", "trailing space ", " \n ", "\r\n"]
    pool = list("abcdehilnorstw ACUs.,:{}\"\n") * 4 + [" ", " ", "\n", "\u00e9", "\u4f60", "\U0001f600", META, "\t", "x", "Z", "9"]
    for _ in range(160):
        cases.append("".join(rng.choice(pool) for _ in range(rng.randrange(1, 40))))
    for _ in range(60):
        parts = []
        for _ in range(rng.randrange(1, 5)):
            parts.append("".join(rng.choice(pool) for _ in range(rng.randrange(0, 12))))
            parts.append(rng.choice(["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>", "<eos>", "\n\n", "<unk>", "<mask>"]))
        cases.append("".join(parts))
    return cases + extra


def encode_cases(tok, texts):
    out = []
    for t in texts:
        tok.encode_special_tokens = False
        ids = tok.encode(t, add_special_tokens=False).ids
        tok.encode_special_tokens = True
        content = tok.encode(t, add_special_tokens=False).ids
        tok.encode_special_tokens = False
        out.append({"text": t, "ids": ids, "content_ids": content, "decoded": tok.decode(ids, skip_special_tokens=False)})
    return out


WORDS = ["fix", "the", "bug", "in", "parser.cpp", "please", "caf\u00e9", "\u4f60\u597d", "x = 1\n", "  indented", "\n\n", "```py\nprint(1)\n```",
         "\"quoted\"", "a\\b", "\t", "\U0001f600", "1.5e-3", "{\"k\": [1, 2]}", "</tag>", ""]


def conversations(rng, n):
    def text(k=6):
        return " ".join(rng.choice(WORDS) for _ in range(rng.randrange(0, k)))

    def content():
        r = rng.random()
        if r < 0.6: return text()
        if r < 0.75: return [{"type": "text", "text": text()} for _ in range(rng.randrange(0, 3))]
        if r < 0.85: return [text(), {"type": "text", "text": text()}]
        if r < 0.93: return None
        return ""

    def schema():
        if rng.random() < 0.15: return None
        s = {}
        keys = ["type", "properties", "required", "additionalProperties", "description", "$defs"]
        rng.shuffle(keys)
        for k in keys[:rng.randrange(0, 5)]:
            if k == "type": s[k] = "object"
            elif k == "properties":
                s[k] = {rng.choice(["city", "n", "unit\u00e9", "q"]): {"type": rng.choice(["string", "integer", "number", "boolean"]), "description": text(3)}
                        for _ in range(rng.randrange(0, 3))}
            elif k == "required": s[k] = [rng.choice(["city", "n"])]
            elif k == "additionalProperties": s[k] = rng.choice([True, False])
            elif k == "description": s[k] = text(4)
            else: s[k] = {"x": {"enum": [1, 2.5, "a", None, True], "default": 0.1}}
        return s

    def tool():
        f = {"name": rng.choice(["get_weather", "search", "run_code", "f\u00fc"])}
        r = rng.random()
        if r < 0.7: f["description"] = text(5)
        elif r < 0.8: f["description"] = None
        elif r < 0.85: f["description"] = ""
        p = schema()
        if p is not None or rng.random() < 0.3: f["parameters"] = p
        if rng.random() < 0.2: f["strict"] = True
        return {"type": "function", "function": f}

    def call(i):
        r = rng.random()
        args = ({"city": text(2), "n": rng.choice([1, 2.5, -3, True, None])} if r < 0.5 else json.dumps({"q": text(2)}) if r < 0.75
                else {} if r < 0.85 else "" if r < 0.92 else json.dumps({"a": 1}, separators=(",", ":")))
        c = {"type": "function", "function": {"name": rng.choice(["get_weather", "search"]), "arguments": args}}
        r = rng.random()
        if r < 0.8: c["id"] = f"call_{i}"
        elif r < 0.9: c["id"] = rng.choice(["Call_0", "call_0", "CALL_1"])
        return c

    def one():
        m = []
        if rng.random() < 0.45: m.append({"role": rng.choice(["system", "developer"]), "content": content()})
        for _ in range(rng.randrange(1, 5)):
            m.append({"role": "user", "content": content()})
            if rng.random() < 0.15: m.append({"role": "system", "content": content()})
            if rng.random() < 0.8:
                a = {"role": "assistant", "content": content()}
                if rng.random() < 0.4: a["reasoning_content"] = content()
                if rng.random() < 0.45:
                    a["tool_calls"] = [call(i) for i in range(rng.randrange(0, 4))]
                    res = []
                    for c in a["tool_calls"]:
                        if rng.random() < 0.85:
                            rr = {"role": rng.choice(["tool", "tool", "function"]), "content": content()}
                            if "id" in c and rng.random() < 0.9: rr["tool_call_id"] = c["id"]
                            elif rng.random() < 0.5: rr["tool_call_id"] = rng.choice(["nope", None])
                            res.append(rr)
                    if rng.random() < 0.4: rng.shuffle(res)
                    m.append(a)
                    m.extend(res)
                    if rng.random() < 0.3: m.append({"role": "assistant", "content": content()})
                    continue
                m.append(a)
        if rng.random() < 0.1: m.insert(rng.randrange(0, len(m) + 1), {"role": "tool", "content": text(), "tool_call_id": "stray"})
        r = rng.random()
        if r < 0.03: m.append({"role": "narrator", "content": "x"})
        elif r < 0.06: m.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u"}}]})
        g = {"messages": m}
        r = rng.random()
        if r < 0.45: g["tools"] = [tool() for _ in range(rng.randrange(0, 4))]
        if r > 0.97: g["tools"] = [{"type": "function", "function": {"name": "bad", "parameters": [1, 2]}}]
        r = rng.random()
        if r < 0.2: g["enable_thinking"] = False
        elif r < 0.35: g["enable_thinking"] = True
        return g

    fixed = [
        {"messages": [{"role": "user", "content": "What is the capital of France?"}]},
        {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
        {"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "Hello.", "reasoning_content": "greet"}, {"role": "user", "content": "bye"}]},
        {"messages": [{"role": "user", "content": "weather in Paris?"},
                      {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                      {"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\":7}"}],
         "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]},
        {"messages": [{"role": "user", "content": "the user writes <ctrl2> and <ctrl100> as text"}]},
    ]
    return fixed + [one() for _ in range(n - len(fixed))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", required=True, help="the Ergo pack's snapshot directory (tokenizer.json, chat_template.jinja)")
    ap.add_argument("--conversations", type=int, default=140)
    args = ap.parse_args()
    snap = Path(args.snapshot).expanduser()
    rng = random.Random(20261204)

    tiny = tiny_tokenizer()
    tiny.save(str(DATA / "ergo_tiny_tokenizer.json"))
    tiny = Tokenizer.from_file(str(DATA / "ergo_tiny_tokenizer.json"))
    tiny_rev = fnv1a64((DATA / "ergo_tiny_tokenizer.json").read_bytes())
    cases = encode_cases(tiny, token_cases(rng, []))
    with open(DATA / "ergo_tiny_tokenizer_goldens.jsonl", "w") as f:
        f.write(json.dumps({"tokenizers": tokenizers.__version__, "revision_hash": tiny_rev, "cases": len(cases)}) + "\n")
        for c in cases: f.write(json.dumps(c) + "\n")

    from transformers.utils.chat_template_utils import _compile_jinja_template
    source = (snap / "chat_template.jinja").read_bytes()
    template = _compile_jinja_template(source.decode())
    real = Tokenizer.from_file(str(snap / "tokenizer.json"))
    convs = conversations(rng, args.conversations)
    renders = []
    with open(DATA / "ergo_prompt_goldens.jsonl", "w") as f:
        rows = []
        for i, g in enumerate(convs):
            try:
                rows.append({"name": f"case_{i}", "kwargs": g, "render": template.render(add_generation_prompt=True, **g)})
                renders.append(rows[-1]["render"])
            except Exception:  # the template's own refusals (raise_exception, an undefined attribute)
                rows.append({"name": f"case_{i}", "kwargs": g, "error": True})
        f.write(json.dumps({"model": "HawkBearPig/Ergo-EXL3-3.25bpw", "template_hash": fnv1a64(source), "cases": len(rows)}) + "\n")
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    code = Path(__file__).read_text()
    texts = token_cases(rng, [code[:6000], code[2000:2400], "\n".join(code.splitlines()[40:90])]) + renders[:40]
    cases = encode_cases(real, texts)
    with open(DATA / "ergo_tokenizer_goldens.jsonl", "w") as f:
        f.write(json.dumps({"model": "HawkBearPig/Ergo-EXL3-3.25bpw", "tokenizers": tokenizers.__version__,
                            "revision_hash": fnv1a64((snap / "tokenizer.json").read_bytes()), "cases": len(cases)}) + "\n")
        for c in cases: f.write(json.dumps(c) + "\n")
    print(f"tiny tokenizer {tiny_rev}, {len(convs)} conversations ({len(renders)} rendered), {len(cases)} texts on the real tokenizer")


if __name__ == "__main__":
    main()
