"""Separate long terminal sessions, excluding every task from the calibration pool."""

import hashlib
from pathlib import Path

import torch
from native_calibration import TOKENIZER_SHA, template
from nemotron_pool import records
from tokenizers import Tokenizer


def main():
    t = Path("tokenizer.json")
    assert hashlib.sha256(t.read_bytes()).hexdigest() == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(t))
    tmpl = template(Path("chat_template.jinja"))
    used = {k for _, k, _ in torch.load("terminal.pt", weights_only=True)}
    rows = []
    for i, r in enumerate(records("terminal")):
        k = hashlib.sha256(r["task"].encode()).hexdigest()
        if k in used or not r["enable_thinking"]:
            continue
        ms = []
        best = None
        for m in r["conversations"]:
            ms.append(m)
            if m["role"] != "assistant":
                continue
            x = m["content"]
            if (
                "</think>" not in x
                or not x.split("</think>")[0].replace("<think>", "").strip()
            ):
                break
            text = tmpl.render(messages=ms, tools=None, add_generation_prompt=False)
            ids = tok.encode(text, add_special_tokens=False).ids
            if len(ids) > 16384:
                break
            if len(ids) > 12288:
                best = ids
        if best:
            rows.append((i, k, torch.tensor(best)))
            used.add(k)
        if len(rows) == 10:
            break
    assert len(rows) == 10
    print([len(t) for _, _, t in rows])
    torch.save(rows, "long.pt")


if __name__ == "__main__":
    main()
