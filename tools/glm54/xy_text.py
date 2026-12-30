"""Reconstruct the chat and Korean/code panel design on disjoint public samples."""

import hashlib
import json
import re
from pathlib import Path

import torch
from panels import shingles
from stream import run
from transformers import AutoTokenizer
from verify import training
from xy_reverse import ROOT


def prepare():
    import duckdb

    tok = AutoTokenizer.from_pretrained("bf16", local_files_only=True)

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    forbidden = set()
    panel = torch.load("panels.pt", weights_only=True)
    for _, t in training() + panel["test"] + panel["dev"]:
        forbidden.update(shingles(t))

    def collect(name, source, count):
        out = []
        for ids in source:
            if len(ids) < 512:
                continue
            t = torch.tensor(ids[:512])
            runs = shingles(t)
            if not forbidden.isdisjoint(runs):
                continue
            forbidden.update(runs)
            out.append((name, t))
            if len(out) == count:
                break
        print(name, len(out), flush=True)
        assert len(out) == count
        return out

    def records(name):
        for line in Path(f"data/{name}.jsonl").read_bytes().splitlines()[:-1]:
            yield json.loads(line)["messages"]

    def chat():
        for ms in records("instruction"):
            msgs = [
                {
                    "role": m["role"],
                    "content": (m.get("content") or "").split("</think>")[-1],
                }
                for m in ms
                if m["role"] in ("system", "user", "assistant")
            ]
            raw = tok.apply_chat_template(msgs, tokenize=False)
            if "<think></think>" not in raw:
                continue
            ids = encode(raw)
            if 154828 in ids[:450]:
                yield ids

    def code(name):
        for ms in records(name):
            for m in ms:
                if m["role"] == "assistant":
                    for block in re.findall(
                        r"```[^\n]*\n(.*?)```", m.get("content") or "", re.DOTALL
                    ):
                        if len(block) > 800:
                            yield encode(block)

    texts = duckdb.sql(
        "select text from read_parquet('audit/ko.parquet') where length(text)>1400 limit 150"
    ).fetchall()
    rows = (
        collect("chat", chat(), 40)
        + collect("korean", (encode(t[0]) for t in texts), 20)
        + collect("cpp", code("cpp"), 10)
        + collect("python", code("python"), 10)
    )
    torch.save(rows, ROOT / "text.pt")
    (ROOT / "text.json").write_text(
        json.dumps(
            [(k, hashlib.sha256(t.numpy().tobytes()).hexdigest()) for k, t in rows],
            indent=2,
        )
    )
    return rows


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = prepare()
    run(rows, ROOT / "text-teacher", resident=True)
