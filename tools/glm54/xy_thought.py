"""Restore the original reasoning while keeping the 40 answer suffixes identical."""

import argparse
import json
from pathlib import Path

import torch
from pack import Pack
from stream import run
from xy_reader import Xylolabs
from xy_reverse import ROOT


def prepare():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bf16", local_files_only=True)
    d = torch.load(ROOT / "text.pt", weights_only=True)[:40]
    idx = {tuple(t.tolist()): i for i, (_, t) in enumerate(d)}
    out = {}
    for j, line in enumerate(
        Path("data/instruction.jsonl").read_bytes().splitlines()[:-1]
    ):
        ms = json.loads(line)["messages"]
        msgs = [
            {
                "role": m["role"],
                "content": (m.get("content") or "").split("</think>")[-1],
            }
            for m in ms
        ]
        ids = tok.apply_chat_template(msgs, return_dict=False)
        k = tuple(ids[:512])
        if k not in idx:
            continue
        t = tok.apply_chat_template(ms, return_dict=False)
        b = ids.index(154842) + 1
        a = t.index(154842) + 1
        assert ids[b:] == t[a:] and ids[: b - 1] == t[: b - 1]
        out[idx.pop(k)] = (j, a - b, b, torch.tensor(t[: 512 + a - b]))
        if not idx:
            break
    assert len(out) == 40
    torch.save(out, ROOT / "thought.pt")


def matched():
    data = torch.load(ROOT / "thought.pt", weights_only=True)
    orig = torch.load(ROOT / "text.pt", weights_only=True)[:40]
    rows = []
    for i, (k, ids) in enumerate(orig):
        _, n, b, t = data[i]
        assert n > 0 and t[b + n - 1] == 154842 and ids[b - 1] == 154842
        assert torch.equal(t[: b - 1], ids[: b - 1]) and torch.equal(
            t[b + n :], ids[b:]
        )
        rows.append((k, t))
    assert sum(len(t) for _, t in rows) == 124404
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["prepare", "teacher", "ours", "xy"])
    arm = p.parse_args().arm
    if arm == "prepare":
        prepare()
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        opts = {}
        if arm == "xy":
            pack = Xylolabs()
            opts.update(packed=pack, read_top=pack.top)
        elif arm == "ours":
            opts.update(packed=Pack(Path("baseline4")))
        run(matched(), ROOT / ("thought-" + arm), resident=True, **opts)
