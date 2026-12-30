"""Construct disjoint GLM chat windows, excluding shared 48-token runs."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


def encode(tokenizer, record):
    messages = record["messages"]
    for message in messages:
        message["content"] = message.get("content") or ""
        for call in message.get("tool_calls") or []:
            func = call.get("function", call)
            args = func.get("arguments") or {}
            func["arguments"] = json.loads(args) if isinstance(args, str) else args
    tools = record.get("tools") or None
    if isinstance(tools, str):
        tools = json.loads(tools)
    return tokenizer.apply_chat_template(messages, tools=tools, return_dict=False)


def shingles(ids):
    data = np.asarray(ids, dtype="<i4").tobytes()
    return {hash(data[i : i + 192]) for i in range(0, len(data) - 191, 4)}


def main(output="panels.pt", *, development_prefixes=None, rich=False):
    from segments import masks, role_masks

    label = role_masks if rich else masks

    tok = AutoTokenizer.from_pretrained("bf16", local_files_only=True)
    rng = random.Random(54)
    panels = {}
    anchored = []
    labels = {}
    excluded = set()
    sources = sorted(Path("data").glob("*.jsonl"))
    assert len(sources) == 11
    records = {}
    for source in sources:
        lines = source.read_bytes().splitlines()[:-1]
        rng.shuffle(lines)
        records[source.stem] = iter(lines)
    for split, counts in [("test", (4, 8)), ("dev", (2, 4))]:
        rows = []
        labels[split] = []
        seen = set()
        for kind, lines in records.items():
            for length, count in zip((8192, 2048), counts):
                for line in lines:
                    try:
                        ids = encode(tok, json.loads(line))
                    except (ValueError, TypeError, KeyError):
                        continue
                    if len(ids) < length:
                        continue
                    start = rng.randrange(len(ids) - length + 1)
                    window = ids[start : start + length]
                    runs = shingles(window)
                    if not excluded.isdisjoint(runs):
                        continue
                    rows.append((kind, torch.tensor(window)))
                    labels[split].append(
                        label(torch.tensor(ids))[start : start + length].clone()
                    )
                    if split == "dev":
                        if development_prefixes is not None:
                            development_prefixes.append(
                                torch.tensor(ids[: start + length])
                            )
                        anchored.append((kind, torch.tensor(ids[:length])))
                    seen.update(runs)
                    count -= 1
                    if not count:
                        break
                if count:
                    print("shortfall", split, kind, length, count)
            print(split, kind, len(rows), flush=True)
        excluded.update(seen)
        assert len(rows) >= sum(counts) * 8
        panels[split] = rows
        digest = hashlib.sha256()
        for _, ids in rows:
            digest.update(ids.numpy().tobytes())
        print(split, sum(len(t) for _, t in rows), digest.hexdigest(), flush=True)
    panels["anchored"] = anchored
    panels["labels"] = labels
    torch.save(panels, output)


if __name__ == "__main__":
    main()
