"""Create candidate native GLM sequences from pinned local NVIDIA subsets."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from native_calibration import TOKENIZER_SHA, template
from nemotron_audit import screen
from tokenizers import Tokenizer


def content(v):
    if isinstance(v, str):
        return v
    return "".join(t["text"] for t in v)


def pivot(r):
    p = r["responses_create_params"]
    tools = [{"type": "function", "function": t} for t in p["tools"]]
    names = {t["name"] for t in p["tools"]}
    messages = []
    thought = ""
    pending = set()
    for x in p["input"]:
        typ = x.get("type")
        role = x.get("role")
        if typ == "reasoning":
            if thought or pending:
                raise ValueError
            thought = content(x["summary"])
        elif typ == "function_call":
            f = {"name": x["name"], "arguments": json.loads(x["arguments"])}
            if f["name"] not in names or not isinstance(f["arguments"], dict):
                raise ValueError
            if thought:
                messages.append(
                    {"role": "assistant", "content": "", "reasoning_content": thought}
                )
                thought = ""
            a = messages[-1]
            if a["role"] != "assistant" or not a["reasoning_content"].strip():
                raise ValueError
            a.setdefault("tool_calls", []).append(
                {"id": x["call_id"], "type": "function", "function": f}
            )
            pending.add(x["call_id"])
        elif typ == "function_call_output":
            pending.remove(x["call_id"])
            messages.append(
                {
                    "role": "tool",
                    "content": content(x["output"]),
                    "tool_call_id": x["call_id"],
                }
            )
        elif role in ("assistant", "user", "system"):
            if pending:
                raise ValueError
            m = {"role": role, "content": content(x["content"])}
            if role == "assistant":
                if not thought.strip():
                    raise ValueError
                m["reasoning_content"] = thought
                thought = ""
            messages.append(m)
        else:
            raise ValueError
    ref = r["ref_message"]
    if (
        pending
        or thought
        or not ref["reasoning_content"].strip()
        or not any(m["role"] == "user" for m in messages)
    ):
        raise ValueError
    ref["content"] = ref.get("content") or ""
    for call in ref["tool_calls"]:
        f = call["function"]
        if isinstance(f["arguments"], str):
            f["arguments"] = json.loads(f["arguments"])
        if f["name"] not in names or not isinstance(f["arguments"], dict):
            raise ValueError
    if ref["tool_calls"][0]["function"]["name"] != r["expected_action"]["name"]:
        raise ValueError
    return messages + [ref], tools


def records(source):
    if source == "terminal":
        for batch in pq.ParquetFile("Terminal-Corpus.parquet").iter_batches(32):
            yield from batch.to_pylist()
    else:
        name = "SFT-Agentic-v2" if source == "agent" else "RL-Agentic-SWE-Pivot-v1"
        with open(name + ".jsonl") as stream:
            for line in stream:
                yield json.loads(line)


def main():
    path = Path("tokenizer.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(path))
    tmpl = template(Path("chat_template.jinja"))

    def render(ms, tools):
        text = tmpl.render(messages=ms, tools=tools, add_generation_prompt=False)
        if "<think></think>" in text:
            raise ValueError
        return torch.tensor(tok.encode(text, add_special_tokens=False).ids)

    for src, goal in [("agent", 3200000), ("terminal", 1300000), ("swe", 2400000)]:
        rows = []
        seen = set()
        total = 0
        fail = Counter()
        for i, r in enumerate(records(src)):
            try:
                if src == "agent":
                    if screen(r, tmpl) != "pass":
                        continue
                    ms, tools = r["messages"], r["tools"]
                    key = next(m["content"] for m in ms if m["role"] == "user")
                elif src == "terminal":
                    if not r["enable_thinking"]:
                        continue
                    key = r["task"]
                    ms = []
                    tools = None
                    for m in r["conversations"]:
                        if m["role"] == "assistant" and (
                            "</think>" not in m["content"]
                            or not m["content"]
                            .split("</think>")[0]
                            .replace("<think>", "")
                            .strip()
                        ):
                            break
                        ms.append(m)
                        if sum(len(x["content"]) for x in ms) > 40000:
                            break
                    while len(ms) >= 4 and (
                        ms[-1]["role"] != "assistant" or len(render(ms, None)) > 8192
                    ):
                        ms.pop()
                    if len(ms) < 4:
                        continue
                else:
                    key = r["metadata"]["instance_id"]
                    if len(json.dumps(r["responses_create_params"]["input"])) > 50000:
                        continue
                    ms, tools = pivot(r)
                if not key or key in seen:
                    continue
                ids = render(ms, tools)
                if not 256 <= len(ids) <= 8192:
                    continue
                if src != "terminal" and 154843 not in ids:
                    continue
                seen.add(key)
                rows.append((i, hashlib.sha256(key.encode()).hexdigest(), ids))
                total += len(ids)
                if total >= goal:
                    break
            except (
                KeyError,
                ValueError,
                TypeError,
                IndexError,
                AttributeError,
                StopIteration,
            ) as e:
                fail[type(e).__name__] += 1
        print(src, i, len(rows), total, fail, flush=True)
        torch.save(rows, src + ".pt")


if __name__ == "__main__":
    main()
