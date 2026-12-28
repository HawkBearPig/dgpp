#!/usr/bin/env python3
"""Compare next-token predictions on identical GLM-5.4 thinking prefixes.

Build the panel once with the checkpoint serving path and replay it on
each variant. Use a loopback endpoint. JSONL records contain model text.
These are short engineering probes, not held-out BF16 quality scores.
"""
import argparse
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


TASKS = {
    "code": "Fix the race in a Python check-then-update cache. Show the lock scope.",
    "tool": "A file search tool accepts JSON keys query and path. Find 'class Cache' in src. Plan the call.",
    "math": "Compute 127 times 319 without a calculator and explain.",
    "debug": "An HTTP retry duplicates a payment. Explain the server-side fix.",
    "sql": "Find the second largest distinct salary in SQL. Handle ties.",
    "test": "Write a unit test for UTF-8 decoding across a buffer boundary.",
    "algorithm": "Explain how to find a cycle in a linked list in constant space.",
    "logic": "All red stones are smooth. A stone is rough. Can it be red?",
}


def request(base, model, prompt, count):
    body = dict(model=model, prompt=prompt, max_tokens=count, temperature=0, logprobs=5)
    req = Request(base + "/v1/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    return result["choices"][0]["logprobs"], result["usage"]["prompt_tokens"]


def prompts(tasks=None):
    if tasks is None:
        tasks = TASKS
    for name, task in tasks.items():
        yield name, "[gMASK]<sop><|user|>" + task + "<|assistant|><think>"


def build(base, model):
    for name, prompt in prompts():
        lp, _ = request(base, model, prompt, 32)
        for i, token in enumerate(lp["tokens"]):
            if i % 4 == 0:
                yield {"name": name, "step": i, "prompt": prompt}
            prompt += token


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("inconsistent panel size")
    hits = exact = 0
    changes = []
    for old, new in zip(a, b):
        if any(old[k] != new[k] for k in ("name", "step", "prompt", "length")):
            raise ValueError("mismatched prefixes")
        hits += old["top"] == new["top"]
        exact += old["alts"] == new["alts"]
        # Only probability differences for displayed alternatives.
        # The omitted tail is unknown, so this cannot estimate full KL.
        for token in old["alts"].keys() & new["alts"].keys():
            changes.append(abs(math.exp(old["alts"][token]) - math.exp(new["alts"][token])))
        if old["top"] != new["top"]:
            print(old["name"], old["step"], repr(old["top"]), repr(new["top"]))
    print(f"Top text agreement {hits}/{len(a)}, identical displayed alternatives {exact}/{len(a)}")
    if changes:
        print(f"Mean absolute probability change over {len(changes)} common entries {sum(changes)/len(changes):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://localhost:18080")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--decode", action="store_true",
                       help="record greedy trajectories, compare output files with cmp")
    modes.add_argument("--replay", type=Path)
    modes.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(*map(load, args.compare))
    else:
        with urlopen(args.base + "/v1/models", timeout=20) as response:
            model = json.load(response)["data"][0]["id"]
        if args.decode:
            for task, prompt in prompts():
                lp, count = request(args.base, model, prompt, 48)
                print(json.dumps(dict(task=task, n=count, lp=lp)), flush=True)
            raise SystemExit(0)
        for row in load(args.replay) if args.replay else build(args.base, model):
            lp, length = request(args.base, model, row["prompt"], 1)
            row.update(length=length, top=lp["tokens"][0], alts=lp["top_logprobs"][0])
            print(json.dumps(row, ensure_ascii=False), flush=True)
