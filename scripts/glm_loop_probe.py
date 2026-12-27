#!/usr/bin/env python3
"""Compare GLM-5.4 serving paths at fixed thinking-mode prefixes.

A diagnostic, not a throughput benchmark. Only compare the first prediction
at each prefix. Later free-running tokens need not share a history. The
legacy endpoint exposes truncated logprobs, insufficient for full KL.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


def prefixes(long):
    yield "arithmetic", "Compute 37 times 14."
    yield "code", "Write a Python function to reverse a list in place."
    yield "translation", "Translate into English: 明天我们去图书馆。"
    yield "recall", "Remember 79421. " + "red blue " * 75 + "Which number did I give you?"
    yield "debug", "Explain the mistake in this C loop: for (unsigned n=8; n>=0; --n) f(n);"
    if long:
        yield "sparse", "The access code is 4093. " + "west east " * 1120 + "Repeat the code."


def probe(base, long):
    with urlopen(base + "/v1/models", timeout=20) as response:
        model = json.load(response)["data"][0]["id"]
    for name, task in prefixes(long):
        prompt = "[gMASK]<sop><|user|>" + task + "<|assistant|><think>"
        body = dict(model=model, prompt=prompt, max_tokens=1, temperature=0, logprobs=5)
        req = Request(base + "/v1/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=900) as response:
            reply = json.load(response)
        choice = reply["choices"][0]
        lp = choice["logprobs"]
        value = lp["token_logprobs"][0]
        if not math.isfinite(value):
            raise ValueError(f"{name}: nonfinite log probability")
        yield dict(name=name, sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   usage=reply["usage"], top=lp["tokens"][0], lp=value,
                   alternatives=lp["top_logprobs"][0])


def compare(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Different or empty probe sets")
    matches = 0
    for left, right in zip(a, b):
        if (left["sha256"] != right["sha256"] or
                left["usage"]["prompt_tokens"] != right["usage"]["prompt_tokens"]):
            raise ValueError("Unmatched prompts")
        matches += left["top"] == right["top"]
        print(left["name"], repr(left["top"]), repr(right["top"]),
              f'logp {left["lp"]:.4f} {right["lp"]:.4f}')
    print(f"First predicted token text agrees on {matches}/{len(a)} prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://localhost:18080")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(*[[json.loads(line) for line in path.read_text().splitlines()]
                  for path in args.compare])
    else:
        for row in probe(args.base, args.long):
            print(json.dumps(row, ensure_ascii=False), flush=True)
