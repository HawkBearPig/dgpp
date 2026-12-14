#!/usr/bin/env python3
"""Score next-token distributions on fixed continuations with perturbed KV storage."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from data_paths import data_dir, require_file
from site_env import ROOT


def cases(checkpoint, steps):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(require_file(checkpoint / "tokenizer.json")))

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def examples(filename, fields):
        with require_file(data_dir() / filename).open() as f:
            return "\n\n".join("\n".join(row[k] for k in fields)
                               for row in map(json.loads, f))

    math_ids = tokens(examples("gsm8k_test.jsonl", ("question", "answer")))
    python_ids = tokens(examples("HumanEval.jsonl", ("prompt", "canonical_solution")))
    docs = tokens((ROOT / "docs/benchmarks.md").read_text())
    cpp = tokens((ROOT / "src/engine/session_model.hpp").read_text())
    # Cross the first seal boundary after several unchanged predictions.
    yield "control", 352, 33, 1, docs[-385:]
    for name, ids, long_size in (("math", math_ids, 8192), ("python", python_ids, 8192),
                                 ("prose", docs, 16384), ("cpp", cpp, 16384)):
        for start, n in ((0, 3584), (4096, long_size)):
            yield f"{name}-{n}", n, steps + 1, int(name == "math" and n == 3584), ids[start:start+n+steps+1]


def inputs(checkpoint, steps):
    lines = []
    for name, n, m, repeat, ids in cases(checkpoint, steps):
        if len(ids) != n + m:
            raise ValueError(f"insufficient tokens for {name}")
        lines.append(" ".join(map(str, [name, n, m, repeat, *ids])))
    return ("\n".join(lines) + "\n").encode()


def report(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("no measurements")
    for r in rows:
        if not all(math.isfinite(float(v)) for k, v in r.items() if k not in ("case", "codec")):
            raise ValueError(f"nonfinite result in {r['case']}")
        if float(r["kl"]) < -1e-10 or (int(r["compressed"]) == 0 and float(r["kl"]) != 0):
            raise ValueError(f"failed control in {r['case']}")

    print("case            codec           n   mean KL    p95 KL    max KL   agree   flips  max loss   ΔNLL")
    cases_seen = list(dict.fromkeys(r["case"] for r in rows if r["case"] != "control"))
    for case in [*cases_seen, "overall"]:
        group = [r for r in rows if r["case"] != "control" and case in ("overall", r["case"])]
        baseline = None
        for codec in ("rotated_bf16", "fp8", "fp8_middle", "seal4"):
            subset = [r for r in group if r["codec"] == codec]
            keys = [(r["case"], r["prefix"], r["bf16_id"], r["bf16_nll"]) for r in subset]
            if not keys or (baseline is not None and keys != baseline):
                raise ValueError(f"unpaired measurements in {case}")
            baseline = keys
            n = len(subset)
            kl = sorted(float(r["kl"]) for r in subset)
            flips = sum(r["bf16_id"] != r["id"] for r in subset)
            loss = max(float(r["loss"]) for r in subset)
            dnll = statistics.mean(float(r["nll"]) - float(r["bf16_nll"]) for r in subset)
            print(f"{case:<15} {codec:<12} {n:4d} {statistics.mean(kl):9.6f} "
                  f"{kl[math.ceil(.95*n)-1]:9.6f} {max(kl):9.6f} "
                  f"{1-flips/n:7.2%} {flips:7d} {loss:9.4f} {dnll:+.5f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="per-position CSV file")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--binary", type=Path, default=ROOT / "build/inkling2_kv_quality")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if not args.report_only:
        if not args.checkpoint or not 1 <= args.steps <= 512:
            p.error("provide --checkpoint and 1 to 512 steps")
        data = inputs(args.checkpoint, args.steps)
        print("Input SHA256", hashlib.sha256(data).hexdigest(), file=sys.stderr)
        print("Binary SHA256", hashlib.sha256(args.binary.read_bytes()).hexdigest(), file=sys.stderr)
        subprocess.run([args.binary, args.checkpoint, args.output], input=data, check=True)
    report(args.output)


if __name__ == "__main__":
    main()
