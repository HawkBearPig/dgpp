#!/usr/bin/env python3
"""Capture or check greedy GLM thinking continuations against a plain deployment."""
import argparse
import json
import math
from pathlib import Path

from glm_loop_quality import prompts, request


# Separate from the short prompts used by the offline depth study.
TRANSFER = {
    "patch": "A SQL migration added a nullable foreign key. Write a backwards compatible backfill in Python with batched updates and retries.",
    "json": "Select the next JSON tool request using tools ls(path), read(path), grep(pattern,root). Only the directory /project is known. Investigate failing tests in parser.py.",
    "types": "Review this TypeScript code for hidden bugs and give a patch: function sum(a:any[]){return a.reduce((x,y)=>x+y)}",
    "debug2": "The Linux daemon only leaks file descriptors under client disconnects. Describe a minimal reproducer and instrumentation.",
    "proof": "If x and y are integers and x²+y² is divisible by 3, prove that both x and y are divisible by 3.",
    "text": "Explain why a sunset looks red. Use simple language for a child and give an experiment.",
    "queue": "Design an asynchronous producer consumer queue with cancellation in Rust. Show code.",
    "test2": "A web server must correctly handle If-None-Match. Write tests for weak ETags and comma separated lists."
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--transfer", action="store_true", help="use the second set of thinking prompts")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--base", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2")
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--logprob-atol", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.logprob_atol) or args.logprob_atol < 0:
        parser.error("provide a nonnegative finite log probability tolerance")
    cases = dict(prompts(TRANSFER) if args.transfer else prompts())
    if args.record:
        if args.tokens < 1 or args.panel.exists():
            parser.error("need a positive length and a new output path")
        expected = None
    else:
        expected = json.loads(args.panel.read_text())
        if (expected["model"] != args.model or expected["prompts"] != cases or
                set(expected["outputs"]) != set(cases)):
            parser.error("reference panel mismatch")
        args.tokens = expected["tokens"]
    results = {}
    mismatches = []
    peak = 0.0
    total = 0
    for name, prompt in cases.items():
        lp, length = request(args.base, args.model, prompt, args.tokens)
        if not lp["tokens"] or len(lp["tokens"]) != len(lp["token_logprobs"]):
            raise RuntimeError(f"{name} missing output or log probabilities")
        if not all(math.isfinite(v) for v in lp["token_logprobs"]):
            raise RuntimeError(f"{name} has non-finite log probabilities")
        total += len(lp["tokens"])
        row = dict(length=length, tokens=lp["tokens"], logprobs=lp["token_logprobs"])
        results[name] = row
        if expected:
            ref = expected["outputs"][name]
            if ref["length"] != length:
                mismatches.append(f"{name} prompt length changed from {ref['length']} to {length}")
            if ref["tokens"] != row["tokens"]:
                index = next((i for i, (x, y) in enumerate(zip(ref["tokens"], row["tokens"])) if x != y),
                             min(len(ref["tokens"]), len(row["tokens"])))
                mismatches.append(f"{name} first changed token at index {index}")
            elif len(ref["logprobs"]) != len(row["logprobs"]):
                mismatches.append(f"{name} log probability count changed")
            else:
                delta = max(abs(a - b) for a, b in zip(ref["logprobs"], row["logprobs"]))
                peak = max(peak, delta)
                if delta > args.logprob_atol:
                    mismatches.append(f"{name} maximum log probability difference {delta:.7g}")
        print(name, len(row["tokens"]), flush=True)
    if args.record:
        with args.panel.open("x") as f:
            json.dump(dict(model=args.model, prompts=cases, tokens=args.tokens, outputs=results), f)
    if mismatches:
        raise SystemExit("Token, length or log probability mismatch\n" + "\n".join(mismatches))

    if expected:
        print(f"{total} matching tokens, maximum log probability difference {peak:.7g}")


if __name__ == "__main__":
    main()
