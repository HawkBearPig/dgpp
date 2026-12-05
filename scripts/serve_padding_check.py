#!/usr/bin/env python3
"""Exercise odd decode concurrency on an idle server and count actual padded rows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event

from serve_load import CLASSES, served_model, stream_one
from timed_load import TimedLoad


def retired_neighbor(host, port, model, live, max_tokens):
    """Occupy a low slot before starting the longer requests, then retire it."""
    prompts = CLASSES["prose"]
    started = Event()
    results = [{} for _ in range(live + 1)]
    with ThreadPoolExecutor(max_workers=live + 1) as pool:
        def short():
            try:
                stream_one(host, port, model, prompts[live], max_tokens // 4, False,
                           results[live], on_update=lambda _: started.set())
            finally:
                started.set()
        first = pool.submit(short)
        if not started.wait(900):
            raise RuntimeError("first request did not start")
        futures = [pool.submit(stream_one, host, port, model, prompts[i], max_tokens,
                               False, results[i]) for i in range(live)]
        for future in [first, *futures]:
            future.result()
    for row in results:
        if row.get("error") or row.get("status") != 200 or not row.get("tokens"):
            raise RuntimeError(f"invalid retirement request: {row}")
    return results


def counters(before, after):
    b, a = before["decode_batch"], after["decode_batch"]
    return {key: a[key] - b[key] for key in ("replays", "rows", "padded_rows")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("--slots", type=int, required=True, help="deployment's max_concurrency")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if not 4 <= args.slots <= 16 or args.max_tokens < 8 or args.repeat < 1:
        parser.error("requires 4..16 slots, at least eight tokens and a positive repeat count")
    host, port = args.host, args.port
    model = served_model(host, port)
    load = TimedLoad()
    report = {"model": model, "slots": args.slots, "phases": [], "retirements": []}
    for c in (3, 5, 7):
        if c > args.slots:
            continue
        for rep in range(args.repeat):
            before = load.settle(host, port, [])
            load.phase(host, port, model, c, args.max_tokens, False, c * rep,
                       CLASSES["prose"], label="prose", reports=report["phases"])
            delta = counters(before, load.previous)
            report["phases"][-1]["decode_batch"] = delta
            print(f"C{c} repeat {rep + 1}: {delta['padded_rows']} padded rows", flush=True)
            args.json_out.write_text(json.dumps(report, indent=2))
        if c + 1 <= args.slots:
            before = load.settle(host, port, [])
            requests = retired_neighbor(host, port, model, c, args.max_tokens)
            delta = counters(before, load.settle(host, port, requests))
            report["retirements"].append({"long_requests": c, "short_requests": 1,
                                          "decode_batch": delta, "requests": requests})
            print(f"C{c + 1} with early retirement: {delta['padded_rows']} padded rows", flush=True)
            args.json_out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
