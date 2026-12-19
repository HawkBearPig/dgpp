#!/usr/bin/env python3
"""Diagnose a queued C8 change on two executables of one four-slot template.

Four prompt orders put each prompt in the first four twice.
Use the serving campaign for the actual benchmark. This client deliberately
orders submissions and measures the engine's decode steps for diagnosis.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import time

import serve_campaign
import serve_load
from bench_stream import check_class_output
import spark_serving as serving
import timed_load


BOOTS = ("reference-open", "candidate-a", "candidate-b", "reference-close")
ROTATIONS = (0, 4, 1, 5)
LIMIT = 256


def prompts(label, rotation):
    # The shipped campaign advances the prompt base by 1 + 2 + 4 before C8.
    pool = serve_load.CLASSES[label]
    group = [pool[(7 + i) % len(pool)] for i in range(8)]
    if len(set(group)) != 8:
        raise ValueError(f"{label}: need eight distinct prompts")
    return group[rotation:] + group[:rotation]


def wait_count(boot, count, clients):
    """Wait for the service to see this request before releasing the next."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if any(client.done() for client in clients):
            raise RuntimeError("a client ended before all eight requests were live")
        m = timed_load.get(boot.host, boot.port, "/v1/metrics", timeout=5)["scheduler"]
        if m["active"] + m["queued"] > count:
            raise RuntimeError("unexpected traffic during ordered admissions")
        if m["active"] + m["queued"] == count:
            required_active = {1: 1, 8: 4}.get(count)
            if required_active is None or m["active"] == required_active:
                return [m["active"], m["queued"]]
        time.sleep(.003)
    raise RuntimeError(f"did not observe the expected service counts after request {count}")


def probe(boot, labels):
    phases = []
    for label in labels:
        for rotation in ROTATIONS:
            before = timed_load.reconciled_metrics(boot.host, boot.port)
            clients, replies, counts = [], [], []
            with ThreadPoolExecutor(max_workers=8) as pool:
                for prompt in prompts(label, rotation):
                    replies.append({})
                    clients.append(pool.submit(serve_load.stream_one, boot.host, boot.port, boot.cfg["model"],
                                               prompt, LIMIT, False, replies[-1], prompt_class=label))
                    counts.append(wait_count(boot, len(clients), clients))
                for client in clients:
                    client.result()
            if any(reply.get("error") for reply in replies):
                raise RuntimeError("incomplete response in queued probe")
            after = timed_load.reconciled_metrics(boot.host, boot.port, before, replies)
            engine = {k: after[k] - before[k] for k in timed_load.COUNTERS}
            phases.append(dict(label=label, rotation=rotation, counts=counts, requests=replies, engine=engine))
            serving.save(boot.d / "queue.json", phases)
            print(boot.d.name, label, rotation, engine["decode_steps"], "steps", flush=True)


def read_phases(phases, labels, model=None):
    if [(p["label"], p["rotation"]) for p in phases] != [(k, i) for k in labels for i in ROTATIONS]:
        raise ValueError("missing or reordered queue phases")
    outputs, cells = [], {}
    for p in phases:
        k, i, req, engine = p["label"], p["rotation"], p["requests"], p["engine"]
        expected = prompts(k, i)
        if len(req) != len(expected) or any(r.get("error") or r["status"] != 200 for r in req):
            raise ValueError("queued workload or request failed")
        for j, reply in enumerate(req):
            if reply.get("endpoint") == "/v1/completions":
                expected[j] = serve_load.completion_prompt(k, expected[j], model)
            check_class_output(k, reply)
        if [r["prompt_sha256"] for r in req] != [hashlib.sha256(v.encode()).hexdigest() for v in expected]:
            raise ValueError("queued workload or request failed")
        counts = p["counts"]
        if (list(map(sum, counts)) != list(range(1, 9)) or counts[0] != [1, 0] or counts[-1] != [4, 4]):
            raise ValueError("did not achieve four active and four queued")
        outputs.extend((r["tokens"], r["text"], r["finish"]) for r in req)
        tokens = serving.positive(sum(r["tokens"] - 1 for r in req))
        if engine["prompts_prefilled"] != 8 or tokens != engine["tokens_generated"] - 8:
            raise ValueError("unexpected queued token counts")
        cells[k, i] = dict(rate=1000 * tokens / serving.positive(engine["step_ms"]),
                           steps=serving.positive(engine["decode_steps"]), rows=serving.positive(engine["decode_rows"]))
    return serving.digest(outputs), cells


def compare(runs, labels):
    if len({r[0] for r in runs}) != 1 or len(runs) != len(BOOTS):
        raise ValueError("queued greedy transcripts differ or boots are missing")
    report = {}
    for label in labels:
        rows = []
        for rotation in ROTATIONS:
            cells = [r[1][label, rotation] for r in runs]
            left, a, b, right = [cell["rate"] for cell in cells]
            change = 100 * ((a + b) / (left + right) - 1)
            rows.append(dict(rotation=rotation, gain_pct=change, boots=cells,
                             same_work=len({(v["steps"], v["rows"]) for v in cells}) == 1))
        report[label] = dict(median_gain_pct=statistics.median(row["gain_pct"] for row in rows), orders=rows)
    return report


def search(args):
    cfg = serve_campaign.deployment_from(args.config, args.port)
    if cfg["engine"]["max_concurrency"] != 4 or cfg["engine"].get("profiling", "off") != "off":
        raise ValueError("expected an uninstrumented four-slot deployment")
    if len(set(args.classes)) != len(args.classes):
        raise ValueError("specify each class once")
    for label in args.classes:
        prompts(label, 0)
    if not (args.review or args.run):
        print(f"{len(BOOTS)} boots, {len(args.classes) * len(ROTATIONS)} ordered C8 phases each, {LIMIT} output tokens per request")
        return
    if args.run:
        args.out.mkdir(parents=True, exist_ok=False)
    runs, identities = [], {}
    for name in BOOTS:
        kind = name.split("-")[0]
        binary = args.reference_bin if kind == "reference" else args.bin
        directory = args.out.resolve() / name
        if args.run:
            serving.measure(directory, cfg, binary.resolve(), args.classes, client=probe)
        identity = serving.read_world(directory, cfg)
        if identities.setdefault(kind, identity) != identity:
            raise ValueError(f"{kind} executable or source changed")
        runs.append(read_phases(serving.load(directory / "queue.json"), args.classes, cfg["model"]))
    result = dict(binaries=identities, boots=BOOTS, comparison=compare(runs, args.classes))
    if args.run:
        serving.save(args.out / "audit.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--reference-bin", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=list(serve_load.CLASSES), required=True)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", action="store_true", help="requires a reserved, idle cluster")
    group.add_argument("--review", action="store_true", help="read existing results offline")
    args = parser.parse_args()
    try:
        search(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
