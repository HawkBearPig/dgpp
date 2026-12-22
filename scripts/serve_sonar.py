#!/usr/bin/env python3
"""Replay the greedy and cold source workloads of Spark-DS41F's 1221 TP4 suite.

Invoke through serve_campaign.py run --sonar-root PATH. The checkout supplies
the actual Sonar load generator, client, prompts and document generator.
DGPP supplies the tokenizer, idle fences, scheduler counters and cold checks.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import urllib.request

from serve_prefill_probe import ask, idle_metrics, measured_prefill
from timed_load import reconciled_metrics


SONAR_REVISION = "d430736ed3af6821bf131b711add441b155a8d68"
PROMPTS_SHA256 = "f5efd3d7a272672d9d039370d0a551ede96617e01ffde7d9a8fa17889cf1c7a0"
SIZES = (32768, 131072, 262144, 524288, 1000000)
METRICS = {k: f"dgpp_{k}_total" for k in ("generation_tokens", "prompts_prefilled", "decode_steps",
                                         "decode_step_seconds", "prefill_seconds", "prompt_tokens_cached")}


def check_checkout(root):
    if not (root / "sonar/load.py").is_file():
        raise SystemExit(f"no Sonar checkout at {root}")
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if rev != SONAR_REVISION:
        raise SystemExit(f"expected Sonar revision {SONAR_REVISION}, got {rev}")
    if subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--", "sonar"]):
        raise SystemExit(f"modified Sonar sources at {root}")
    return rev


def fetch_metrics(url, timeout=10):
    # DGPP serves JSON at /metrics and Prometheus text one level below.
    with urllib.request.urlopen(url + "/metrics/prometheus", timeout=timeout) as response:
        return response.read().decode()


def window_rates(run, tokens_at):
    """Use the same two boundaries for decode-step counters and client tokens."""
    start, end = run["window"]
    if not end > start or len(run["scrapes"]) < 2:
        raise RuntimeError("missing Sonar measurement boundaries")
    before, after = run["scrapes"][0], run["scrapes"][-1]
    delta = {key: after[key] - before[key] for key in METRICS}
    tokens = delta["generation_tokens"] - delta["prompts_prefilled"]
    if (not all(math.isfinite(v) and v >= 0 for v in delta.values()) or tokens <= 0 or
            delta["decode_step_seconds"] <= 0 or delta["prompt_tokens_cached"]):
        raise RuntimeError(f"invalid decode counters {delta}")
    delivered = sum(tokens_at(r, end) - tokens_at(r, start) for r in run["records"])
    return {"engine": delta, "decode_tokens_per_s": tokens / delta["decode_step_seconds"],
            "service_tokens_per_s": delivered / (end - start)}


def decode(args, concurrency, questions):
    from sonar import client, load

    workload = load.Load(concurrency=concurrency, warmup_s=60, duration_s=300, batches=10,
                         max_tokens=256, seed=0)
    url = f"http://{args.host}:{args.port}"
    body = {"ignore_eos": True, "chat_template_kwargs": {"thinking": False}}
    before = reconciled_metrics(args.host, args.port)
    with patch.object(load.prom, "fetch", fetch_metrics):
        run = load.run(url, args.model, questions, workload, vllm=False, extra_body=body, metrics=METRICS)
    records = run["records"]
    if run["rejected"] or not records or any(r["error"] or r["completion_tokens"] != 256 for r in records):
        raise RuntimeError("Sonar did not complete all requests at the fixed output length")
    after = reconciled_metrics(args.host, args.port, before, [{"tokens": 256} for _ in records])
    used = sum(r["prompt_tokens"] for r in records)
    if any(after[k] - before[k] != used for k in ("prompt_tokens", "prompt_tokens_computed")):
        raise RuntimeError("cached or unexpected prompt tokens in Sonar load")
    rates = window_rates(run, client.tokens_at)
    record = dict(run, **rates, workload=workload.describe(), extra_body=body, prompts_sha256=PROMPTS_SHA256)
    (args.out / f"c{concurrency}.json").write_text(json.dumps(record))
    print(f"C{concurrency} {rates}")


def cold(args, tokenizer):
    from sonar import prefill, prompts

    samples = []
    for repeat in range(3):
        for index, size in enumerate(SIZES):
            seed = 1000 * repeat + index
            text = prompts.source_text(size, seed)
            count = len(tokenizer.encode(text, add_special_tokens=False).ids)
            text = prompts.source_text(size, seed, chars_per_token=len(text) / count)
            before = idle_metrics(args.host, args.port, timeout=5)
            response = ask(args.host, args.port, args.model, text + "\n\n" + prefill.QUESTION)
            after = idle_metrics(args.host, args.port, timeout=5, completed_after=before["prompts_prefilled"])
            sample = measured_prefill(before, after, response)
            if sample["usage"]["completion_tokens"] != 1 or sample["ttft_ms"] is None:
                raise RuntimeError("missing first token in Sonar cold probe")
            samples.append(dict(sample, size=size, repeat=repeat))
            (args.out / "prefill.json").write_text(json.dumps(samples, indent=2))
            print(f"{size} repeat {repeat} computed {sample['computed_tokens']} in {sample['prefill_ms']:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("sonar_root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rev = check_checkout(args.sonar_root)
    sys.path.insert(0, str(args.sonar_root))
    from sonar import prompts
    from cluster_doctor import cache_root, cached_snapshot, checkpoint_text_asset
    from site_env import cache_environment
    from tokenizers import Tokenizer

    questions = prompts.default_prompts()
    if prompts.digest(questions) != PROMPTS_SHA256:
        parser.error("Sonar prompt set changed")
    snapshot = cached_snapshot(args.model, cache_root(cache_environment()))
    tokenizer = Tokenizer.from_file(str(checkpoint_text_asset(snapshot, "tokenizer.json")))
    args.out.mkdir()
    (args.out / "source.txt").write_text(f"Sonar {rev}\nPython {sys.version}\nModel {snapshot.name}\n")
    for concurrency in (1, 8):
        decode(args, concurrency, questions)
    cold(args, tokenizer)


if __name__ == "__main__":
    main()
