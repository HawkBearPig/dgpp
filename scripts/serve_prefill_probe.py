#!/usr/bin/env python3
"""Measure cold prefill through the serving endpoint on an otherwise idle server.

LEN is an approximate token count, calibrated from prepared GSM8K prose.
Each request has a distinct prefix; JSON records actual prompt/computed/cache
counts, engine prefill time and visible client TTFT. Use the same --tag and
--seed in matched fresh-server runs. --no-think disables reasoning when the
template supports that switch; otherwise the report records its default mode.

Usage: serve_prefill_probe.py HOST PORT LEN... [--repeat N] [--json-out FILE]
"""
import argparse
import hashlib
import http.client
import json
import math
import random
import statistics
import time
from pathlib import Path

from data_paths import data_dir, require_file
from bench_stream import GLIMMER_MODELS, probe_messages, read_completion


def get(host, port, path, *, timeout=60):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"GET {path}: HTTP {response.status}: {body[:1024]!r}")
        return json.loads(body)
    finally:
        conn.close()


def idle_metrics(host, port, timeout=0, completed_after=None):
    deadline = time.monotonic() + timeout
    while True:
        metrics = get(host, port, "/v1/metrics")["scheduler"]
        if (not metrics["active"] and not metrics["queued"] and
                (completed_after is None or metrics["prompts_prefilled"] > completed_after)):
            return metrics
        if time.monotonic() >= deadline:
            raise RuntimeError("prefill probe requires an otherwise idle server")
        # The SSE finish can arrive before the service publishes the retired
        # scheduler snapshot. Wait for that snapshot only after our request;
        # measured_prefill still rejects work from any intervening request.
        time.sleep(0.01)


def probe_nonce(model, tag, value):
    # Glimmer can attach to any common prefix of at least one KV block
    # inside a snapshot. A long deployment tag can span that first block.
    if not tag:
        return value
    return f"{value}-{tag}" if model in GLIMMER_MODELS else f"{tag}-{value}"


def prompt_prefix(nonce):
    return f"Reference {nonce}. Summarize the following in one sentence.\n\n"


def prompt_of(words, n_words, nonce, rng):
    if n_words > len(words):
        raise ValueError(f"prompt needs {n_words} words but dataset contains only {len(words)}")
    start = rng.randrange(0, max(1, len(words) - n_words - 1))
    return prompt_prefix(nonce) + " ".join(words[start:start + n_words])


UNSUPPORTED_THINKING_SWITCH = {"seen": False}


def ask(host, port, model, prompt, no_think=False):
    payload = {"model": model, "messages": probe_messages(model, prompt),
               "max_tokens": 1, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}}
    if no_think and not UNSUPPORTED_THINKING_SWITCH["seen"]:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    conn = http.client.HTTPConnection(host, port, timeout=1200)
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 400 and "chat_template_kwargs" in payload:
            # A template without this switch may reason always or adaptively
            # (MiniMax). The probe measures prefill alone; retry its default
            # mode and record that mode without claiming reasoning is off/on.
            body = response.read(2048)
            if b"enable_thinking" not in body:
                raise RuntimeError(f"HTTP 400: {body!r}")
            UNSUPPORTED_THINKING_SWITCH["seen"] = True
            conn.close()
            del payload["chat_template_kwargs"]
            conn = http.client.HTTPConnection(host, port, timeout=1200)
            t0 = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
        result = read_completion(response)
        ended = time.perf_counter()
    finally:
        conn.close()
    # A one-token completion may contain only an invisible special token.
    # Keep missing TTFT explicit; a role or finish event is not visible output.
    return {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "usage": result["usage"], "finish": result["finish"], "text": result["text"],
            "wall_ms": 1000 * (ended - t0),
            "ttft_ms": 1000 * (result["first"] - t0) if result["first"] is not None else None}


def calibrate_words(host, port, model, words, nonce, rng, no_think=False):
    """Measure wrapper/instruction overhead separately from the prose tokens."""
    prompt = prompt_of(words, 400, nonce, rng)
    before = idle_metrics(host, port)
    empty = ask(host, port, model, prompt_prefix(nonce), no_think)
    between = idle_metrics(host, port, timeout=5, completed_after=before["prompts_prefilled"])
    full = ask(host, port, model, prompt, no_think)
    idle_metrics(host, port, timeout=5, completed_after=between["prompts_prefilled"])
    overhead = empty["usage"]["prompt_tokens"]
    per_word = (full["usage"]["prompt_tokens"] - overhead) / 400
    if overhead <= 0 or not math.isfinite(per_word) or per_word <= 0:
        raise RuntimeError("invalid token-to-word calibration")
    return {"calibration": full, "calibration_empty": empty,
            "prompt_overhead_tokens": overhead, "tokens_per_word": per_word}


def measured_prefill(before, after, response):
    computed = after["prompt_tokens_computed"] - before["prompt_tokens_computed"]
    milliseconds = after["prefill_ms"] - before["prefill_ms"]
    usage = response["usage"]
    prompt = usage["prompt_tokens"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if after["prompts_prefilled"] - before["prompts_prefilled"] != 1 or computed != prompt - cached:
        raise RuntimeError("prefill metrics do not describe exactly this request; check concurrent traffic")
    if cached:
        raise RuntimeError(f"cold prefill probe attached {cached} tokens; use a new tag or fresh server")
    if computed <= 0 or not math.isfinite(milliseconds) or milliseconds <= 0:
        raise RuntimeError("prefill metrics did not report positive computed work")
    return {**response, "prompt_tokens": prompt, "cached_tokens": cached,
            "computed_tokens": computed, "prefill_ms": milliseconds,
            "prefill_ms_per_token": milliseconds / computed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("lengths", type=int, nargs="*", default=[512, 2048, 8192])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--model")
    parser.add_argument("--data", help="GSM8K JSONL file used as prompt text")
    parser.add_argument("--tag", default="", help="cold-prefix identifier, identical in matched fresh-server runs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--interval", type=float, default=0,
                        help="seconds between requests; use 1 to isolate requests in an nsys burst profile")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    if args.repeat < 1 or not args.lengths or any(n < 1 for n in args.lengths):
        parser.error("repeat count and prompt lengths must be positive")
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("interval must be finite and nonnegative")
    data_path = require_file(args.data or data_dir() / "gsm8k_test.jsonl")
    model = args.model or get(args.host, args.port, "/v1/models")["data"][0]["id"]
    words = []
    raw = data_path.read_bytes()
    for line in raw.splitlines():
        words.extend(json.loads(line)["question"].split())
    rng = random.Random(args.seed)
    def nonce(value):
        return probe_nonce(model, args.tag, value)
    calibration = calibrate_words(args.host, args.port, model, words, nonce("cal-0"), rng, args.no_think)
    tokens = calibration["calibration"]["usage"]["prompt_tokens"]
    per_word = calibration["tokens_per_word"]
    overhead = calibration["prompt_overhead_tokens"]
    print(f"[calibrate] 400 words -> {tokens} prompt tokens, {overhead} overhead "
          f"({per_word:.3f} tok/word)", flush=True)
    report = {"schema_version": 1, "model": model, "tag": args.tag, "seed": args.seed,
              "thinking": "server_default" if UNSUPPORTED_THINKING_SWITCH["seen"] else False if args.no_think else "server_default",
              "thinking_switch_unsupported": UNSUPPORTED_THINKING_SWITCH["seen"],
              "interval_s": args.interval,
              "data_sha256": hashlib.sha256(raw).hexdigest(), **calibration, "samples": []}
    for length in args.lengths:
        n_words = max(8, int((length - overhead) / per_word))
        samples = []
        for repeat in range(args.repeat):
            if args.interval:
                time.sleep(args.interval)
            prompt = prompt_of(words, n_words, nonce(f"n{length}-r{repeat}-{rng.randrange(1 << 30)}"), rng)
            before = idle_metrics(args.host, args.port)
            response = ask(args.host, args.port, model, prompt, args.no_think)
            after = idle_metrics(args.host, args.port, timeout=5, completed_after=before["prompts_prefilled"])
            sample = measured_prefill(before, after, response)
            sample.update(requested_tokens=length, repeat=repeat)
            samples.append(sample)
            report["samples"].append(sample)
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            ttft = f"{sample['ttft_ms']:.0f}" if sample["ttft_ms"] is not None else "missing"
            print(f"[n{length} r{repeat}] prompt {sample['prompt_tokens']} tok, computed {sample['computed_tokens']} "
                  f"in {sample['prefill_ms']:.0f} ms = {sample['prefill_ms_per_token']:.2f} ms/token; "
                  f"ttft {ttft} ms", flush=True)
        print(f"[n{length}] median: {statistics.median(s['prefill_ms_per_token'] for s in samples):.2f} ms/token; "
              f"prefill {statistics.median(s['prefill_ms'] for s in samples):.0f} ms; "
              f"wall {statistics.median(s['wall_ms'] for s in samples):.0f} ms", flush=True)


if __name__ == "__main__":
    main()
