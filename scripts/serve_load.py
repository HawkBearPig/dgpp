#!/usr/bin/env python3
"""Measure decode throughput at fixed concurrency against dgpp-serve.

Each phase sends concurrent streaming requests with distinct long-answer
prompts. Requests are greedy with thinking disabled unless overridden.
The report includes usage token counts, time to first visible output and
client update pace, plus request-wall throughput and the explicitly named
legacy output-span rate. SSE updates can carry several tokens.

Use --classes to run separate sweeps for prose, code, JSON, math and chat.
On a server without a thinking switch, default class sweeps use text
completion for visible answers. Qwen4 and Avifenesh 1214 also use Python
completion for the code class. Hy4.1-flash and Ling 3.3 Flash use chat
with a code-first instruction. --think retains the original chat prompt.
Use --temperature to measure sampled requests.

    serve_load.py HOST PORT [--concurrency 1,2,4] [--max-tokens 320] [--think]
                            [--classes prose,code,json,math,chat] [--temperature T]
"""


import argparse
import hashlib
import http.client
import json
import math
import os
import sys
import threading
import time
import statistics
from datetime import datetime
from bench_stream import GLIMMER_MODELS, check_class_output, read_completion, phase_metrics

PYTHON_COMPLETION_MODELS = (
    "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw",
    "Qwen4-35B-A3B",
)

PYTHON_CODE_FIRST_MODELS = (
    "tencent/Hy4.1-flash",
    "RadixArk/Hy4.1-flash-NVFP4",
    "Xylolabs/Ling-3.3-flash-NVFP4",
)

PROMPTS = [
    "Write a detailed technical essay of at least 800 words on how a paged key-value cache works in a "
    "transformer inference engine, covering block tables, eviction, prefix sharing and the trade-offs "
    "against a contiguous cache. Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on speculative decoding with a draft model: "
    "the verify pass, acceptance rules, why throughput rises, when it falls, and the memory bandwidth "
    "argument. Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on tensor parallelism across several GPUs "
    "connected by RDMA: sharding the weights, the all-reduce at each block boundary, the latency budget "
    "per step and the failure modes. Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on 4-bit weight quantization for large "
    "mixture-of-experts models: block scales, the accuracy cost, the kernels needed and how to validate "
    "the result. Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on CUDA graphs for decode steps: capture, "
    "replay, what they save, the constraints on the kernels inside them and how to debug a bad capture. "
    "Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on the RoCE fabric of a small GPU cluster: "
    "queue pairs, incast drops, pacing, and how to measure whether the network or the GPU bounds a step. "
    "Use section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on the request scheduler of an inference "
    "server: admission, the KV budget, round-robin decode, cancellation and fairness under load. Use "
    "section headings and full paragraphs.",
    "Write a detailed technical essay of at least 800 words on tokenizers for large language models: "
    "byte-level BPE, pre-tokenization, special tokens, chat templates and the pitfalls of a mismatch "
    "between training and serving. Use section headings and full paragraphs.",
]

# The per-class corpus. Prompt 0 of every class is the same TEXT as that class in
# scripts/fabric_mtp_classes.sh, which has been the project's class corpus since
# 2026-09-05 and produced every published per-class table — so a concurrency-1
# phase here is comparable to those numbers rather than to a fresh set of words.
# Prompts 1..3 are of the same kind and exist only because a phase at
# concurrency c needs c distinct prompts: repeating one would share a decode
# path and attach to the prefix cache, and neither is what a class costs under
# load. check_corpus() below re-reads the shell script and fails if prompt 0 has
# drifted from it.
CLASSES = {
    "prose": [
        "Write a long, detailed history of the Roman Republic from its founding to the rise of "
        "Augustus, one era per paragraph.",
        "Write a long, detailed history of the Hanseatic League from its founding to its dissolution, "
        "one era per paragraph.",
        "Write a long, detailed history of the silk trade in Lyon from its arrival to its decline, "
        "one era per paragraph.",
        "Write a long, detailed history of the Dutch water boards from their origin to the present, "
        "one era per paragraph.",
    ],
    "code": [
        "Write a Python module that parses an OpenAI-style SSE stream of chat completion chunks into "
        "a single message object, with type hints, docstrings, and a small set of unit tests using "
        "pytest.",
        "Write a Python module implementing an LRU cache with a byte budget and per-entry sizes, with "
        "type hints, docstrings, and a small set of unit tests using pytest.",
        "Write a Python module that reads a safetensors header and reports each tensor's name, dtype "
        "and shape, with type hints, docstrings, and a small set of unit tests using pytest.",
        "Write a Python module implementing a token bucket rate limiter usable from several threads, "
        "with type hints, docstrings, and a small set of unit tests using pytest.",
    ],
    "json": [
        "Return a JSON array of 25 objects, each with the fields country, capital, "
        "population_millions and currency, for 25 different countries. Output only the JSON.",
        "Return a JSON array of 25 objects, each with the fields city, country, population_millions "
        "and founded_year, for 25 different cities. Output only the JSON.",
        "Return a JSON array of 25 objects, each with the fields element, symbol, atomic_number and "
        "group, for 25 different chemical elements. Output only the JSON.",
        "Return a JSON array of 25 objects, each with the fields river, continent, length_km and "
        "mouth, for 25 different rivers. Output only the JSON.",
    ],
    "math": [
        "A train leaves city A at 60 km/h and another leaves city B, 450 km away, at 90 km/h toward "
        "it 30 minutes later. Work out step by step when and where they meet, then generalize the "
        "formula and check it with two other examples.",
        "A cistern is filled by two pipes in 12 and 18 minutes and emptied by a third in 24. Work out "
        "step by step how long it takes to fill, then generalize the formula and check it with two "
        "other examples.",
        "Find the area between the curves y = x^2 and y = 2x + 3. Work it out step by step, then "
        "generalize the method and check it with two other pairs of curves.",
        "A bag holds 7 red and 5 blue balls and three are drawn without replacement. Work out step by "
        "step the probability of exactly two red, then generalize the formula and check it with two "
        "other bags.",
    ],
    "chat": [
        "Explain, in a few paragraphs, why a CUDA graph replay can be faster than launching the same "
        "kernels eagerly, and what it costs.",
        "Explain, in a few paragraphs, why a paged key-value cache beats a contiguous one for a "
        "serving engine, and what it costs.",
        "Explain, in a few paragraphs, why tensor parallelism needs an all-reduce at each block "
        "boundary, and what bounds the step.",
        "Explain, in a few paragraphs, why 4-bit weight quantization helps a memory-bound decode "
        "step, and where the accuracy goes.",
    ],
}

# Extra independent tasks for C6..C16. The original first four prompts and
# their rotation remain unchanged; wider phases must never repeat a prompt.
_EXTRA_TOPICS = {
    "prose": ["the Venetian Republic", "the development of printing", "the history of public libraries",
              "the rise of radio", "the development of railways", "the history of navigation",
              "the development of refrigeration", "the history of astronomy", "the development of bridges",
              "the history of postal systems", "the development of public parks", "the history of photography"],
    "code": ["a CSV reader with quoted fields", "a bounded thread-safe queue", "a trie with prefix search",
             "a streaming SHA-256 file verifier", "a topological sorter with cycle detection",
             "a retry loop with exponential backoff", "a command-line arithmetic parser",
             "a merge of sorted iterators", "a JSON Lines validator", "a sliding-window moving average",
             "a scheduler for periodic callbacks", "a filesystem path normalization function"],
    "json": ["books with title, author and publication_year", "planets and moons with name, parent and radius_km",
             "instruments with name, family and description", "languages with name, family and writing_system",
             "mountains with name, continent and height_m", "foods with name, origin and ingredients",
             "trees with name, habitat and leaf_type", "museums with name, city and specialty",
             "programming languages with name, year and paradigm", "algorithms with name, purpose and complexity",
             "sports with name, team_size and equipment", "space missions with name, year and destination"],
    "math": ["the sum of squares of the first n integers", "compound interest with monthly deposits",
             "the expected rolls until the first six", "a geometric series with ratio 2/3",
             "the derivative of x^x", "the volume of a cone from integration",
             "Bayes' rule for a test with 95 percent sensitivity", "the Euclidean algorithm for 1071 and 462",
             "the roots of x^3 - 6x^2 + 11x - 6", "counting paths on a 6 by 8 grid",
             "the variance of a binomial random variable", "the optimal dimensions of a fixed-volume cylinder"],
    "chat": ["prefix-cache eviction", "CPU cache coherence", "TCP congestion control", "floating-point rounding",
             "database write-ahead logs", "consistent hashing", "GPU shared memory", "memory mapping",
             "sparse matrix multiplication", "distributed consensus", "B-tree indexes", "backpressure in streams"],
}
_EXTRA_TEMPLATES = {
    "prose": "For {topic}, write a long detailed history, organized by era in full paragraphs.",
    "code": "Implement {topic} in a Python module, with type hints, docstrings and pytest tests.",
    "json": "List 25 different {topic} as a JSON array. Output only the JSON.",
    "math": "Explain and derive {topic} step by step, then work through two numerical examples and verify them.",
    "chat": "Explain {topic} in several detailed paragraphs, with examples, tradeoffs and practical applications.",
}
for _name, _topics in _EXTRA_TOPICS.items():
    CLASSES[_name].extend(_EXTRA_TEMPLATES[_name].format(topic=topic) for topic in _topics)
PROMPTS.extend(CLASSES["chat"][4:12])


def check_corpus():
    """Prompt 0 of each class must still be fabric_mtp_classes.sh's prompt."""
    import re as _re
    sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fabric_mtp_classes.sh")
    try:
        with open(sh) as source:
            text = source.read()
    except OSError:
        return  # run from outside the tree: nothing to check against
    fab = dict(_re.findall(r'^P\[(\w+)\]="(.*)"$', text, _re.M))
    for name, prompts in CLASSES.items():
        want = fab.get(name)
        if want is not None and prompts[0] != want:
            raise SystemExit(
                f"class {name!r} prompt 0 has drifted from fabric_mtp_classes.sh; "
                "the per-class numbers would not be comparable to the published tables")

def served_model(host, port):
    conn = http.client.HTTPConnection(host, port, timeout=30)
    conn.request("GET", "/v1/models")
    data = json.loads(conn.getresponse().read().decode())
    conn.close()
    ids = [m["id"] for m in data.get("data", [])]
    if not ids:
        raise SystemExit(f"no model served at {host}:{port}: {data}")
    return ids[0]


def completion_prompt(prompt_class, task, model=None):
    """Keep the task in prefill. The model must generate the entire answer."""
    nano = model == "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    if prompt_class == "code":
        if nano:
            # The parser task can spend the entire budget on operator tables.
            task += " Start with a function or class definition immediately after the imports."
        return f'"""{task}"""\n\nfrom __future__ import annotations\n\n'
    glm54 = model in ("Xylolabs/GLM-5.4-EXL3-3.0bpw", "HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2")
    if glm54 and prompt_class == "math":
        # A generic response heading can elicit a private reasoning turn.
        # Ask for a worked example and leave the entire solution to generate.
        return ("Write a textbook worked example of at least 500 words. Give the complete mathematical "
                f"solution directly, including all steps and checks.\n\n## Problem\n{task}\n\n## Worked solution\n\n")
    if (nano or glm54) and prompt_class == "chat":
        # A question/answer pair can lead to a second question within the cap.
        return ("Write a detailed technical article of at least 500 words. Use section headings and full "
                f"paragraphs.\n\n{task}\n\n## Detailed explanation\n\n")
    if nano and prompt_class in ("prose", "math"):
        # Markdown headings invite another task or a grading rubric. Use
        # Mistral's literal delimiters and start at the visible answer.
        return f"[INST]{task}\n\nWrite at least 500 words.[/INST][THINK][/THINK]"
    if model in GLIMMER_MODELS and prompt_class in ("prose", "math", "chat"):
        # Complete a visible answer in the checkpoint's own turn format.
        # A generic Markdown heading can lead Glimmer to repeat the task.
        return (f"<|begin_of_text|><|start|>user<|message|>{task}\n\n"
                "Write at least 500 words.<|eot|><|start|>assistant to=user<|message|>")
    # Leave even the opening bracket to the model for the JSON workload.
    # Ask for a long response so short answers don't run into a new task.
    header = "### Response\n```json\n" if prompt_class == "json" else "### Response (at least 500 words)\n"
    return f"### Instruction\n{task}\n\n{header}"


def stream_one(host, port, model, prompt, max_tokens, think, out, temperature=0, on_update=None, *,
               capture_request=False, prompt_class=None):
    try:
        _stream_one(host, port, model, prompt, max_tokens, think, out, temperature, on_update,
                    capture_request=capture_request, prompt_class=prompt_class)
    except Exception as error:
        out["error"] = str(error)


def _stream_one(host, port, model, prompt, max_tokens, think, out, temperature, on_update=None, *,
                capture_request=False, prompt_class=None):
    # These models can spend 256 chat tokens on an introduction and imports.
    # Keep the entire answer in generation and hash the actual request.
    if not think and prompt_class == "code" and model in PYTHON_CODE_FIRST_MODELS:
        prompt += " Output only Python code. Start with a function or class definition immediately after any imports."
    endpoint = "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # These models can spend the entire chat budget on documentation
    # and imports. Use the same Python prompt across all world sizes.
    if not think and prompt_class == "code" and model in PYTHON_COMPLETION_MODELS:
        endpoint = "/v1/completions"
        prompt = completion_prompt(prompt_class, prompt, model)
        del body["messages"]
        body["prompt"] = prompt
    elif not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    out["thinking"] = "server_default" if think else False
    out["thinking_switch_unsupported"] = False
    conn = http.client.HTTPConnection(host, port, timeout=900)
    t0 = time.perf_counter()
    try:
        conn.request("POST", endpoint, body=json.dumps(body),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status == 400 and "chat_template_kwargs" in body:
            # A missing switch may mean adaptive or always-on reasoning.
            # Retry only this named rejection and report the effective mode.
            error = resp.read(2048)
            if b"enable_thinking" not in error:
                raise RuntimeError(f"HTTP 400: {error!r}")
            out["thinking_switch_unsupported"] = True
            conn.close()
            body.pop("chat_template_kwargs", None)
            if prompt_class in CLASSES:
                # In a timed class the whole budget must go to visible output.
                # Keep unclassified chat probes on the original endpoint.
                endpoint = "/v1/completions"
                prompt = completion_prompt(prompt_class, prompt, model)
                del body["messages"]
                body["prompt"] = prompt
            else:
                out["thinking"] = "server_default"
            conn = http.client.HTTPConnection(host, port, timeout=900)
            t0 = time.perf_counter()
            conn.request("POST", endpoint, body=json.dumps(body),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
        if capture_request:
            out["request"] = body
        out.update(read_completion(resp, on_update=on_update))
    finally:
        conn.close()
    out["t0"] = t0
    out["endpoint"] = endpoint
    out["end"] = time.perf_counter()
    out["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()


def phase(host, port, model, c, max_tokens, think, prompt_base, prompts=None, temperature=0, label="", reports=None):
    prompts = prompts or PROMPTS
    prompt_class = label.strip() or "mixed"
    if c < 1 or c > len(prompts):
        raise ValueError(f"concurrency must be between 1 and {len(prompts)} distinct prompts")
    outs = [dict() for _ in range(c)]
    threads = []
    t_start = time.perf_counter()
    wall_start = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    for i in range(c):
        prompt = prompts[(prompt_base + i) % len(prompts)]
        th = threading.Thread(target=stream_one,
                              args=(host, port, model, prompt, max_tokens, think, outs[i], temperature),
                              kwargs={"prompt_class": prompt_class})
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    t_end = time.perf_counter()
    wall_end = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"== {label}concurrency {c}: {wall_start} .. {wall_end}  wall {t_end - t_start:.1f} s")
    metrics = phase_metrics(outs, t_start, t_end)
    for i, o in enumerate(outs):
        if prompt_class in CLASSES and not think:
            check_class_output(prompt_class, o, max_tokens)
        n = o["tokens"]
        pace = ((o["last"] - o["first"]) / (o["chunks"] - 1) * 1e3) if o["chunks"] > 1 else float("nan")
        ttft = (o["first"] - o["t0"]) * 1e3 if o["first"] else float("nan")
        print(f"   req {i}: status {o['status']} finish={o['finish']} tokens {n} chunks {o['chunks']} "
              f"ttft {ttft:.0f} ms  client update pace {pace:.2f} ms/update")
    legacy = metrics["legacy_output_span_tokens_per_s"]
    print(f"   aggregate wall: {metrics['completion_tokens']} tokens in {metrics['wall_s']:.2f} s "
          f"= {metrics['wall_tokens_per_s']:.2f} tok/s (prefill included)")
    print(f"   legacy output-span aggregate: {legacy if legacy is not None else 'unavailable'} tok/s "
          "(initial TTFT excluded; later admissions included)")
    if reports is not None:
        reports.append({"class": prompt_class, "concurrency": c,
                        "started_at": wall_start, "metrics": metrics, "requests": outs})
    return metrics["wall_tokens_per_s"]


def main(*, phase_runner=None, settle=None):
    # Counter-based clients can reconcile every request group, including warmup
    # and isolation, before starting the next measured phase.
    run_phase = phase if phase_runner is None else phase_runner
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--concurrency", default="1,2,4")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--repeat", type=int, default=1, help="repeat each phase with identical prompts; report medians")
    ap.add_argument("--json-out", help="write raw requests and explicitly scoped rates for regression comparisons")
    ap.add_argument("--think", action="store_true", help="use the server's default reasoning mode")
    ap.add_argument("--warm", type=int, default=1, help="warm requests before the phases")
    ap.add_argument("--isolation", type=int, default=0, metavar="C",
                    help="compare prompt 0 alone and beside C-1 others (C=2..16). "
                         "Text and token count must match. C=0 or 1 skips the check")
    ap.add_argument("--classes", default=None, metavar="LIST",
                    help="run the sweep once per class (prose,code,json,math,chat), each phase drawing "
                         "its prompts from that class alone; 'all' runs every class")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 (default) is greedy; a positive value samples, for the pace at the card's defaults")
    args = ap.parse_args()
    if not math.isfinite(args.temperature):
        ap.error("--temperature must be finite")
    cs = [int(x) for x in args.concurrency.split(",")]
    if (args.repeat < 1 or args.max_tokens < 1 or args.warm < 0 or not 0 <= args.isolation <= 16
            or any(c < 1 or c > 16 for c in cs)):
        ap.error("repeat/max-tokens must be positive; concurrency in [1, 16]; isolation in [0, 16]; warm >= 0")
    reports = []
    isolation = None
    def save():
        if args.json_out:
            requests = [r for phase in reports for r in phase["requests"]]
            modes = {r.get("thinking", "server_default" if args.think else False) for r in requests}
            effective = next(iter(modes)) if len(modes) == 1 else "mixed" if modes else "server_default" if args.think else False
            report = {"schema_version": 1, "model": model, "max_tokens": args.max_tokens,
                      "temperature": args.temperature, "thinking": effective,
                      "thinking_requested": "server_default" if args.think else False,
                      "thinking_switch_unsupported": any(r.get("thinking_switch_unsupported", False) for r in requests),
                      "phases": reports}
            if isolation is not None:
                report["isolation"] = isolation
            with open(args.json_out, "w") as output:
                json.dump(report, output, indent=2, allow_nan=False)
    if args.classes:
        check_corpus()
    model = served_model(args.host, args.port)
    print(f"model {model}")
    if settle is not None:
        settle(args.host, args.port, [])
    for w in range(args.warm):
        o = {}
        stream_one(args.host, args.port, model, PROMPTS[w % len(PROMPTS)], 64, args.think, o)
        if o.get("error"):
            raise RuntimeError(o["error"])
        if settle is not None:
            settle(args.host, args.port, [o])
        print(f"warm {w}: status {o['status']} tokens {o['tokens']}")
    if args.isolation > 1:
        alone = {}
        stream_one(args.host, args.port, model, PROMPTS[0], args.max_tokens, args.think, alone,
                   capture_request=True)
        if alone.get("error"):
            raise RuntimeError(alone["error"])
        if settle is not None:
            settle(args.host, args.port, [alone])
        outs = [dict() for _ in range(args.isolation)]
        threads = [threading.Thread(target=stream_one,
                                    args=(args.host, args.port, model, PROMPTS[i % len(PROMPTS)], args.max_tokens,
                                          args.think, outs[i]), kwargs={"capture_request": True})
                   for i in range(args.isolation)]
        for th in threads: th.start()
        for th in threads: th.join()
        for out in outs:
            if out.get("error"):
                raise RuntimeError(out["error"])
        a, b = alone["text"], outs[0]["text"]
        text_match = a == b
        token_count_match = alone["tokens"] == outs[0]["tokens"]
        same = text_match and token_count_match
        first_difference = None
        if not text_match:
            first_difference = next((i for i, (left, right) in enumerate(zip(a, b)) if left != right),
                                    min(len(a), len(b)))
        isolation = {"concurrency": args.isolation, "matched": same,
                     "text_match": text_match, "token_count_match": token_count_match,
                     "first_difference_char": first_difference,
                     "alone": alone, "batched": outs}
        # Keep diagnostic requests separate from measured throughput phases.
        # Persist before the failure exits, and retain this section on later saves.
        save()
        if settle is not None:
            try:
                settle(args.host, args.port, outs)
            except Exception as error:
                isolation["counter_reconciliation_error"] = str(error)
                save()
                raise
        print(f"== isolation: prompt 0 alone ({alone['tokens']} tokens) vs beside {args.isolation - 1} others "
              f"({outs[0]['tokens']} tokens): {'IDENTICAL' if same else 'DIFFERENT'}")
        if not same:
            if first_difference is not None:
                k = first_difference
                detail = f"   first difference at char {k}: alone {a[k:k+60]!r} | batched {b[k:k+60]!r}"
                encoding = sys.stdout.encoding or "utf-8"
                print(detail.encode(encoding, errors="backslashreplace").decode(encoding))
            if not token_count_match:
                print(f"   completion token counts differ: alone {alone['tokens']} | batched {outs[0]['tokens']}")
            raise SystemExit("transcript isolation failed")
    draw = "greedy" if args.temperature == 0 else f"sampled T={args.temperature}"
    if args.classes:
        names = list(CLASSES) if args.classes == "all" else args.classes.split(",")
        for n in names:
            if n not in CLASSES:
                raise SystemExit(f"unknown class {n!r}; known: {', '.join(CLASSES)}")
        table = {}
        for n in names:
            base = 0
            for c in cs:
                rates = [run_phase(args.host, args.port, model, c, args.max_tokens, args.think, base,
                               CLASSES[n], args.temperature, f"{n} ", reports) for _ in range(args.repeat)]
                table[(n, c)] = statistics.median(rates)
                base += c
                save()
        print(f"== per-class wall aggregate tokens/s (client wall time: prefill and queueing included — the engine's decode-only rate is timed_load's table), {draw}, max_tokens {args.max_tokens}")
        print("| class | " + " | ".join(f"c={c}" for c in cs) + " |")
        print("|---|" + "---|" * len(cs))
        for n in names:
            print(f"| {n} | " + " | ".join(f"{table[(n, c)]:.1f}" for c in cs) + " |")
        return
    base = 0
    summary = []
    for c in cs:
        rate = statistics.median(run_phase(args.host, args.port, model, c, args.max_tokens, args.think, base,
                                       None, args.temperature, reports=reports) for _ in range(args.repeat))
        summary.append((c, rate))
        base += c
        save()
    print(f"== summary (wall, {draw}): " + "  ".join(f"c={c}: {r:.1f} tok/s" for c, r in summary))


if __name__ == "__main__":
    main()
