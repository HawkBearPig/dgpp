#!/usr/bin/env python3
"""Screen EXL3 serving policies on a reserved Spark cluster and audit held-out boots.

The default action prints a plan. --run starts isolated diagnostic worlds on
the bench port. It never stops a production world or installs a configuration.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

import serve_campaign as campaign
import site_env
import spark_tune


ROOT = Path(__file__).resolve().parents[1]
# A change in the peak slot count, precision, placement, draft model or pool
# would change the serving contract. These are search inputs, not outputs.
FIELDS = dict(attention="l2_prefetch_boundary_rate", ffn="l2_prefetch_ffn_rate",
              layer="l2_prefetch_layer_rate", boundary_mib="l2_prefetch_boundary_window_mib",
              up_stages="exl3_moe_up_stages", down_stages="exl3_moe_down_stages",
              wide_min_rows="exl3_moe_wide_min_rows")
BASE = dict(attention="light", ffn="light", layer="light", boundary_mib=20,
            up_stages=8, down_stages=8, wide_min_rows=65)
SCREEN = dict(classes="code,chat", live="1,4", lengths=[2048, 8192], steps=96, repeat=2, seed=21)
CHECK = dict(classes="math,json,prose", live="1,2,4", lengths=[512, 2048, 8192], steps=128, repeat=3, seed=79)
SCENARIOS = ("mixed_short", "mixed_long", "sustained_busy")


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def kernel_patch(policy):
    # When the attention rate changes the FFN would inherit it. Preserve
    # an independently selected FFN even if its value equals the old default.
    return {FIELDS[k]: v for k, v in policy.items()
            if v != BASE[k] or (k == "ffn" and policy.get("attention", BASE["attention"]) != v)}


def resident_alternatives(directory, cfg):
    """Transfer settings only. Never compare rates between the two harnesses."""
    identity = None
    for mode in ("prefetch", "exl3-slots", "decode", "exl3-groups"):
        path = directory / (mode + "-discover")
        actual, fixed, _ = spark_tune.sweep_metadata(path)
        if actual != mode or fixed[2][0] != cfg["model"] or (identity and fixed != identity):
            raise ValueError("resident sweep is from a different model, binary or set of fixed options")
        identity = fixed
        panel = spark_tune.summarize(path, cfg["world_size"], mode=mode)
        if not panel["discovery_rounds"] or panel["max_concurrency"] != cfg["engine"]["max_concurrency"]:
            raise ValueError("expected a discovery panel with matching serving capacity")
        first = True
        for row in panel["ranking"]:
            patch = kernel_patch(row["policy"])
            if patch and (first or row["best_at"]):
                yield patch
                first = False


def alternatives(cfg, resident=None):
    """Bounded screening design for the four-slot activation-exchange deployment."""
    e = cfg["engine"]
    if (cfg["world_size"] != 4 or e["max_concurrency"] != 4 or not e.get("ergo_activation_gather")
            or not e.get("decode_graph") or not e.get("dflash_model") or not e.get("mtp_schedule")
            or e.get("profiling", "off") != "off"):
        raise ValueError("expected the four-slot, four-rank EXL3 graph template with scheduled drafts and profiling off")
    if resident and any(e.get(FIELDS[k], v) != v for k, v in BASE.items()):
        raise ValueError("the resident grids assume the default EXL3 and prefetch controls")
    row = e["mtp_schedule_row_ms"]
    plans = [
        # Verify cost, available depths and the way a batch shares them.
        dict(mtp_schedule_row_ms=round(row * .75, 3)),
        dict(mtp_schedule_row_ms=round(row * 1.25, 3)),
        dict(mtp_schedule_min_depth=1),
        dict(mtp_schedule_options=6),
        dict(mtp_schedule_best_option=False),
        dict(mtp_schedule_per_request=False),
        dict(mtp_schedule_adapt=False),
        dict(mtp_schedule_options=3, mtp_schedule_row_ms=round(row * .75, 3)),
        # The deployed path derives about 28 Gb/s per queue pair and
        # keeps eight stripes in flight per lane on the two-port setup.
        dict(bulk_pace_gbps=24),
        dict(bulk_pace_gbps=31),
        dict(bulk_inflight=4),
        dict(bulk_pace_gbps=24, bulk_inflight=4),
        dict(prefill_chunk_tokens=1024, prefill_idle_floor_tokens=1024),
        dict(prefill_chunk_tokens=4096, prefill_idle_floor_tokens=4096),
        dict(l2_prefetch_merge=False),
        dict(l2_prefetch_form="lines"),
        dict(l2_prefetch_form="touch"),
        dict(l2_prefetch=False),
    ]
    if resident:
        plans.extend(resident_alternatives(resident, cfg))
    unique = []
    for patch in plans:
        if patch not in unique and e | patch != e:
            unique.append(patch)
    return unique


def probes(boot, phase):
    spec = SCREEN if phase == "screen" else CHECK
    out = boot.d
    common = [boot.host, boot.port]
    campaign.run(["python3", "scripts/timed_load.py", *common, "--concurrency", spec["live"],
                  "--classes", spec["classes"], "--repeat", spec["repeat"], "--max-tokens", spec["steps"],
                  "--json-out", out / "decode.json"], out / "decode.log", boot.env)
    campaign.run(["python3", "scripts/serve_prefill_probe.py", *common, *spec["lengths"],
                  "--repeat", spec["repeat"], "--no-think", "--tag", "spark-" + phase, "--seed", spec["seed"],
                  "--json-out", out / "prefill.json"], out / "prefill.log", boot.env)
    if phase == "check":
        campaign.run(["python3", "scripts/serve_admission_bench.py", "--url", f"http://{boot.host}:{boot.port}",
                      "--label", out.name, "--out", out / "mixed.json", "--scenarios", *SCENARIOS,
                      "--trials", "1", "--prompt-words", "2048", "--decode-tokens", "384", "--arrival-tokens", "64",
                      "--arrivals", "2", "--interval", "0.25"], out / "mixed.log", boot.env)


def counter_snapshot(boot, name):
    env = dict(boot.env, DGPP_CLUSTER_CONFIG=str(boot.config))
    return not campaign.run(["bash", "scripts/roce_counters.sh", "snapshot", "--world", boot.world_size],
                            boot.d / name, env, check=False, timeout=60)


def measure(directory, cfg, binary, phase):
    boot = campaign.Boot(directory, cfg, campaign.scoped_env(False), str(binary))
    try:
        boot.up()
        # An existing release may have been built from an earlier revision.
        with (boot.world / "serve_r0.log").open() as stream:
            line = stream.readline()
        rev = re.search(r"\(git ([a-f0-9]{7,40})\)", line)
        if not rev:
            raise ValueError(f"{directory}: no source revision reported by the server")
        revision = subprocess.check_output(["git", "rev-parse", "--verify", rev[1] + "^{commit}"],
                                           cwd=ROOT, text=True).strip()
        (directory / "source.txt").write_text(revision + "\n")
        before = counter_snapshot(boot, "roce-before.txt")
        probes(boot, phase)
        if counter_snapshot(boot, "roce-after.txt") and before:
            campaign.run(["python3", "scripts/roce_report.py", directory / "roce-before.txt", directory / "roce-after.txt"],
                         directory / "roce-delta.txt", boot.env, check=False)
        boot.status["ok"] = True
    finally:
        boot.down()
        if directory.exists():
            save(directory / "status.json", boot.status)


def positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("non-positive or non-finite measurement")
    return value


def read_boot(directory, cfg, phase):
    """Reject incomplete work, including a successful client on a bad world."""
    if load(directory / "deployment.json") != cfg or not load(directory / "status.json").get("ok"):
        raise ValueError(f"{directory}: bad deployment or incomplete boot")
    world = cfg["world_size"]
    sha = (directory / "binary.sha256").read_text().strip()
    source = (directory / "source.txt").read_text().strip()
    if not re.fullmatch("[a-f0-9]{64}", sha) or not re.fullmatch("[a-f0-9]{40}", source):
        raise ValueError("missing executable or source identity")
    for label in ("before", "after"):
        nodes = load(directory / f"nodes-{label}.json")
        if (len(nodes) != world or {n["rank"] for n in nodes} != set(range(world))
                or any(n["sha"] != sha or n["swap_kib"] for n in nodes)):
            raise ValueError(f"{directory}: swap, missing rank or wrong executable")
    ops = load(directory / "opstreams.json")
    if not ops["match"] or len(ops["hashes"]) != world or len(set(ops["hashes"].values())) != 1:
        raise ValueError(f"{directory}: rank operation streams disagree")
    spec = SCREEN if phase == "screen" else CHECK
    inputs, outputs = [], []
    rates, times = defaultdict(list), defaultdict(list)
    report = load(directory / "decode.json")
    expected = [(k, int(c)) for k in spec["classes"].split(",")
                for c in spec["live"].split(",") for _ in range(spec["repeat"])]
    if [(p["class"], p["concurrency"]) for p in report["phases"]] != expected:
        raise ValueError("missing decode phases")
    for p in report["phases"]:
        requests, c, engine = p["requests"], p["concurrency"], p["engine"]
        if len(requests) != c or any(r.get("error") or r["status"] != 200 for r in requests):
            raise ValueError("bad completion")
        tokens = sum(r["tokens"] - 1 for r in requests)
        if tokens != engine["decode_tokens"] or tokens <= 0:
            raise ValueError("client and engine decode counts disagree")
        inputs.extend(r["prompt_sha256"] for r in requests)
        outputs.extend((r["text"], r["tokens"], r["finish"]) for r in requests)
        rates[(p["class"], c)].append(1000 * tokens / positive(engine["step_ms"]))
    cold = load(directory / "prefill.json")
    if ([s["requested_tokens"] for s in cold["samples"]] !=
            [n for n in spec["lengths"] for _ in range(spec["repeat"])]):
        raise ValueError("missing prefill samples")
    inputs.append((cold["data_sha256"], cold["tag"], cold["seed"]))
    for sample in cold["samples"]:
        if (sample["usage"]["prompt_tokens_details"]["cached_tokens"] != 0 or
                sample["computed_tokens"] != sample["usage"]["prompt_tokens"]):
            raise ValueError("cold prompt was cached or partially measured")
        inputs.append(sample["computed_tokens"])
        times[sample["requested_tokens"]].append(positive(sample["prefill_ms"]) / 1000)
    mixed = {}
    if phase == "check":
        runs = load(directory / "mixed.json")["runs"]
        if [r["scenario"] for r in runs] != list(SCENARIOS):
            raise ValueError("missing mixed probes")
        for r in runs:
            if r["after"]["scheduler"]["mixed_steps"] <= r["before"]["scheduler"]["mixed_steps"]:
                raise ValueError("no concurrent prefill and decode")
            for req in r["requests"]:
                if req["usage"]["prompt_tokens_details"]["cached_tokens"]:
                    raise ValueError("mixed probe used cached prompt tokens")
                inputs.append(req["body_sha256"])
                name = req["name"]
                metric = "update_gap_max_s" if name == "decoder" else "ttft_s"
                mixed[(r["scenario"], name)] = positive(req[metric])
    def digest(x):
        return hashlib.sha256(json.dumps(x).encode()).hexdigest()
    return dict(sha=sha, source=source, inputs=digest(inputs), outputs=digest(outputs),
                rates=dict(rates), times=dict(times), mixed=mixed)


def aggregate(boot):
    # Each class gets the same weight at a given concurrency. Each cold
    # prompt size counts separately so a short win cannot hide a long loss.
    by_live = defaultdict(list)
    for (_, live), values in boot["rates"].items():
        by_live[live].append(statistics.median(values))
    return ({c: statistics.geometric_mean(v) for c, v in by_live.items()},
            {n: statistics.median(v) for n, v in boot["times"].items()})


def compatible(first, second, same_binary=True):
    if same_binary and (first["source"], first["sha"]) != (second["source"], second["sha"]):
        raise ValueError("candidate binary changed within the search")
    if first["inputs"] != second["inputs"]:
        raise ValueError("different workload or cold prompt lengths")
    return first["outputs"] == second["outputs"]


def screen(boots):
    """Blind ranking, with controls occupying ordinary positions in the data."""
    first = boots["start"]
    if not compatible(first, boots["end"]):
        raise ValueError("greedy control outputs changed between boots")
    rejected = [k for k, b in boots.items() if not compatible(first, b)]
    cells = {k: aggregate(b) for k, b in boots.items() if k not in rejected}
    # Combine visits to an identical configuration. Do not let the best
    # control visit by itself define discovery.
    cells["start"] = tuple({k: statistics.median([a[k], b[k]]) for k in a}
                           for a, b in zip(cells["start"], cells.pop("end")))
    ranks = []
    for key, (decode, prefill) in cells.items():
        losses = {c: 100 * (1 - v / max(row[0][c] for row in cells.values())) for c, v in decode.items()}
        costs = {n: 100 * (v / min(row[1][n] for row in cells.values()) - 1) for n, v in prefill.items()}
        ranks.append(dict(id=key, decode_loss=losses, prefill_loss=costs, decode=max(losses.values()),
                          prefill=max(costs.values()), fastest_at=[c for c, loss in losses.items() if not loss]))
    return sorted(ranks, key=lambda r: r["decode"]), rejected


def finalists(ranks, limit):
    """Reserve room for phase and concurrency specialists before filling by decode rank."""
    other = [row for row in ranks if row["id"] != "start"]
    if not other:
        return []
    queue = [other[0], min(other, key=lambda r: r["prefill"])]
    for c in sorted(other[0]["decode_loss"]):
        queue.extend(r for r in other if c in r["fastest_at"])
    return list(dict.fromkeys(r["id"] for r in queue + other))[:limit]


def evaluate(boot, before, after, *, same_binary=True):
    """Only paired, repeatable gains across a phase can justify a change."""
    if not compatible(before, after) or not compatible(before, boot, same_binary):
        return dict(eligible=False, reason="greedy transcript mismatch")
    gains, guards = {}, {}
    for group, larger, tolerance in (("rates", True, 1.), ("times", False, 3.)):
        rows = []
        for cell, values in boot[group].items():
            left, right = before[group][cell], after[group][cell]
            med = statistics.median
            a, b = med(left), med(right)
            best = max if larger else min
            direction = 1 if larger else -1
            def delta(x, y, sign=direction):
                return sign * 100 * (x / y - 1)
            spread = max(spark_tune.variation_pct(x) for x in (values, left, right))
            drift = 100 * (max(a, b) / min(a, b) - 1)
            floor = max(1., spread, drift)
            paired = [delta(x, best(y, z)) for x, y, z in zip(values, left, right)]
            gain = delta(med(values), best(a, b))
            wins = sum(x > floor for x in paired)
            rows.append(dict(cell=str(cell), gain_pct=gain, drift_pct=drift, floor_pct=floor, wins=wins,
                             passed=len(values) >= 3 and gain > floor and 2 * wins > len(values)))
        gains[group] = rows
        guards[group] = all(r["gain_pct"] >= -tolerance for r in rows)
    mixed = {str(k): 100 * (v / statistics.median((before["mixed"][k], after["mixed"][k])) - 1)
             for k, v in boot["mixed"].items()}
    # One mixed probe can veto but cannot provide evidence of speedup.
    guards["mixed"] = bool(mixed) and max(mixed.values()) <= 10.
    decode = all(row["passed"] for row in gains["rates"])
    prefill = all(row["passed"] for row in gains["times"])
    return dict(eligible=(decode or prefill) and all(guards.values()), decode=decode, prefill=prefill,
                guards=guards, gains=gains, mixed_change_pct=mixed)


def search(args):
    cfg = campaign.deployment_from(str(args.config), args.port)
    variants = alternatives(cfg, args.resident)
    patches = {f"p{i:02d}": v for i, v in enumerate(variants)}
    out = args.out.resolve()
    plan = dict(template=cfg, patches=patches, screen=SCREEN, check=CHECK, limit=args.finalists,
                reference=bool(args.reference_bin))
    if not args.run and not args.review:
        print(json.dumps(plan, indent=2))
        return
    if args.run and not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "plan.json", plan)
    elif load(out / "plan.json") != plan:
        raise ValueError("deployment, workload or candidate plan changed")

    def visit(phase, name):
        directory = out / (phase + "-" + name)
        config = {**cfg, "engine": cfg["engine"] | patches.get(name, {})}
        binary = args.reference_bin if name.startswith("production") else args.bin
        if args.run and not (args.resume and (directory / "status.json").exists()):
            measure(directory, config, binary.resolve(), phase)
        return read_boot(directory, config, phase)

    initial = {name: visit("screen", name) for name in ["start", *patches, "end"]}
    ranks, rejected = screen(initial)
    chosen = finalists(ranks, args.finalists)
    discovery = dict(ranking=ranks, rejected_transcripts=rejected, retest=chosen,
                     untested=[row["id"] for row in ranks if row["id"] in patches and row["id"] not in chosen])
    if args.run:
        save(out / "discovery.json", discovery)
    print("Discovery leaders", [r["id"] for r in ranks if r["decode"] == ranks[0]["decode"]], "retest", chosen)
    if args.reference_bin:
        prior = visit("check", "production-before")
    start = visit("check", "start")
    checked = {key: visit("check", key) for key in reversed(chosen)}
    end = visit("check", "end")
    if not compatible(start, end):
        raise ValueError("held-out control transcripts changed")
    if (start["sha"], start["source"]) != (initial["start"]["sha"], initial["start"]["source"]):
        raise ValueError("binary or source changed between screen and check")
    comparisons = {k: evaluate(b, start, end) for k, b in checked.items()}
    # A specialist earns a retest. A change still needs to improve the same
    # phase in discovery and on held-out classes.
    control = aggregate(initial["start"])
    closing = aggregate(initial["end"])
    passed = []
    for key, result in comparisons.items():
        if not result["eligible"]:
            continue
        point = aggregate(initial[key])
        target = 0 if result["decode"] else 1
        sign = 1 if target == 0 else -1
        if all(sign * (v - statistics.median([control[target][k], closing[target][k]])) > 0
               for k, v in point[target].items()):
            passed.append(key)

    def score(key):
        result = comparisons[key]
        metric = "rates" if result["decode"] else "times"
        return result["decode"], min(r["gain_pct"] for r in result["gains"][metric])

    winner = max(passed, key=score) if passed else None
    result = dict(discovery=discovery, confirmation=comparisons, shortlist=winner,
                  engine_patch=patches.get(winner, {}), source=start["source"], binary_sha256=start["sha"])
    if args.reference_bin:
        last = visit("check", "production-after")
        result["production"] = [evaluate(test, prior, last, same_binary=False) for test in (start, end)]
    print("Shortlist", winner, result["engine_patch"])
    if args.run:
        save(out / "audit.json", result)
        template = load(args.config)
        template["engine"].update(result["engine_patch"])
        save(out / "candidate.json", template)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path, default=ROOT / "build-release/dgpp-serve")
    parser.add_argument("--reference-bin", type=Path, help="also bracket held-out checks with the original executable")
    parser.add_argument("--resident", type=Path, help="include finalists and specialists from resident discovery")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--finalists", type=int, default=4, choices=range(1, 17))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="requires an otherwise idle, reserved fabric")
    mode.add_argument("--review", action="store_true", help="offline rescore, with no server operations")
    parser.add_argument("--resume", action="store_true", help="reuse completed boots in an identical run")
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    try:
        search(args)
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
