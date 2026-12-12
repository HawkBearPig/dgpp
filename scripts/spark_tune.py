#!/usr/bin/env python3
"""Rank resident kernel policies and check challengers against a serving control.

The forward harness times prefill and decode independently. Compare the
head's measurements only after every rank agrees on work and output. This
diagnostic never edits the deployment or publishes benchmark rows.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import statistics


RATES = {"off", "light", "medium", "full"}
POLICIES = {
    "prefetch": ("attention", "ffn"),
    "exl3-slots": ("up_stages", "down_stages"),
    "exl3-groups": ("wide_min_rows",),
    "decode": ("attention", "ffn", "layer", "boundary_mib", "up_stages", "down_stages"),
}
TAGS = {mode: mode.upper().replace("-", "_") for mode in POLICIES}


def parse_policy(mode, fields):
    if len(fields) == len(POLICIES[mode]):
        if (mode == "decode" and all(s in RATES for s in fields[:3]) and
                fields[3].isdigit() and 0 <= int(fields[3]) <= 64):
            return (*fields[:3], int(fields[3]), *parse_policy("exl3-slots", fields[4:]))
        if mode == "prefetch" and all(s in RATES for s in fields):
            return tuple(fields)
        if mode == "exl3-slots" and all(s in ("3", "4", "8") for s in fields):
            return tuple(map(int, fields))
        if mode == "exl3-groups" and fields[0].isdigit() and 0 <= int(fields[0]) <= 128:
            return (int(fields[0]),)
    raise ValueError(f"invalid {mode} policy {fields}")


def read_rank(path, rank, world, mode="prefetch"):
    rows = []
    end = None
    rounds = 0
    tag = TAGS[mode]
    markers = tuple(f"{name}_{suffix} " for name in TAGS.values() for suffix in ("COMPLETE", "DISCOVERY_COMPLETE", "TRIAL"))
    with path.open() as stream:
        for line in stream:
            if line.startswith((f"{tag}_COMPLETE ", f"{tag}_DISCOVERY_COMPLETE ")):
                if end is not None:
                    raise ValueError(f"{path}: multiple runs")
                end = tuple(map(int, line.split()[1:]))
                if line.startswith(f"{tag}_DISCOVERY_COMPLETE "):
                    if len(end) != 5 or not 3 <= end[-1] <= 16:
                        raise ValueError(f"{path}: invalid discovery round count")
                    end, rounds = end[:4], end[-1]
            elif line.startswith(f"{tag}_TRIAL "):
                if end is not None:
                    raise ValueError(f"{path}: data after completion")
                parts = line.split()
                if len(parts) != 14 + len(POLICIES[mode]):
                    raise ValueError(f"{path}: malformed trial or missing graph replay data, rerun this sweep")
                (_, trial, *fields, sample, live, steps, tokens, capacity, ceiling, slots, replays, rows_run,
                 decode, prefill, digest) = parts
                policy = parse_policy(mode, fields)
                work = tuple(map(int, (live, steps, tokens, capacity, ceiling, slots, replays, rows_run)))
                n, count, _, provisioned, limit, width, launches, rows_used = work
                if (not n <= width <= provisioned or launches != count or
                        not width * count <= rows_used <= limit * count):
                    raise ValueError(f"{path}: expected one graph replay per step covering all live requests")
                times = float(decode), float(prefill)
                if (min(work) <= 0 or
                        not all(math.isfinite(t) and t > 0 for t in times) or
                        len(digest) != 16 or not 0 <= int(digest, 16) < 2**64):
                    raise ValueError(f"{path}: invalid policy, work, timing or token digest")
                rows.append((int(trial), int(sample), policy, work, digest, times))
            elif line.startswith(markers):
                raise ValueError(f"{path}: expected only {mode} records")
    if not end or len(end) != 4 or end[:2] != (rank, world):
        raise ValueError(f"{path}: missing or mismatched completion")
    trials, samples = end[2:]
    if trials <= 0 or samples <= 0 or len(rows) != trials * samples:
        raise ValueError(f"{path}: incomplete sweep")
    for i, (trial, sample, policy, work, digest, _) in enumerate(rows):
        if (trial, sample) != divmod(i, samples) or policy != rows[trial * samples][2]:
            raise ValueError(f"{path}: sample order or policy changed")
        if (work, digest) != rows[sample][3:5]:
            raise ValueError(f"{path}: different work or generated tokens in trial {trial}")
    policies = [r[2] for r in rows[::samples]]
    if rounds:
        unique = set(policies)
        n = len(unique)
        if (not 2 <= n <= 16 or trials != n * rounds or
                any(set(policies[i:i + n]) != unique for i in range(0, trials, n))):
            raise ValueError(f"{path}: each discovery round must cover each policy exactly once")
        for i in range(0, trials, n * n):
            block = policies[i:i + n * n]
            if any(len(set(block[j::n])) != len(block) // n for j in range(n)):
                raise ValueError(f"{path}: repeated discovery positions")
        return rows, rounds
    if not 3 <= trials <= 17 or policies[0] != policies[-1] or len(set(policies)) != trials - 1:
        raise ValueError(f"{path}: expected distinct candidates between identical controls")
    if mode in ("exl3-slots", "decode") and rows[0][2][-2:] != (8, 8):
        raise ValueError(f"{path}: expected the default 8/8 EXL3 control")
    return rows, rounds


def variation_pct(values):
    """Twice the relative median absolute deviation, in percent."""
    center = statistics.median(values)
    return 200 * statistics.median(abs(x - center) for x in values) / center


def rank_policies(runs, mode, min_gain):
    """Rank all measured policies without an incumbent or a position tiebreak.

    Give each concurrency equal standing. Minimize the largest percentage
    loss to its fastest result. Keep close finishes and specialists visible
    for another pass. A point estimate is never permission to deploy.
    """
    fields = POLICIES[mode]
    groups = {}
    for run in runs:
        groups.setdefault(tuple(run[k] for k in fields), []).append(run["by_concurrency"])
    prefill = mode == "exl3-groups"
    metric = "prefill_s_per_request" if prefill else "decode_tokens_per_s"
    spread = "prefill_variation_pct" if prefill else "decode_variation_pct"
    ranking = []
    for key, trials in sorted(groups.items()):
        by_c = {}
        for c in trials[0]:
            values = [t[c][metric] for t in trials]
            by_c[c] = {
                metric: statistics.median(values),
                "variation_pct": max(variation_pct(values), statistics.median(t[c][spread] for t in trials)),
            }
        ranking.append({"policy": dict(zip(fields, key)), "visits": len(trials), "by_concurrency": by_c})
    for c in ranking[0]["by_concurrency"]:
        measurements = [p["by_concurrency"][c] for p in ranking]
        best = (min if prefill else max)(m[metric] for m in measurements)
        top_variation = max(m["variation_pct"] for m in measurements if m[metric] == best)
        for m in measurements:
            loss = 100 * abs(m[metric] / best - 1)
            m["loss_pct"] = loss
            m["within_margin"] = loss <= max(min_gain, m["variation_pct"], top_variation)
    for item in ranking:
        values = item["by_concurrency"].values()
        item["worst_loss_pct"] = max(m["loss_pct"] for m in values)
        item["competitive"] = all(m["within_margin"] for m in values)
        item["best_at"] = [c for c, m in item["by_concurrency"].items() if m["loss_pct"] == 0]
    ranking.sort(key=lambda item: item["worst_loss_pct"])
    leaders = [p["policy"] for p in ranking if p["worst_loss_pct"] == ranking[0]["worst_loss_pct"]]
    return {"leaders": leaders, "ranking": ranking}


def summarize(directory, world, min_gain=1., prefill_limit=3., *, mode="prefetch", decode_limit=1.):
    if mode not in POLICIES:
        raise ValueError(f"unknown tuning mode {mode}")
    if world not in (2, 4) or not all(math.isfinite(x) and x >= 0 for x in (min_gain, prefill_limit, decode_limit)):
        raise ValueError("expected two or four ranks and finite nonnegative thresholds")
    prefill_first = mode == "exl3-groups"
    head, rounds = read_rank(directory / f"w{world}_r0.log", 0, world, mode)
    for rank in range(1, world):
        other, other_rounds = read_rank(directory / f"w{world}_r{rank}.log", rank, world, mode)
        if rounds != other_rounds or [r[:-1] for r in head] != [r[:-1] for r in other]:
            raise ValueError(f"rank {rank} disagrees on trial order, work or tokens")

    # Each repeated concurrency is one independent group of fresh sessions.
    # The first token per request comes from prefill, never the decode count.
    runs, samples = [], []
    capacity, ceiling = head[0][3][3:5]
    workload = [dict(live=w[0], steps=w[1], committed=w[2], slots=w[5], replays=w[6], rows=w[7])
                for trial, _, _, w, _, _ in head if trial == 0]
    widths = {}
    for trial, sample, policy, work, _, (decode, prefill) in head:
        live, steps, tokens, provisioned, limit, width, _, _ = work
        if (capacity, ceiling) != (provisioned, limit) or widths.setdefault(live, width) != width:
            raise ValueError("graph capacity or replay width changed during the sweep")
        if sample == 0:
            runs.append({**dict(zip(POLICIES[mode], policy)), "by_concurrency": {}})
            samples.append({})
        by_c = samples[trial]
        by_c.setdefault(live, []).append((1000 * tokens / decode, prefill / live / 1000))
    for run, by_c in zip(runs, samples):
        for c, values in by_c.items():
            run["by_concurrency"][c] = {
                "samples": len(values),
                "decode_tokens_per_s": statistics.median(x[0] for x in values),
                "prefill_s_per_request": statistics.median(x[1] for x in values),
                "decode_variation_pct": variation_pct([x[0] for x in values]),
                "prefill_variation_pct": variation_pct([x[1] for x in values]),
            }

    # Each concurrency must improve the target phase and protect the other.
    objective = "prefill" if prefill_first else "decode"
    report = {"world": world, "mode": mode, "objective": objective, "min_gain_pct": min_gain,
              "max_concurrency": capacity, "decode_rows": ceiling, "graph_slots": widths, "workload": workload,
              "prefill_limit_pct": prefill_limit, "decode_limit_pct": decode_limit,
              "discovery_rounds": rounds, "trials": runs, **rank_policies(runs, mode, min_gain)}
    if rounds:
        # Check whether any single noisy round could change a unique lead.
        # Each omission drops the same visit index from every policy.
        n = len(runs) // rounds
        omitted = [rank_policies(runs[:i] + runs[i + n:], mode, min_gain)["leaders"]
                   for i in range(0, len(runs), n)]
        report["leave_one_round_out_leaders"] = omitted
        report["stable_lead"] = len(report["leaders"]) == 1 and all(x == report["leaders"] for x in omitted)
        return report
    metric = "prefill_s_per_request" if prefill_first else "decode_tokens_per_s"
    variation = objective + "_variation_pct"
    best = None
    for trial, run in enumerate(runs[1:-1], 1):
        gains, costs = [], []
        run["eligible"] = True
        for c, measured in run["by_concurrency"].items():
            controls = [r["by_concurrency"][c] for r in (runs[0], runs[-1])]
            rate = max(r["decode_tokens_per_s"] for r in controls)
            seconds = min(r["prefill_s_per_request"] for r in controls)
            decode_gain = 100 * (measured["decode_tokens_per_s"] / rate - 1)
            prefill_change = 100 * (measured["prefill_s_per_request"] / seconds - 1)
            gains.append(-prefill_change if prefill_first else decode_gain)
            costs.append(-decode_gain if prefill_first else prefill_change)
            # A drift between controls or noisy repetitions can dwarf a
            # small speedup. Also require wins on a majority of matched
            # repetitions, so isolated slow controls cannot carry a trial.
            baseline = [r[metric] for r in controls]
            drift = 100 * (max(baseline) / min(baseline) - 1)
            floor = max(min_gain, drift, measured[variation], *(r[variation] for r in controls))

            def wins_pair(test, best_rate, best_seconds):
                if prefill_first:
                    return (test[1] < best_seconds * (1 - floor / 100) and
                            test[0] >= best_rate * (1 - decode_limit / 100))
                return (test[0] > best_rate * (1 + floor / 100) and
                        test[1] <= best_seconds * (1 + prefill_limit / 100))

            paired = zip(samples[0][c], samples[trial][c], samples[-1][c])
            wins = sum(wins_pair(test, max(first[0], last[0]), min(first[1], last[1])) for first, test, last in paired)
            medians = measured["decode_tokens_per_s"], measured["prefill_s_per_request"]
            passed = (measured["samples"] >= 3 and wins * 2 > measured["samples"]
                      and wins_pair(medians, rate, seconds))
            measured.update(decode_gain_pct=decode_gain, prefill_change_pct=prefill_change, gain_pct=gains[-1],
                            control_drift_pct=drift, required_gain_pct=floor, paired_wins=wins, passed=passed)
            run["eligible"] &= passed
        if run["eligible"]:
            key = min(gains), -max(costs), -trial
            if best is None or key > best:
                best = key
    report["shortlist_trial"] = -best[2] if best is not None else None
    return report


def sweep_metadata(directory):
    """Match launcher inputs except for the panel, exposure and held-out prompt."""
    def digest(name, length):
        fields = (directory / name).read_text().split()
        if not fields or len(fields[0]) != length or any(s not in "0123456789abcdef" for s in fields[0]):
            raise ValueError(f"{directory}: invalid {name}")
        return fields[0]

    fixed = []
    mode = None
    args = iter(shlex.split((directory / "options.txt").read_text()))
    for arg in args:
        if arg.startswith("--tune-"):
            if mode or not next(args, None):
                raise ValueError(f"{directory}: expected one sweep")
            mode = arg.removeprefix("--tune-")
        elif arg in ("--requests", "--graph-steps", "--discovery-rounds"):
            if not next(args, None):
                raise ValueError(f"{directory}: missing value for {arg}")
        else:
            fixed.append(arg)
    if mode not in POLICIES or not fixed:
        raise ValueError(f"{directory}: incomplete sweep options")
    return mode, (digest("source.txt", 40), digest("binary.sha256", 64), fixed), digest("prompt.sha256", 64)


def audit(directory, report, confirmation):
    """Check recovery only after discovery. A failed challenge is not recovery."""
    mode, fixed, prompt = sweep_metadata(directory)
    other, settings, held_out = sweep_metadata(confirmation)
    if not report["discovery_rounds"] or mode != report["mode"]:
        raise ValueError("audit requires a matching discovery panel")
    if fixed != settings or prompt == held_out:
        raise ValueError("confirmation requires the same source, binary and fixed options and a different prompt")
    if other != mode and not (other == "decode" and mode in ("prefetch", "exl3-slots")):
        raise ValueError("incompatible confirmation mode")
    check = summarize(confirmation, report["world"], report["min_gain_pct"], report["prefill_limit_pct"],
                      mode=other, decode_limit=report["decode_limit_pct"])
    if (report["max_concurrency"] != check["max_concurrency"] or report["decode_rows"] != check["decode_rows"] or
            not report["graph_slots"].items() <= check["graph_slots"].items()):
        raise ValueError("confirmation changed graph capacity or replay width")
    control = check["trials"][0]
    if (check["discovery_rounds"] or not report["trials"][0]["by_concurrency"].keys() <= control["by_concurrency"].keys()
            or any(x["samples"] < 3 for x in control["by_concurrency"].values())):
        raise ValueError("confirmation needs bracketed controls and three repeats at every discovery concurrency")

    def project(trial):
        return {k: trial[k] for k in POLICIES[mode]}

    # A joint trial confirms an isolated choice only if every extra field
    # stays at the control value.
    extras = set(POLICIES[other]) - set(POLICIES[mode])
    candidates = [trial for trial in check["trials"][1:-1] if all(trial[k] == control[k] for k in extras)]
    baseline = project(control)
    ref = next((r for r in report["ranking"] if r["policy"] == baseline), None)
    leaders = report["leaders"]
    if ref is None:
        outcome = "control_absent"
    elif len(leaders) != 1:
        outcome = "tied"
    elif leaders[0] == baseline:
        outcome = "control_led"
    else:
        challenger = next((r for r in candidates if project(r) == leaders[0]), None)
        outcome = ("untested" if challenger is None else
                   "challenger_passed" if challenger["eligible"] else "challenger_failed")
    return {"control": baseline, "outcome": outcome,
            "control_loss_pct": ref["worst_loss_pct"] if ref else None,
            "control_competitive": ref["competitive"] if ref else None,
            "tested": [project(r) for r in candidates], "passed": [project(r) for r in candidates if r["eligible"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--world", type=int, choices=(2, 4), required=True)
    ap.add_argument("--mode", choices=tuple(POLICIES), default="prefetch")
    ap.add_argument("--min-gain-pct", type=float, default=1.)
    ap.add_argument("--prefill-limit-pct", type=float, default=3.)
    ap.add_argument("--decode-limit-pct", type=float, default=1.)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--confirm-with", type=Path, help="audit discovery against a bracketed run on another prompt")
    args = ap.parse_args()
    try:
        report = summarize(args.directory, args.world, args.min_gain_pct, args.prefill_limit_pct,
                           mode=args.mode, decode_limit=args.decode_limit_pct)
        if args.confirm_with:
            report["audit"] = audit(args.directory, report, args.confirm_with)
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(f"Decode rows {report['decode_rows']}  replay slots by concurrency {report['graph_slots']}")
    for i, row in enumerate(report["trials"] if not report["discovery_rounds"] else []):
        print(f"Trial {i}  " + "  ".join(f"{k}={row[k]}" for k in POLICIES[args.mode]))
        for c, r in row["by_concurrency"].items():
            print(f"  C{c}  decode {r['decode_tokens_per_s']:.2f} tok/s  "
                  f"fresh prefill {r['prefill_s_per_request']:.3f} s/request  n={r['samples']}")
            if "passed" in r:
                print(f"    {report['objective']} gain {r['gain_pct']:+.2f}%  required >{r['required_gain_pct']:.2f}%  "
                      f"paired wins {r['paired_wins']}/{r['samples']}  {'pass' if r['passed'] else 'hold'}")
    print(f"Measured ranking for {report['objective']} across concurrencies")
    for item in report["ranking"]:
        label = "  ".join(f"{k}={v}" for k, v in item["policy"].items())
        flags = []
        if item["policy"] in report["leaders"]:
            flags.append("leader")
        if item["competitive"]:
            flags.append("within margin")
        if item["best_at"]:
            flags.append("fastest at " + ", ".join(f"C{c}" for c in item["best_at"]))
        print(f"  {label}  worst loss {item['worst_loss_pct']:.2f}%  " + "  ".join(flags))
    if report["discovery_rounds"]:
        print("Unique lead survives dropping any round" if report["stable_lead"] else "Lead is tied or sensitive to a round")
        if "audit" in report:
            check = report["audit"]
            print(f"Control {check['control']}  outcome {check['outcome']}  passed {check['passed']}")
        else:
            print("Discovery only. Confirm finalists against the serving control before changing settings.")
        return
    trial = report["shortlist_trial"]
    print("Keep the control" if trial is None else f"Shortlist trial {trial} for uninstrumented serving validation")


if __name__ == "__main__":
    main()
