#!/usr/bin/env python3
"""Plan, run or audit a bounded resident kernel search on a reserved Spark world.

Without --run or --review, print the plan. This tool never manages a server.
Each prompt pair is for discovery and confirmation, in that order.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import serve_campaign
import site_env
import spark_tune

ROOT = Path(__file__).resolve().parents[1]
GRIDS = {"exl3-slots": 9, "prefetch": 16, "decode": 16, "exl3-groups": 9}


def exl3_options(cfg, draft_dir):
    """Translate the serving template's execution settings for the forward adapter."""
    engine = cfg["engine"]
    slots = engine["max_concurrency"]
    chunk = engine["prefill_chunk_tokens"]
    if cfg["world_size"] not in (2, 4) or not 1 <= slots <= 8 or chunk <= 64:
        raise ValueError("expected two or four ranks, 1..8 slots and a prefill chunk above 64 rows")
    if not engine.get("decode_graph") or not engine.get("ergo_activation_gather"):
        raise ValueError("the four grids require graph decode and activation exchange")
    # Fail closed on execution choices this adapter cannot represent. The
    # single-sweep API still supports explicit nondefault prefetch controls.
    defaults = dict(mtp=False, dflash_batch_rows=0, mtp_schedule_max_live=0, decode_pdl=True,
                    dflash_verify_graph=True, dflash_draft_batch=True, dflash_depth=0,
                    dflash_weights="checkpoint", sampling_candidates=128, lookup_tail=0,
                    exl3_moe_up_stages=8, exl3_moe_down_stages=8, exl3_moe_wide_min_rows=65,
                    l2_prefetch=True, l2_prefetch_form="load", l2_prefetch_merge=True,
                    l2_prefetch_full_form="16x8", l2_prefetch_window_mib=12,
                    l2_prefetch_boundary_rate="light", l2_prefetch_boundary_window_mib=20,
                    l2_prefetch_layer_rate="light", l2_prefetch_ffn_rate="light",
                    ergo_token_owned_decode=False, profiling="off")
    unsupported = [k for k, v in defaults.items() if engine.get(k, v) != v]
    if engine.get("graph_batch_min_live", 0) not in (0, min(2, slots)):
        unsupported.append("graph_batch_min_live")
    # The server uses zero to disable the window. The forward adapter
    # uses it to select the default window, so it cannot express that case.
    if engine.get("bulk_inflight") == 0:
        unsupported.append("bulk_inflight")
    if unsupported:
        raise ValueError("unsupported serving overrides: " + ", ".join(unsupported))
    args = ["--max-concurrency", slots, "--max-tokens", chunk, "--context", engine["kv_capacity"],
            "--prefill-chunk-tokens", chunk, "--kv-dtype", engine["kv_dtype"], "--ergo-activation-gather",
            "--collective-transport", engine.get("collective_transport", "write")]
    if engine.get("bulk_pace_gbps", -1) >= 0:
        args.extend(["--bulk-pace-gbps", engine["bulk_pace_gbps"]])
    if engine.get("bulk_inflight", -1) > 0:
        args.extend(["--bulk-inflight", engine["bulk_inflight"]])
    if bool(engine.get("dflash_model")) != bool(draft_dir):
        raise ValueError("supply --draft-dir exactly when the deployment uses a block drafter")
    if draft_dir:
        if not draft_dir.is_absolute():
            raise ValueError("use the draft snapshot's absolute path on each rank")
        if not engine.get("mtp_schedule"):
            raise ValueError("this draft adapter requires scheduled verification")
        if engine.get("mtp_schedule_per_request") and engine.get("mtp_schedule_min_depth", 1):
            raise ValueError("per-request verification requires minimum depth zero")
        args.extend(["--draft-dir", draft_dir, "--schedule-options", engine.get("mtp_schedule_options", 0),
                     "--schedule-row-ms", engine.get("mtp_schedule_row_ms", 8),
                     "--schedule-base-ms", engine.get("mtp_schedule_base_ms", 28),
                     "--schedule-min-depth", engine.get("mtp_schedule_min_depth", 1)])
        for field in ("per_request", "best_option", "drawn"):
            if engine.get("mtp_schedule_" + field):
                args.append("--schedule-" + field.replace("_", "-"))
        if not engine.get("mtp_schedule_adapt", True):
            args.append("--schedule-fixed")
        if engine.get("mtp_schedule_lambda"):
            args.extend(["--schedule-lambda", engine["mtp_schedule_lambda"]])
        draft = engine.get("mtp_draft", "auto")
        args.extend(["--schedule-sampled-scale", engine.get("mtp_schedule_sampled_scale", .93),
                     "--mtp-schedule", "--mtp-draft", "greedy" if draft == "auto" else draft,
                     "--mtp-draft-temperature", engine.get("mtp_draft_temperature", 1)])
    args.extend(["--temperature", 0, "--seed", 7])
    if engine.get("lookup_draft"):
        if not draft_dir:
            raise ValueError("lookup drafting requires the block draft adapter")
        args.extend(["--lookup-draft", engine.get("lookup_nstrong", 8)])
    return [format(x, ".15g") if isinstance(x, float) else str(x) for x in args]


def challengers(panels):
    """Give each family a retest, even if every measured lead is small."""
    choices = []
    for mode in ("exl3-slots", "prefetch", "decode"):
        control = dict(attention="light", ffn="light", layer="light", boundary_mib=20, up_stages=8, down_stages=8)
        points = ({**control, **r["policy"]} for r in panels[mode]["ranking"])
        point = next(p for p in points if p != control)
        option = "/".join(str(point[k]) for k in spark_tune.POLICIES["decode"])
        if option not in choices:
            choices.append(option)
    thresholds = (r["policy"]["wide_min_rows"] for r in panels["exl3-groups"]["ranking"])
    return {"decode": ",".join(choices), "exl3-groups": str(next(t for t in thresholds if t != 65))}


def search(args):
    config = args.config.resolve()
    cfg = site_env.deployment(config)
    world, slots = cfg["world_size"], cfg["engine"]["max_concurrency"]
    options = exl3_options(cfg, args.draft_dir)
    out = args.out.resolve()
    hashes = {}
    for pair, minimum in ((args.decode_ids, 1), (args.prefill_ids, 65)):
        prompts = []
        for path in pair:
            data = path.read_bytes()
            hashes[path] = hashlib.sha256(data).hexdigest()
            tokens = tuple(map(int, data.split(b",")))
            if len(tokens) < minimum or min(tokens) < 0:
                raise ValueError(f"{path}: need at least {minimum} nonnegative token IDs")
            prompts.append(tokens)
        if prompts[0] == prompts[1]:
            raise ValueError("provide independent discovery and confirmation prompts")
    if args.run:
        if args.draft_dir and not (args.draft_dir / "config.json").is_file():
            raise ValueError("draft snapshot has no config.json")
        out.mkdir(parents=True, exist_ok=False)
    print(f"{sum(GRIDS.values()) * args.rounds} discovery visits, up to 8 confirmation visits, six loads")
    identities = set()

    def sweep(mode, candidates=None):
        confirm = candidates is not None
        group = mode == "exl3-groups"
        ids = (args.prefill_ids if group else args.decode_ids)[int(confirm)]
        counts = [1] if group else sorted({1, slots, min(2, slots) if confirm else 1})
        counts *= 3 if confirm else 1
        name = mode + ("-confirm" if confirm else "-discover")
        directory = out / name
        steps = args.steps * (2 if confirm else 1)
        flags = ["--requests", ",".join(map(str, counts)), "--graph-steps", str(steps)]
        if not confirm:
            flags.extend(["--discovery-rounds", str(args.rounds)])
        flags.extend([*options, "--tune-" + mode, candidates or "grid"])
        cmd = ["bash", str(ROOT / "scripts/fabric_ergo_forward.sh"), "--config", str(config),
               str(directory), str(world), str(ids.resolve()), *flags]
        if not args.review:
            print(shlex.join(cmd), flush=True)
            if not args.run:
                return None
            serve_campaign.run(cmd, out / (name + ".log"), serve_campaign.scoped_env(False))
        recorded, fixed, prompt = spark_tune.sweep_metadata(directory)
        identities.add(fixed[:2])
        if (len(identities) != 1 or recorded != mode or prompt != hashes[ids] or
                shlex.split((directory / "options.txt").read_text()) != [cfg["model"], *flags]):
            raise ValueError(f"{name}: different binary, revision, options or prompt")
        result = spark_tune.summarize(directory, world, mode=mode)
        expected = len(candidates.split(",")) + 2 if confirm else GRIDS[mode] * args.rounds
        width = max(8, slots * (8 if args.draft_dir else 1))
        if (result["decode_rows"] != width or result["max_concurrency"] != slots or
                result["discovery_rounds"] != (0 if confirm else args.rounds) or
                [s["live"] for s in result["workload"]] != counts or
                any(s["steps"] != steps for s in result["workload"]) or len(result["trials"]) != expected):
            raise ValueError(f"{name}: graph capacity or workload disagrees with plan")
        return result

    panels = {mode: sweep(mode) for mode in GRIDS}
    if not (args.run or args.review):
        print("Confirmation uses the best non-control setting per grid on held-out inputs with twice the steps.")
        return
    for mode, choices in challengers(panels).items():
        sweep(mode, choices)
    summary = {}
    for mode, panel in panels.items():
        followup = "exl3-groups" if mode == "exl3-groups" else "decode"
        audit = spark_tune.audit(out / (mode + "-discover"), panel, out / (followup + "-confirm"))
        summary[mode] = dict(leaders=panel["leaders"], stable_lead=panel["stable_lead"], **audit)
    print(json.dumps(summary, indent=2))
    if args.run:
        (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--draft-dir", type=Path, help="deployment draft snapshot, same absolute path on each rank")
    parser.add_argument("--decode-ids", nargs=2, type=Path, required=True, metavar=("SCREEN", "CHECK"))
    parser.add_argument("--prefill-ids", nargs=2, type=Path, required=True, metavar=("SCREEN", "CHECK"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=range(3, 17), default=3)
    parser.add_argument("--steps", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="run on an already reserved, idle world")
    mode.add_argument("--review", action="store_true", help="check existing results without running any ranks")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("expected positive steps")
    try:
        search(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
