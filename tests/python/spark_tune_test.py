"""Resident sweeps must fail closed on incomplete or inconsistent work."""
import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import flag_profile
import spark_search
import spark_tune


class PrefetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write()

    def write(self, counts=(1, 4) * 3, c4_ms=900, prefill_ms=100, closing_ms=1000, timings=None):
        for rank in range(2):
            with (self.root / f"w2_r{rank}.log").open("w") as f:
                for i, ffn in enumerate(("light", "medium", "light")):
                    for sample, c in enumerate(counts):
                        # Deliberately different rank-local clocks.
                        ms = (timings[i][sample] if timings else (1000, 900 if c == 1 else c4_ms, closing_ms)[i])
                        ms += rank * 100
                        pf = prefill_ms if i == 1 else 100
                        print("PREFETCH_TRIAL", i, "light", ffn, sample, c, 16, c * 20, 4, 32, c, 16, c * 32,
                              ms, pf * c, f"{sample:016x}", file=f)
                print("PREFETCH_COMPLETE", rank, 2, 3, len(counts), file=f)

    def test_uses_head_counters_and_requires_prefill_and_decode(self):
        report = spark_tune.summarize(self.root, 2)
        self.assertEqual(report["shortlist_trial"], 1)
        m = report["trials"][0]["by_concurrency"][4]
        self.assertEqual(m["decode_tokens_per_s"], 80)
        self.assertEqual(m["prefill_s_per_request"], .1)
        for args in (dict(counts=[1, 4]), dict(c4_ms=1000), dict(prefill_ms=104), dict(closing_ms=895)):
            with self.subTest(args=args):
                self.write(**args)
                self.assertIsNone(spark_tune.summarize(self.root, 2)["shortlist_trial"])

    def test_noise_and_control_drift_require_repeatable_gains(self):
        flat = [1000] * 3
        # Every candidate beats the faster control median by more than 1%.
        for first, candidate, last in (
                (flat, [970] * 3, [1060] * 3),          # drifting controls
                (flat, [920, 970, 1040], flat),         # noisy candidate
                ([950, 1000, 1050], [970] * 3, flat),   # noisy control
                ([900, 1000, 1000], [970] * 3, [1000, 900, 1000])):  # just one paired win
            with self.subTest(first=first, candidate=candidate, last=last):
                self.write(counts=[1] * 3, timings=[first, candidate, last])
                report = spark_tune.summarize(self.root, 2)
                m = report["trials"][1]["by_concurrency"][1]
                self.assertGreater(m["decode_gain_pct"], 1)
                self.assertFalse(m["passed"])
                self.assertIsNone(report["shortlist_trial"])
        # An isolated slow repetition cannot select a loser or hide two clear wins.
        for elapsed, expected in (([800, 1020, 1020], None), ([900, 900, 1500], 1)):
            self.write(counts=[1] * 3, timings=[flat, elapsed, flat])
            self.assertEqual(spark_tune.summarize(self.root, 2)["shortlist_trial"], expected)

    def test_bad_rank_logs_fail(self):
        peer = self.root / "w2_r1.log"
        original = peer.read_text()
        for before, after in (("PREFETCH_COMPLETE", "missing"), (" 1100 ", " nan "),
                              ("0000000000000001", "0000000000000123"), ("light medium", "light off"),
                              (" 16 20 ", " 16 21 "), ("PREFETCH_TRIAL 1", "PREFETCH_TRIAL 0")):
            with self.subTest(before=before):
                peer.write_text(original.replace(before, after))
                with self.assertRaises(ValueError):
                    spark_tune.summarize(self.root, 2)

    def test_no_scalar_fallback_even_if_all_ranks_match(self):
        for path in self.root.glob("w2_r*.log"):
            path.write_text(path.read_text().replace("4 32 4 16 128", "4 8 1 64 128"))
        with self.assertRaisesRegex(ValueError, "one graph replay"):
            spark_tune.summarize(self.root, 2)

    def relabel(self, tag, control, candidate):
        for path in self.root.glob("w2_r*.log"):
            path.write_text(path.read_text().replace("PREFETCH_", tag + "_")
                            .replace("light light", control).replace("light medium", candidate))

    def test_exl3_requires_valid_stages_and_control(self):
        self.relabel("EXL3_SLOTS", "8 8", "3 4")
        result = spark_tune.summarize(self.root, 2, mode="exl3-slots")
        self.assertEqual(result["shortlist_trial"], 1)
        self.assertEqual(result["trials"][1]["up_stages"], 3)
        self.assertEqual(result["trials"][1]["down_stages"], 4)
        with self.assertRaises(ValueError):
            spark_tune.summarize(self.root, 2)
        for control, candidate in (("8 8", "7 3"), ("3 3", "4 4"), ("8 8", "4")):
            self.write()
            self.relabel("EXL3_SLOTS", control, candidate)
            with self.assertRaises(ValueError):
                spark_tune.summarize(self.root, 2, mode="exl3-slots")

    def test_joint_policy_requires_valid_rates_window_and_stages(self):
        control = "light light light 20 8 8"
        self.relabel("DECODE", control, "medium light off 4 3 8")
        report = spark_tune.summarize(self.root, 2, mode="decode")
        self.assertEqual(report["shortlist_trial"], 1)
        self.assertEqual(report["leaders"], [dict(attention="medium", ffn="light", layer="off",
                                                  boundary_mib=4, up_stages=3, down_stages=8)])
        for invalid in ("slow light off 4 3 8", "off off off 65 8 8", "light light off 8 6 3",
                        "full full full -1 4 8", "medium medium light 4 4"):
            self.write()
            self.relabel("DECODE", control, invalid)
            with self.assertRaises(ValueError):
                spark_tune.summarize(self.root, 2, mode="decode")

    def discovery(self, times, start=0, repeat_position=False):
        # One sample at each concurrency per visit. Every policy visits
        # every position, with no distinguished first or final control.
        keys = list(times)
        for rank in range(2):
            with (self.root / f"w2_r{rank}.log").open("w") as f:
                for trial in range(9):
                    r, i = divmod(trial, 3)
                    policy = keys[(start + i + (0 if repeat_position else r)) % 3]
                    for sample, c in enumerate((1, 4)):
                        print("EXL3_SLOTS_TRIAL", trial, *policy, sample, c, 5, 5 * c, 4, 32, c, 5, 10 * c,
                              times[policy][sample], 100 * c, f"{c:016x}", file=f)
                print("EXL3_SLOTS_DISCOVERY_COMPLETE", rank, 2, 9, 2, 3, file=f)

    def test_discovery_is_independent_of_first_policy_and_incumbent(self):
        for leader in [(3, 8), (8, 8), (4, 4)]:
            times = {p: (950, 950) if p == leader else (1000, 1000)
                     for p in [(3, 8), (8, 8), (4, 4)]}
            orders = []
            for start in range(3):
                self.discovery(times, start)
                result = spark_tune.summarize(self.root, 2, mode="exl3-slots")
                self.assertNotIn("shortlist_trial", result)
                self.assertEqual(result["leaders"], [{"up_stages": leader[0], "down_stages": leader[1]}])
                self.assertTrue(all(r["visits"] == 3 for r in result["ranking"]))
                orders.append(result["ranking"])
            self.assertEqual(orders[0], orders[1])
            self.assertEqual(orders[0], orders[2])

    def test_discovery_retains_near_ties_and_concurrency_specialists(self):
        # No serving policy in this panel. Neither a tie nor a specific
        # concurrency can make the reader silently pick the first policy.
        times = {(3, 3): (1000, 970), (4, 4): (970, 1000), (8, 4): (975, 975)}
        self.discovery(times)
        result = spark_tune.summarize(self.root, 2, mode="exl3-slots")
        self.assertEqual(result["leaders"], [{"up_stages": 8, "down_stages": 4}])
        self.assertTrue(result["ranking"][0]["competitive"])
        self.assertEqual(sorted(r["best_at"] for r in result["ranking"]), [[], [1], [4]])
        self.discovery({k: (1000, 1000) for k in times})
        self.assertEqual(len(spark_tune.summarize(self.root, 2, mode="exl3-slots")["leaders"]), 3)
        self.discovery(times, repeat_position=True)
        with self.assertRaisesRegex(ValueError, "positions"):
            spark_tune.summarize(self.root, 2, mode="exl3-slots")

    def test_single_round_can_change_the_measured_leader(self):
        self.discovery({(8, 8): (1000, 1000), (4, 4): (980, 980), (3, 3): (1050, 1050)})
        self.assertTrue(spark_tune.summarize(self.root, 2, mode="exl3-slots")["stable_lead"])
        for path in self.root.glob("w2_r*.log"):
            path.write_text(path.read_text().replace(" 980 ", " 1100 ", 2))
        report = spark_tune.summarize(self.root, 2, mode="exl3-slots")
        self.assertEqual(report["leaders"], [{"up_stages": 4, "down_stages": 4}])
        self.assertFalse(report["stable_lead"])

    def test_audit_checks_recovery_and_held_out_results_separately(self):
        check = self.root / "confirmation"
        check.mkdir()
        for path, prompt, mode in ((check, "a", "decode"), (self.root, "b", "exl3-slots")):
            (path / "prompt.sha256").write_text(prompt * 64 + " ids")
            (path / "binary.sha256").write_text("d" * 64 + " harness")
            (path / "source.txt").write_text("e" * 40)
            (path / "options.txt").write_text(f"org/model --kv-dtype fp8 --tune-{mode} list")
        self.relabel("DECODE", "light light light 20 8 8", "light light light 20 4 4")
        for path in self.root.glob("w2_r*.log"):
            path.rename(check / path.name)

        def compare(a=1000, b=980, c=1050):
            self.discovery({(8, 8): (a, a), (4, 4): (b, b), (3, 3): (c, c)})
            panel = spark_tune.summarize(self.root, 2, mode="exl3-slots")
            return spark_tune.audit(self.root, panel, check)

        self.assertEqual(compare()["outcome"], "challenger_passed")
        self.assertEqual(compare(a=970)["outcome"], "control_led")
        self.assertEqual(compare(a=980)["outcome"], "tied")
        self.assertEqual(compare(c=970)["outcome"], "untested")
        for path in check.glob("w2_r*.log"):
            path.write_text(path.read_text().replace(" 900 ", " 1000 "))
        self.assertEqual(compare()["outcome"], "challenger_failed")
        for path in check.glob("w2_r*.log"):
            path.write_text(path.read_text().replace("20 4 4", "12 4 4"))
        self.assertEqual(compare()["outcome"], "untested")
        for file, value in (("prompt.sha256", "b" * 64), ("binary.sha256", "a" * 64),
                            ("source.txt", "2" * 40), ("options.txt", "org/model --tune-decode list")):
            path = check / file
            original = path.read_text()
            path.write_text(value)
            with self.assertRaises(ValueError):
                compare()
            path.write_text(original)

    def test_promotion_is_separate_from_measured_lead(self):
        self.write(counts=[1] * 3, timings=[[1000]*3, [995]*3, [1000]*3])
        report = spark_tune.summarize(self.root, 2)
        self.assertEqual(report["leaders"], [{"attention": "light", "ffn": "medium"}])
        self.assertIsNone(report["shortlist_trial"])
        self.assertTrue(all(p["competitive"] for p in report["ranking"]))

    def test_prefill_objective_preserves_decode(self):
        for elapsed, pf, expected in ((1000, 94, 1), (1000, 99, None), (1030, 90, None), (900, 104, None)):
            self.write(c4_ms=elapsed, prefill_ms=pf)
            self.relabel("EXL3_GROUPS", "65", "0")
            summary = spark_tune.summarize(self.root, 2, mode="exl3-groups")
            self.assertEqual(summary["objective"], "prefill")
            self.assertEqual(summary["trials"][1]["wide_min_rows"], 0)
            self.assertEqual(summary["shortlist_trial"], expected)
        self.write(prefill_ms=90)
        self.relabel("EXL3_GROUPS", "65", "129")
        with self.assertRaises(ValueError):
            spark_tune.summarize(self.root, 2, mode="exl3-groups")

    def test_launcher_keeps_counters_separate(self):
        # Stand-in ranks replay the logs. Simulate a two-rank run on a
        # four-rank site, both with counter increments and with a read error.
        tools = self.root / "bin"
        tools.mkdir()
        stage = self.root / "stage"
        for name, script in {
            "ssh": """if [[ $* == *'bash -s' ]]; then
  cat >/dev/null
  [[ $* != *unused* && $FAIL == 0 ]] || exit 1
  n=0
  [[ -f "$OUT/w2_r0.log" ]] && n=10
  echo "nic0 xmit_data=100 packet_seq_err=$n"
else
  bash -c "${!#}"
fi""",
            "scp": 'cp "$2" "${3#*:}"',
            "ergo_forward_check": """while [[ $1 != --rank ]]; do shift; done
cat "$FIXTURE/w2_r$2.log" """,
        }.items():
            path = tools / name
            path.write_text("#!/bin/bash\nset -u\n" + script + "\n")
            path.chmod(0o755)
        cfg = self.root / "config.json"
        cfg.write_text(json.dumps({"world_size": 4, "model": "org/model"}))
        ids = self.root / "ids.csv"
        ids.write_text("1,2,3")
        env = self.root / "site.env"
        env.write_text(f'DGPP_NODES="head peer unused1 unused2"\nDGPP_STAGE_DIR={stage}\n')
        launcher = Path(__file__).resolve().parents[2] / "scripts/fabric_ergo_forward.sh"
        def launch(mode, policy, fail=0):
            out = self.root / f"{mode}-{fail}"
            result = subprocess.run(
                ["bash", launcher, "--config", cfg, out, "2", ids, "--graph-steps", "16",
                 "--tune-" + mode, policy],
                env=dict(PATH=f"{tools}:{os.defpath}", HOME=str(self.root), DGPP_ENV_FILE=str(env),
                         DGPP_BUILD_DIR=str(tools), OUT=str(out), FIXTURE=str(self.root), FAIL=str(fail)),
                capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(list(stage.iterdir()))
            if fail:
                self.assertIn("incomplete RoCE snapshots", result.stderr)
                self.assertFalse((out / "roce-delta.txt").exists())
            else:
                self.assertEqual((out / "roce-delta.txt").read_text().count("packet_seq_err=10"), 2)
            return json.loads((out / f"{mode}.json").read_text())

        self.assertEqual(launch("prefetch", "light/medium"), launch("prefetch", "light/medium", fail=1))
        self.relabel("EXL3_SLOTS", "8 8", "3 4")
        self.assertEqual(launch("exl3-slots", "3/4")["shortlist_trial"], 1)
        self.write()
        self.relabel("DECODE", "light light light 20 8 8", "full light medium 12 4 8")
        self.assertEqual(launch("decode", "full/light/medium/12/4/8")["shortlist_trial"], 1)
        self.write(prefill_ms=90)
        self.relabel("EXL3_GROUPS", "65", "96")
        self.assertEqual(launch("exl3-groups", "96")["shortlist_trial"], 1)


class SearchTest(unittest.TestCase):
    def test_adapter_keeps_transport_and_draft_controls(self):
        config = Path(__file__).resolve().parents[2] / "deploy/cluster_ergo_exl3-3.08bpw_w4.example.json"
        cfg = json.loads(config.read_text())
        cfg["engine"].update(mtp_draft="auto", bulk_pace_gbps=24, bulk_inflight=4)
        opts = spark_search.exl3_options(cfg, config.parent)
        for flag, expected in (("--bulk-pace-gbps", "24"), ("--bulk-inflight", "4"), ("--mtp-draft", "greedy")):
            self.assertEqual(opts[opts.index(flag) + 1], expected)
        for key, value in (("bulk_inflight", 0), ("exl3_moe_up_stages", 4), ("exl3_moe_down_stages", 3),
                           ("exl3_moe_wide_min_rows", 80), ("dflash_depth", 2), ("dflash_draft_batch", False),
                           ("dflash_verify_graph", False)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                spark_search.exl3_options(dict(cfg, engine=cfg["engine"] | {key: value}), config.parent)

    def test_template_drives_discovery_confirmation_and_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Path(__file__).resolve().parents[2] / "deploy/cluster_ergo_exl3-3.08bpw_w4.example.json"
            cfg = json.loads(config.read_text())
            args = argparse.Namespace(config=config, decode_ids=[root / "a", root / "b"],
                                      prefill_ids=[root / "c", root / "d"], draft_dir=root,
                                      out=root / "results", steps=6, rounds=3, run=False, review=False)
            (root / "config.json").write_text("{}")
            for i, path in enumerate(args.decode_ids + args.prefill_ids):
                path.write_text(",".join([str(i)] * 70))
            opts = spark_search.exl3_options(cfg, root)
            self.assertEqual(opts[opts.index("--max-concurrency") + 1], "4")
            self.assertEqual(opts[opts.index("--context") + 1], str(cfg["engine"]["kv_capacity"]))
            self.assertEqual(opts[opts.index("--lookup-draft") + 1], "8")
            self.assertIn("--schedule-per-request", opts)
            with self.assertRaises(ValueError):
                spark_search.exl3_options(cfg, None)

            # Replace only the resident processes. The actual planner and
            # readers handle a complete search and an independent review.
            def simulate(cmd, log, env):
                self.assertEqual(env["DGPP_NO_SWAP"], "1")
                out, world, ids = Path(cmd[4]), int(cmd[5]), Path(cmd[6])
                out.mkdir()
                (out / "source.txt").write_text("e" * 40)
                (out / "binary.sha256").write_text("f" * 64)
                (out / "prompt.sha256").write_text(hashlib.sha256(ids.read_bytes()).hexdigest())
                (out / "options.txt").write_text(shlex.join([cfg["model"], *cmd[7:]]))
                live = list(map(int, cmd[cmd.index("--requests") + 1].split(",")))
                steps = int(cmd[cmd.index("--graph-steps") + 1])
                rates = ["light", "medium", "full", "off"]
                stages = ["8", "4", "3"]
                grids = {"exl3-slots": list(itertools.product(stages, repeat=2)),
                         "prefetch": list(itertools.product(rates, repeat=2)),
                         "decode": [(a, b, "light", "20", "8", "8") for a, b in itertools.product(rates, repeat=2)],
                         "exl3-groups": [(s,) for s in "65 1 32 48 64 80 96 128 0".split()]}
                mode = cmd[-2].removeprefix("--tune-")
                tag = spark_tune.TAGS[mode]
                grid = grids[mode]
                if cmd[-1] == "grid":
                    panel = [p for r in range(3) for p in grid[r:] + grid[:r]]
                    suffix = "DISCOVERY_COMPLETE"
                    extra = [3]
                else:
                    panel = [grid[0], *(s.split("/") for s in cmd[-1].split(",")), grid[0]]
                    suffix = "COMPLETE"
                    extra = []
                for rank in range(world):
                    with (out / f"w{world}_r{rank}.log").open("w") as log:
                        for trial, choice in enumerate(panel):
                            for sample, c in enumerate(live):
                                print(tag + "_TRIAL", trial, *choice, sample, c, steps, c * steps,
                                      4, 32, c, steps, c * steps, 1000, 500, "0" * 16, file=log)
                        print(tag + "_" + suffix, rank, world, len(panel), len(live), *extra, file=log)

            launcher = mock.patch.object(spark_search.serve_campaign, "run", side_effect=simulate)
            with launcher as run, contextlib.redirect_stdout(io.StringIO()):
                spark_search.search(args)
                self.assertFalse(args.out.exists())
                args.run = True
                spark_search.search(args)
                summary = json.loads((args.out / "audit.json").read_text())
                self.assertEqual({s["outcome"] for s in summary.values()}, {"tied"})
                args.run, args.review = False, True
                spark_search.search(args)
                self.assertEqual(run.call_count, 6)
                (args.out / "decode-confirm" / "binary.sha256").write_text("d" * 64)
                with self.assertRaisesRegex(ValueError, "different binary"):
                    spark_search.search(args)


class FlagTest(unittest.TestCase):
    def test_local_clocks_and_clipped_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(2):
                # Rank 1's clock has a different epoch. One rail has no
                # transmission in the second part. A flag can precede
                # the all-block stage marker.
                peer = 1 - rank
                path = root / f"serve_rank{rank}.flags.tsv"
                with path.open("w") as f:
                    print(*flag_profile.FIELDS, f"peer{peer}_lane0_ns", f"peer{peer}_lane1_ns", sep="\t", file=f)
                    t = 1000000 * (rank + 1)
                    for part, x, y in [(0, t + 5, t + 30), (1, 0, t + 60)]:
                        print(40, 9, 14, 0, "gather", 32000, part, t, t + 10, t + 80, x, y, sep="\t", file=f)
            report = flag_profile.summarize(root, 2)
            for rank in range(2):
                self.assertEqual(report[rank, "gather"], dict(parts=2, comparable=1, spread_ns=25,
                                 generations=1, stage_ns=10, wait_ns=50, tail_ns=20))
            path.write_text(path.read_text().replace("gather", "scatter"))
            with self.assertRaises(ValueError):
                flag_profile.summarize(root, 2)


if __name__ == "__main__":
    unittest.main()
