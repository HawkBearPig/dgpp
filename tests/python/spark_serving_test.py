"""Selection and deployment gates for the Spark serving search."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import spark_queue as q
import spark_serving as s


def sample(c1=100, c4=200, seconds=1):
    return dict(inputs="same", outputs="greedy", sha="a", source="b",
                rates={("chat", 1): [c1] * 3, ("chat", 4): [c4] * 3},
                times={2048: [seconds] * 3}, mixed={("mixed_long", "decoder"): .5})


class QueuedTest(unittest.TestCase):
    def test_code_hash_covers_the_complete_module_prompt(self):
        phases = []
        for rotation in q.ROTATIONS:
            requests = [dict(prompt_sha256=q.hashlib.sha256(q.serve_load.completion_prompt("code", task).encode()).hexdigest(),
                             endpoint="/v1/completions", status=200, tokens=256,
                             text="def parse(stream): pass", finish="length")
                        for task in q.prompts("code", rotation)]
            phases.append(dict(label="code", rotation=rotation, requests=requests,
                               counts=[[min(i, 4), max(0, i - 4)] for i in range(1, 9)],
                               engine=dict(prompts_prefilled=8, tokens_generated=2048, step_ms=8000,
                                           decode_steps=100, decode_rows=350)))
        q.read_phases(phases, ["code"])
        phases[0]["requests"][0]["prompt_sha256"] = q.hashlib.sha256(q.prompts("code", 0)[0].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "queued workload"):
            q.read_phases(phases, ["code"])

    def test_balanced_orders_and_matched_class_results(self):
        leading = [prompt for n in q.ROTATIONS for prompt in q.prompts("math", n)[:4]]
        self.assertEqual(len(set(leading)), 8)
        self.assertTrue(all(leading.count(prompt) == 2 for prompt in leading))
        phases = []
        for n in q.ROTATIONS:
            requests = [dict(prompt_sha256=q.hashlib.sha256(p.encode()).hexdigest(), status=200, tokens=101,
                             text="answer", finish="length") for p in q.prompts("math", n)]
            phases.append(dict(label="math", rotation=n, requests=requests,
                               counts=[[min(i, 4), max(0, i - 4)] for i in range(1, 9)],
                               engine=dict(prompts_prefilled=8, tokens_generated=808, step_ms=8000,
                                           decode_steps=100, decode_rows=350)))
        baseline = q.read_phases(phases, ["math"])
        changed = copy.deepcopy(phases)
        for phase in changed:
            phase["engine"]["step_ms"] *= .8
        changed[0]["engine"]["decode_rows"] += 1
        fast = q.read_phases(changed, ["math"])
        report = q.compare([baseline, fast, fast, baseline], ["math"])["math"]
        self.assertAlmostEqual(report["median_gain_pct"], 25)
        self.assertEqual([r["same_work"] for r in report["orders"]], [False, True, True, True])
        with self.assertRaisesRegex(ValueError, "transcripts"):
            q.compare([baseline, fast, ("other", fast[1]), baseline], ["math"])
        for transform in (lambda x: x[0]["counts"].pop(), lambda x: x[1]["requests"].reverse(),
                          lambda x: x[0]["engine"].update(tokens_generated=7), lambda x: x.pop()):
            bad = copy.deepcopy(phases)
            transform(bad)
            with self.assertRaises(ValueError):
                q.read_phases(bad, ["math"])

    def test_submission_waits_for_actual_admission(self):
        boot = argparse.Namespace(host="localhost", port=0)
        snapshots = [dict(scheduler=dict(active=a, queued=b)) for a, b in [(0, 1), (1, 0), (2, 6), (4, 4), (3, 1)]]
        with mock.patch.object(q.timed_load, "get", side_effect=snapshots):
            self.assertEqual(q.wait_count(boot, 1, []), [1, 0])
            self.assertEqual(q.wait_count(boot, 8, []), [4, 4])
            with self.assertRaisesRegex(RuntimeError, "unexpected traffic"):
                q.wait_count(boot, 3, [])


class ServingTest(unittest.TestCase):
    def test_transfer_preserves_all_rates_and_no_default_patch(self):
        self.assertEqual(s.kernel_patch(s.BASE), {})
        self.assertEqual(s.kernel_patch(dict(attention="medium", ffn="light")),
                         dict(l2_prefetch_boundary_rate="medium", l2_prefetch_ffn_rate="light"))
        self.assertEqual(s.kernel_patch(dict(up_stages=8, down_stages=4)), dict(exl3_moe_down_stages=4))
        self.assertEqual(s.kernel_patch({"wide_min_rows": 0}), {"exl3_moe_wide_min_rows": 0})

    def test_screen_selects_challengers_and_keeps_specialists(self):
        for first, winner in ((100, "general"), (110, "start")):
            boots = dict(start=sample(first, first * 2), end=sample(first, first * 2),
                         general=sample(104, 208), single=sample(112, 199), batch=sample(93, 225),
                         prompt=sample(99, 190, .9), slow=sample(85, 190), wrong=sample(200, 400))
            boots["wrong"]["outputs"] = "different"
            ranks, rejected = s.screen(boots)
            self.assertEqual(rejected, ["wrong"])
            self.assertEqual(ranks[0]["id"], winner)
            self.assertEqual(set(s.finalists(ranks, 4)), {"general", "prompt", "single", "batch"})
            self.assertIn("slow", [r["id"] for r in ranks])
        for key in ("source", "inputs", "sha"):
            invalid = sample()
            invalid[key] = "wrong"
            with self.assertRaises(ValueError):
                s.screen(dict(start=sample(), end=sample(), challenger=invalid))

    def test_each_phase_can_win_and_noise_or_a_regression_blocks_it(self):
        a = sample()
        self.assertTrue(s.evaluate(sample(105, 215), a, a)["eligible"])
        self.assertTrue(s.evaluate(sample(seconds=.97), a, a)["eligible"])
        for b in [a, sample(105, 198), sample(105, 204, 1.04), sample(98, 200, .94),
                  sample(100.5, 201)]:
            self.assertFalse(s.evaluate(b, a, a)["eligible"])
        win = sample(105, 210)
        self.assertFalse(s.evaluate(win, a, sample(96, 211))["eligible"])
        win["rates"][("chat", 4)] = [220, 210, 190]
        self.assertFalse(s.evaluate(win, a, a)["eligible"])
        win = sample(105, 210)
        win["mixed"][("mixed_long", "decoder")] = .6
        self.assertFalse(s.evaluate(win, a, a)["eligible"])
        win["outputs"] = "different"
        self.assertIn("transcript", s.evaluate(win, a, a)["reason"])

    def test_short_cold_prompts_guard_but_cannot_win_a_chunk_change(self):
        a, b = sample(), sample(seconds=.94)
        for boot in (a, b):
            boot["sizes"] = {512: [520, 538, 501], 2048: [2110, 2150, 2175]}
            boot["times"][512] = [.25] * 3
        self.assertFalse(s.evaluate(b, a, a)["eligible"])
        self.assertTrue(s.evaluate(b, a, a, single_chunk=2048)["eligible"])
        b["times"][512] = [.27] * 3
        self.assertFalse(s.evaluate(b, a, a, single_chunk=2048)["eligible"])
        b["times"][512] = [.22] * 3
        self.assertFalse(s.evaluate(b, a, a, single_chunk=4096)["eligible"])

    def test_idle_arrival_requires_observed_overlap_and_can_veto(self):
        args = dict(prompt_words=6144, decode_tokens=384, arrival_tokens=64, arrivals=2, interval=.25)
        requests = [dict(id=name, name=name, body_sha256=name, output_sha256="answer", ttft_s=2.,
                         usage=dict(completion_tokens=1, prompt_tokens_details=dict(cached_tokens=0)))
                    for name in ("long", "arrival-0", "arrival-1")]
        observations = [dict(id="long", phase=p) for p in ("before_arrival", "after_first_dispatch")]
        report = dict(model="test", arguments=args, runs=[
            dict(trial=i, scenario="sustained_idle", requests=copy.deepcopy(requests),
                 native_prefill_observation=list(observations)) for i in range(3)])
        baseline = dict(sample(), mixed=s.read_mixed(report, "test", "arrival", [], []))
        for count in (1, 2):
            report["runs"][count]["requests"][1]["ttft_s"] = 5.
            probe = dict(sample(), mixed=s.read_mixed(report, "test", "arrival", [], []))
            self.assertEqual(s.admission_guard(probe, baseline, baseline)["passed"], count == 1)
        report["runs"][0]["native_prefill_observation"].pop()
        with self.assertRaisesRegex(ValueError, "overlap"):
            s.read_mixed(report, "test", "arrival", [], [])

    def test_minimum_depth_and_effective_transport_window(self):
        config = Path(__file__).resolve().parents[2] / "deploy/cluster_ergo_exl3-3.08bpw_w4.example.json"
        cfg = s.load(config)
        policies = [cfg["engine"] | patch for patch in s.alternatives(cfg)]
        self.assertEqual({e["mtp_schedule_min_depth"] for e in policies if e["mtp_schedule_per_request"]}, {0})
        self.assertEqual({e["mtp_schedule_min_depth"] for e in policies if not e["mtp_schedule_per_request"]}, {0, 1})
        self.assertTrue(any(e.get("bulk_inflight", 0) > 16 for e in policies))
        cfg["engine"]["mtp_schedule_min_depth"] = 1
        with self.assertRaisesRegex(ValueError, "minimum depth"):
            s.alternatives(cfg)

    def test_run_resume_and_independent_review(self):
        config = Path(__file__).resolve().parents[2] / "deploy/cluster_ergo_exl3-3.08bpw_w4.example.json"
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = argparse.Namespace(config=config, port=18081, resident=None, finalists=2,
                                      out=root / "out", bin=root / "server", reference_bin=root / "release",
                                      run=True, review=False, resume=False)
            args.bin.write_bytes(b"current")
            args.reference_bin.write_bytes(b"old")
            data = {}

            def simulate(path, cfg, binary, phase):
                path.mkdir()
                s.save(path / "status.json", {"ok": True})
                b = sample()
                if path.name.endswith("p00"):
                    b = sample(105, 212)
                if path.name.endswith("p01"):
                    b = sample(98, 202, .90)
                b["sha"] = s.hashlib.sha256(binary.read_bytes()).hexdigest()
                data[path] = b

            with mock.patch.object(s, "measure", side_effect=simulate) as run, \
                    mock.patch.object(s, "read_boot", side_effect=lambda path, *_: data[path]):
                result = s.search(args)
                self.assertEqual(result["shortlist"], "p00")
                plan = s.load(args.out / "plan.json")
                self.assertEqual(result["engine_patch"], plan["patches"]["p00"])
                self.assertEqual(run.call_count, len(plan["patches"]) + 2 + 2 + 4)
                run.reset_mock()
                args.resume = True
                self.assertEqual(s.search(args), result)
                args.bin.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "different executable"):
                    s.search(args)
                args.run, args.resume, args.review = False, False, True
                self.assertEqual(s.search(args), result)
                # Simulate a release that is faster than the candidate
                # executable. The within-build gain alone cannot qualify.
                for name in ("production-before", "production-after"):
                    data[args.out / ("check-" + name)]["rates"] = sample(110, 225)["rates"]
                review = s.search(args)
                self.assertFalse(review["production"]["unchanged"]["passed"])
                self.assertTrue(review["confirmation"]["p00"]["eligible"])
                self.assertIsNone(review["shortlist"])
                self.assertEqual(review["engine_patch"], {})
                run.assert_not_called()

    def test_reference_checks_do_not_average_away_regressions(self):
        left, right = sample(99, 201), sample(101, 199)
        first, last = sample(98, 202), sample(102, 198)
        for b in (first, last):
            b.update(source="new", sha="new")
        self.assertTrue(s.release_guard([first, last], left, right)["passed"])
        # A gain at C1 cannot offset slow C4. Two boots falling below
        # the old C4 rate also fail even if one has a fast prompt.
        for bad in (sample(109, 195), sample(seconds=1.05)):
            self.assertFalse(s.release_guard([bad], left, right)["passed"])
        bad = sample()
        bad["mixed"][("mixed_long", "decoder")] = .6
        self.assertFalse(s.release_guard([bad], left, right)["passed"])
        bad["outputs"] = "other"
        self.assertFalse(s.release_guard([bad], left, right)["passed"])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            s.release_guard([first], left, bad)
        with self.assertRaisesRegex(ValueError, "coverage"):
            s.release_guard([dict(first, mixed={})], left, right)

    def test_bad_world_and_cached_or_incomplete_probes_fail_closed(self):
        cfg = {"world_size": 4, "model": "test"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s.save(root / "deployment.json", cfg)
            s.save(root / "status.json", dict(ok=True))
            (root / "binary.sha256").write_text("a" * 64)
            (root / "source.txt").write_text("e" * 40)
            nodes = [dict(rank=i, host=str(i), pid=42, swap_kib=0, sha="a" * 64) for i in range(4)]
            files = {"nodes-before": nodes, "nodes-after": nodes,
                     "opstreams": dict(match=True, hashes={f"serve_rank{i}.ops": "digest" for i in range(4)})}
            req = dict(status=200, tokens=9, prompt_sha256="prompt", text="answer", finish="length")
            files["decode"] = {"model": "test", "max_tokens": s.SCREEN["steps"],
                               "temperature": 0, "thinking": False, "phases": [
                {"class": k, "concurrency": c, "engine": dict(decode_tokens=8*c, step_ms=100), "requests": [req]*c}
                for k in s.SCREEN["classes"].split(",") for c in (1, 4) for _ in range(s.SCREEN["repeat"])]}
            files["prefill"] = dict(model="test", data_sha256="data", tag="spark-screen",
                                    seed=s.SCREEN["seed"], samples=[
                dict(requested_tokens=n, computed_tokens=n, prefill_ms=500, repeat=i,
                     prompt_sha256="prompt", text="answer", finish="length",
                     usage=dict(prompt_tokens=n, prompt_tokens_details=dict(cached_tokens=0)))
                for n in s.SCREEN["lengths"] for i in range(s.SCREEN["repeat"])])
            for key, data in files.items():
                s.save(root / (key + ".json"), data)
            self.assertTrue(s.read_boot(root, cfg, "screen")["inputs"])
            for key, mutate in [
                    ("nodes-before", lambda x: x[2].update(sha="b" * 64)),
                    ("nodes-after", lambda x: x[0].update(swap_kib=1)),
                    ("nodes-after", lambda x: x[0].update(pid=23)),
                    ("opstreams", lambda x: x["hashes"].update({"serve_rank3.ops": "diff"})),
                    ("opstreams", lambda x: x["hashes"].update({"other": x["hashes"].pop("serve_rank3.ops")})),
                    ("decode", lambda x: x.update(temperature=.4)),
                    ("decode", lambda x: x.update(max_tokens=16)),
                    ("prefill", lambda x: x.update(seed=1234)),
                    ("prefill", lambda x: x["samples"][0].update(repeat=1)),
                    ("decode", lambda x: x["phases"].pop()),
                    ("decode", lambda x: x["phases"][0]["engine"].update(decode_tokens=9)),
                    ("prefill", lambda x: x["samples"][0]["usage"]["prompt_tokens_details"].update(cached_tokens=3))]:
                path = root / (key + ".json")
                data = copy.deepcopy(files[key])
                mutate(data)
                s.save(path, data)
                with self.assertRaises(ValueError):
                    s.read_boot(root, cfg, "screen")
                s.save(path, files[key])


if __name__ == "__main__":
    unittest.main()
