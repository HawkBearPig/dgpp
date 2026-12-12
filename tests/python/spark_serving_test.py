"""Selection and deployment gates for the Spark serving search."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import spark_serving as s


def sample(c1=100, c4=200, seconds=1):
    return dict(inputs="same", outputs="greedy", sha="a", source="b",
                rates={("chat", 1): [c1] * 3, ("chat", 4): [c4] * 3},
                times={2048: [seconds] * 3}, mixed={("mixed_long", "decoder"): .5})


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

    def test_bad_world_and_cached_or_incomplete_probes_fail_closed(self):
        cfg = {"world_size": 4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s.save(root / "deployment.json", cfg)
            s.save(root / "status.json", dict(ok=True))
            (root / "binary.sha256").write_text("a" * 64)
            (root / "source.txt").write_text("e" * 40)
            nodes = [dict(rank=i, swap_kib=0, sha="a" * 64) for i in range(4)]
            files = {"nodes-before": nodes, "nodes-after": nodes,
                     "opstreams": dict(match=True, hashes={str(i): "digest" for i in range(4)})}
            req = dict(status=200, tokens=9, prompt_sha256="prompt", text="answer", finish="length")
            files["decode"] = {"phases": [
                {"class": k, "concurrency": c, "engine": dict(decode_tokens=8*c, step_ms=100), "requests": [req]*c}
                for k in s.SCREEN["classes"].split(",") for c in (1, 4) for _ in range(s.SCREEN["repeat"])]}
            files["prefill"] = dict(data_sha256="data", tag="screen", seed=7, samples=[
                dict(requested_tokens=n, computed_tokens=n, prefill_ms=500,
                     usage=dict(prompt_tokens=n, prompt_tokens_details=dict(cached_tokens=0)))
                for n in s.SCREEN["lengths"] for _ in range(s.SCREEN["repeat"])])
            for key, data in files.items():
                s.save(root / (key + ".json"), data)
            self.assertTrue(s.read_boot(root, cfg, "screen")["inputs"])
            for key, mutate in [
                    ("nodes-before", lambda x: x[2].update(sha="b" * 64)),
                    ("nodes-after", lambda x: x[0].update(swap_kib=1)),
                    ("opstreams", lambda x: x["hashes"].update({"3": "diff"})),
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
