import unittest
from copy import deepcopy

from spec_policy import corpus, match, paired_interval


def phase(key):
    name, index, limit = key
    request = dict(status=200, prompt_sha256=f"{name}-{index}", text="answer",
                   usage=dict(prompt_tokens=31, completion_tokens=limit,
                              prompt_tokens_details=dict(cached_tokens=0)))
    n = limit // 2
    engine = dict(prompt_tokens=31, prompt_tokens_computed=31, decode_tokens=limit-1,
                  decode_steps=n, decode_rows=n, step_ms=32*n, prefill_ms=100,
                  spec_decode=dict(attempts=[n, 0, 0], accepts=[n-1, 0, 0]))
    return {"class": name, "index": index, "requests": [request], "concurrency": 1, "engine": engine}


class PolicyTest(unittest.TestCase):
    def test_resample_whole_pairs_within_class(self):
        pairs = [(key, phase(key), phase(key)) for key in corpus(False)[:40]]
        for idx, (_, a, b) in enumerate(pairs):
            b["engine"]["step_ms"] = idx + 1
            a["engine"]["step_ms"] = 2 * (idx + 1)
        self.assertEqual(paired_interval(pairs), (100., 100.))
        self.assertIsNone(paired_interval(pairs[:1]))
        self.assertIsNone(paired_interval([pairs[0], pairs[0]]))
        opposite = [(key, b, a) for key, a, b in pairs]
        self.assertEqual(paired_interval(pairs + opposite), (0., 0.))

    def test_equal_outputs_can_take_different_paths(self):
        for long, size in [(False, 45), (True, 16)]:
            before = [phase(key) for key in corpus(long)]
            after = deepcopy(before)
            e = after[0]["engine"]
            e["decode_steps"] += 1
            e["decode_rows"] += 1
            e["spec_decode"]["accepts"][0] -= 1
            self.assertEqual(len(match(before, after, long)), size)

    def test_require_same_complete_cold_workload(self):
        original = [phase(key) for key in corpus(False)]
        for field in ("reorder", "short", "reply", "depth", "cached"):
            changed = deepcopy(original)
            item = changed[0]
            if field == "reorder":
                changed.reverse()
            if field == "short":
                changed.pop()
            if field == "reply":
                item["requests"][0]["text"] += "x"
            if field == "depth":
                item["engine"]["spec_decode"]["attempts"][2] = 3
            if field == "cached":
                item["requests"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 7
            with self.subTest(field=field), self.assertRaises(ValueError):
                match(original, changed, False)


if __name__ == "__main__":
    unittest.main()
