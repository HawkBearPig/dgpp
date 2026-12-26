"""CPU-only checks for the TP4 replay report. Run with unittest discover."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replay_report import summarize


class ReplayReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for rank in range(4):
            (self.root / f"serve_rank{rank}.ops").write_text("T id 7 1\n")
            lines = ["HY41_REPLAY error previous run", "INFO  model tencent/Hy4.1-flash"]
            for step in range(8 * 3):
                call = step // 2
                active = int(call % 4 in (1, 2))
                times = "26 25 24 23 17 22" if active else "26 0 0 0 0 0"
                lines.append(f"HY41_REPLAY result {rank} 1 {call} {active} 0 {times} {656 * active}")
            (self.root / f"serve_r{rank}.log").write_text("\n".join(lines))
        self.phase = {
            "engine": {"decode_steps": 3, "decode_tokens": 3, "decode_rows": 3,
                       "prompt_tokens": 1, "prompt_tokens_computed": 1},
            "requests": [{"status": 200, "text": "hello", "prompt_sha256": "example",
                          "usage": {"prompt_tokens": 1, "completion_tokens": 4,
                                    "prompt_tokens_details": {"cached_tokens": 0}}}],
        }
        self.measured = self.root / "measured.json"
        self.control = self.root / "control.json"
        self.control.write_text(json.dumps({"phases": [self.phase]}))

    def report(self):
        self.measured.write_text(json.dumps({"phases": [self.phase] * 8}))
        with redirect_stdout(StringIO()) as output:
            summarize(self.root, [(self.measured, self.control)])
        return output.getvalue()

    def test_balanced(self):
        self.assertIn("Matched 3 positions", self.report())

    def test_weight_scans(self):
        for rank in range(4):
            path = self.root / f"serve_r{rank}.log"
            with path.open("a") as out:
                for step in range(8 * 3):
                    call = step // 2
                    if call % 4 in (1, 2):
                        out.write(f"\nHY41_WEIGHTS {rank} 1 {call} 2628132864 18 19 20 21 22 1")
        report = self.report()
        self.assertIn("FlatGB/s", report)
        self.assertIn("4.3693", report)
        path = self.root / "serve_r0.log"
        log = path.read_text()
        for before, after in (("1 1 2628", "1 2 2628"), (" 18 ", " nan "), (" 2628", " 2928")):
            with self.subTest(change=after):
                path.write_text(log.replace(before, after, 1))
                with self.assertRaisesRegex(ValueError, "weight scan|inventory"):
                    self.report()

    def test_rank_streams(self):
        (self.root / "serve_rank1.ops").write_text("T id 8 1\n")
        with self.assertRaisesRegex(ValueError, "operation streams"):
            self.report()

    def test_bad_record(self):
        path = self.root / "serve_r3.log"
        log = path.read_text()
        for old, new in ((" 0 26 ", " 1 26 "), (" 26 ", " nan "), (" 656", " 657"),
                         (" 25 24 23 ", " 25 24 "), (" 1 1 0 26", " 1 0 0 26")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                path.write_text(log.replace(old, new, 1))
                self.report()

    def test_response_must_match(self):
        self.phase["requests"][0]["text"] = "changed"
        with self.assertRaisesRegex(ValueError, "identical"):
            self.report()

    def test_reject_cache_hit(self):
        self.phase["requests"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "cold"):
            self.report()


if __name__ == "__main__":
    unittest.main()
