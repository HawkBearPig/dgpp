import unittest
from copy import deepcopy

import spec_wait as wait


STEPS = 40


class SpecWaitTest(unittest.TestCase):
    def samples(self, nsteps=STEPS):
        for w in range(1, 5):
            yield f"HY41_LAYER layout 2 {w} 0 0 0 {1068288 * w}"
        for i in range(nsteps * wait.REPEATS):
            arm = wait.mode(i, nsteps, wait.WAITS)
            j = i % nsteps
            start = 62 + 5 * (j // 2) + 3 * (j % 2)
            yield f"HY41_WAIT 2 {4-j%2} {i} {arm} {start} {start+3-j%2} 39.9 0 -1 0"

    def test_width_change_requires_the_correct_period(self):
        positions, values = wait.samples(self.samples(43), 2, 43)
        self.assertEqual((len(positions), len(values)), (43, 43 * wait.REPEATS))
        with self.assertRaises(ValueError):
            wait.samples(self.samples(43), 2, 40)

    def test_position_and_payload_checks(self):
        lines = list(self.samples())
        positions, values = wait.samples(lines, 2)
        self.assertEqual(len(positions), 40)
        self.assertEqual(len(values), 1240)
        for old, new in [("WAIT 2 3", "WAIT 2 4"), ("39.9", "nan"), ("0 -1 0", "1 4 8"),
                         ("160 162", "159 162"), ("WAIT 2 ", "WAIT 1 ")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                wait.samples(lines[:-1] + [lines[-1].replace(old, new)], 2)
        with self.assertRaises(ValueError):
            wait.samples(lines[:-1], 2)

    def test_first_burst_can_adapt_before_recording(self):
        positions, _ = wait.samples(self.samples(), 2)
        request = dict(status=200, prompt_sha256="code", text="reply",
                       usage=dict(prompt_tokens=62, completion_tokens=100,
                                  prompt_tokens_details=dict(cached_tokens=0)))
        phase = dict(concurrency=1, requests=[request],
                     engine=dict(prompt_tokens=62, prompt_tokens_computed=62, prefill_ms=10,
                                 decode_steps=40, decode_rows=40, step_ms=1500, decode_tokens=99,
                                 spec_decode=dict(attempts=[40, 40, 20], accepts=[40, 20, 0])))
        phases = [deepcopy(phase) for _ in range(32)]
        phases[0]["engine"]["spec_decode"]["attempts"][2] += 1
        wait.check_workload(phases, phase, positions)
        phases[-1]["engine"]["spec_decode"]["accepts"][1] += 1
        with self.assertRaisesRegex(ValueError, "acceptance"):
            wait.check_workload(phases, phase, positions)
