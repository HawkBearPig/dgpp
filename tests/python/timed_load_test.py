#!/usr/bin/env python3
"""Counter publication regressions, with a fake clock and a local SSE fixture."""
from contextlib import ExitStack, contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import timed_load
import serve_c1_probe


def snapshot(prompts=10, tokens=100, **changes):
    return {"active": 0, "queued": 0, "prompts_prefilled": prompts,
            "tokens_generated": tokens, "step_ms": 100., "prefill_ms": 50.,
            "decode_steps": 50, "decode_rows": 50, "prompt_tokens": 500,
            "prompt_tokens_computed": 500, **changes}


class ReconciliationTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.get = stack.enter_context(patch.object(timed_load, "get"))
        stack.enter_context(patch.object(timed_load.time, "monotonic", side_effect=lambda: self.now))
        self.sleep = stack.enter_context(patch.object(timed_load.time, "sleep", side_effect=self.advance))
        self.before = snapshot()
        self.requests = [{"tokens": 320}] * 4
        self.done = snapshot(14, 1380, step_ms=2100.)

    def advance(self, seconds):
        self.now += seconds

    def reads(self, *values):
        sequence = iter(values)
        self.get.side_effect = lambda *a, **k: {"scheduler": next(sequence, values[-1])}

    def reconcile(self, **kwargs):
        return timed_load.reconciled_metrics("host", 1, self.before, self.requests, **kwargs)

    def test_ready_snapshot_needs_one_read_and_no_sleep(self):
        self.reads(self.done)
        self.assertEqual(self.reconcile(), self.done)
        self.get.assert_called_once_with("host", 1, "/v1/metrics", timeout=5)
        self.sleep.assert_not_called()

    def test_identical_stale_reads_and_two_token_tail_do_not_establish_readiness(self):
        late = {**self.done, "tokens_generated": 1378, "step_ms": 2090.}
        self.reads(self.before, self.before, late, late, late, self.done)
        self.assertEqual(self.reconcile(), self.done)
        self.assertEqual(self.get.call_count, 6)
        self.assertEqual(self.sleep.call_count, 5)

    def test_both_counters_and_idle_gauges_must_match(self):
        self.reads({**self.done, "prompts_prefilled": 13},
                   {**self.done, "active": 1}, {**self.done, "queued": 1}, self.done)
        self.assertEqual(self.reconcile(), self.done)
        self.assertEqual(self.get.call_count, 4)

    def test_stale_counter_deadline_reports_expected_and_observed_without_real_sleep(self):
        self.reads({**self.done, "tokens_generated": 1378})
        with self.assertRaisesRegex(RuntimeError, "deadline.*1280.*1278.*active/queued"):
            self.reconcile(timeout=.025)
        self.assertEqual(self.get.call_count, 3)
        self.assertAlmostEqual(self.now, .025)
        self.assertAlmostEqual(self.get.call_args.kwargs["timeout"], .005)

    def test_overshoot_and_counter_reset_fail_immediately(self):
        for field, value, reason in (("prompts_prefilled", 15, "unexpected"),
                                     ("tokens_generated", 1381, "unexpected"),
                                     ("tokens_generated", 99, "regressed"),
                                     ("prompts_prefilled", 9, "regressed")):
            with self.subTest(field=field, value=value):
                self.reads({**self.done, field: value})
                with self.assertRaisesRegex(RuntimeError, reason + ".*expected delta.*observed delta"):
                    self.reconcile()
        self.sleep.assert_not_called()

    def test_http_timeout_and_slow_response_cannot_extend_the_deadline(self):
        self.get.side_effect = TimeoutError("socket timed out")
        with self.assertRaisesRegex(RuntimeError, "timed out reading.*1280"):
            self.reconcile()
        def slow(*args, **kwargs):
            self.advance(kwargs["timeout"])
            return {"scheduler": self.done}
        self.get.side_effect = slow
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            self.reconcile()
        self.sleep.assert_not_called()

    def test_initial_baseline_requires_idle_and_timeout_must_be_valid(self):
        self.reads({**self.before, "active": 1})
        with self.assertRaisesRegex(RuntimeError, "expected an idle scheduler"):
            timed_load.reconciled_metrics("host", 1, timeout=.025)
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.reconcile(timeout=value)

    def test_phase_keeps_client_report_and_engine_formula(self):
        report = {"concurrency": 4, "requests": self.requests,
                  "metrics": {"wall_tokens_per_s": 42}, "class": "prose"}
        def phase(*args):
            args[-1].append(report.copy())
            return 42
        self.reads(self.before, {**self.done, "tokens_generated": 1378}, self.done)
        reports = []
        with patch.object(timed_load.serve_load, "phase", side_effect=phase), redirect_stdout(io.StringIO()):
            rate = timed_load.TimedLoad().phase("host", 1, "model", 4, 320, False, 0, reports=reports)
        self.assertEqual(rate, 42)
        self.assertEqual({k: v for k, v in reports[0].items() if k != "engine"}, report)
        self.assertEqual(reports[0]["engine"]["decode_tokens"], 1276)
        self.assertEqual(reports[0]["engine"]["tokens_per_s"], 638)

    def test_foreign_work_between_phases_is_not_silently_absorbed(self):
        load = timed_load.TimedLoad()
        load.previous = self.done
        self.reads(snapshot(15, 1388))
        reports = []
        with patch.object(timed_load.serve_load, "phase") as phase:
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                load.phase("host", 1, "model", 1, 8, False, 0, reports=reports)
        phase.assert_not_called()
        self.assertEqual(reports, [])

    def test_phase_reports_draft_position_deltas_with_variable_depth(self):
        def phase(*args):
            args[-1].append({"concurrency": 4, "requests": self.requests})
            return 42
        prev = dict(depth=3, num_draft_tokens_per_pos_total=[40, 31, 27],
                    num_accepted_tokens_per_pos_total=[36, 21, 15])
        cur = dict(depth=3, num_draft_tokens_per_pos_total=[160, 91, 27],
                   num_accepted_tokens_per_pos_total=[104, 52, 15])
        self.reads(dict(self.before, spec_decode=prev), dict(self.done, spec_decode=cur))
        reports = []
        with patch.object(timed_load.serve_load, "phase", side_effect=phase), redirect_stdout(io.StringIO()) as log:
            timed_load.TimedLoad().phase("host", 1, "model", 4, 320, False, 0, reports=reports)
        self.assertEqual(reports[0]["engine"]["spec_decode"], {"attempts": [120, 60, 0], "accepts": [68, 31, 0]})
        self.assertIn("p1 68/120 p2 31/60", log.getvalue())
        self.assertNotIn("p3 0/0", log.getvalue())

    def test_draft_counts_require_compatible_counters(self):
        plain = {"spec_decode": {"depth": 0}}
        self.assertIsNone(timed_load.draft_counts(plain, plain))
        prev = dict(depth=1, num_draft_tokens_per_pos_total=[50], num_accepted_tokens_per_pos_total=[25])
        for cur in (plain["spec_decode"], dict(prev, num_draft_tokens_per_pos_total=[]),
                    dict(prev, num_accepted_tokens_per_pos_total=[24]),
                    dict(prev, num_accepted_tokens_per_pos_total=[26])):
            with self.subTest(cur=cur), self.assertRaises(RuntimeError):
                timed_load.draft_counts({"spec_decode": prev}, {"spec_decode": cur})

    def test_unreconciled_phase_does_not_append_a_result(self):
        def phase(*args):
            args[-1].append({"concurrency": 4, "requests": self.requests})
        self.reads(self.before, snapshot(15, 1381))
        reports = []
        with patch.object(timed_load.serve_load, "phase", side_effect=phase):
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                timed_load.TimedLoad().phase("host", 1, "model", 4, 320, False, 0, reports=reports)
        self.assertEqual(reports, [])

    def test_invalid_engine_time_never_produces_a_rate(self):
        def phase(*args):
            args[-1].append({"concurrency": 4, "requests": self.requests})
        for elapsed in (0, -1, float("nan"), float("inf")):
            with self.subTest(elapsed=elapsed):
                self.reads(self.before, {**self.done, "step_ms": self.before["step_ms"] + elapsed})
                reports = []
                with patch.object(timed_load.serve_load, "phase", side_effect=phase):
                    with self.assertRaisesRegex(RuntimeError, "no measurable decode work"):
                        timed_load.TimedLoad().phase("host", 1, "model", 4, 320, False, 0, reports=reports)
                self.assertEqual(reports, [])


@contextmanager
def serving_fixture(delayed, isolation_change=None, require_default_thinking=False, *,
                    counter_overshoot_at=None, thinking_fallback_requests=0):
    """Publish the final two tokens only on the third metrics read after work."""
    lock = threading.Lock()
    state = {"current": snapshot(), "pending_reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, content_type, body):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                value = {"data": [{"id": "fixture"}]}
            elif self.path == "/v1/metrics":
                with lock:
                    meters = state["current"].copy()
                    if state["pending_reads"]:
                        state["pending_reads"] -= 1
                        meters["tokens_generated"] -= 2
                        meters["step_ms"] -= 4
                    value = {"scheduler": meters}
            else:
                self.send_error(404)
                return
            self.reply("application/json", json.dumps(value).encode())

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                fallback = require_default_thinking or len(state["requests"]) < thinking_fallback_requests
            if fallback and "chat_template_kwargs" in request:
                self.send_error(400, "enable_thinking is unsupported")
                return
            tokens = request["max_tokens"]
            text = "fixture answer"
            with lock:
                if isolation_change:
                    text = "answer 雪\n  exact whitespace"
                    if state["requests"]:
                        if isolation_change == "text":
                            text = "answer 雪\n  changed whitespace 🧪"
                        elif isolation_change == "prefix":
                            text += " extended"
                        elif isolation_change == "tokens":
                            tokens -= 1
                state["requests"].append(request)
                m = state["current"]
                m["prompts_prefilled"] += 1
                m["tokens_generated"] += tokens
                if len(state["requests"]) == counter_overshoot_at:
                    m["tokens_generated"] += 1
                m["step_ms"] += (tokens - 1) * 2
                m["decode_steps"] += tokens - 1
                m["decode_rows"] += tokens - 1
                m["prefill_ms"] += 3
                m["prompt_tokens"] += 20
                m["prompt_tokens_computed"] += 20
                state["pending_reads"] = 2 if delayed else 0
            if self.path == "/v1/completions":
                prompt = request["prompt"]
                if prompt.endswith("```json\n"):
                    text = '[{"country": "Italy"}, {"country": "Spain"}, {"country": "G'
                elif prompt.startswith('"""'):
                    text = "def parse(stream):\n    return list(stream)"
                output = {"text": text}
            else:
                output = {"delta": {"content": text}}
            events = [
                {"choices": [{**output, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "length"}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": tokens}},
            ]
            body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            self.reply("text/event-stream", (body + "data: [DONE]\n\n").encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield server.server_port, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class TimedLoadCliTest(unittest.TestCase):
    def test_nano_completion_starts_at_visible_answer(self):
        model = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        client = timed_load.serve_load
        task = client.CLASSES["prose"][0]
        with serving_fixture(False, require_default_thinking=True) as (port, state):
            result = {}
            client.stream_one("127.0.0.1", port, model, task, 256, False, result, prompt_class="prose")
            body, = state["requests"]
            self.assertEqual(body["prompt"],
                             f"[INST]{task}\n\nWrite at least 500 words.[/INST][THINK][/THINK]")
            self.assertEqual(body["max_tokens"], 256)
            self.assertNotIn("stop", body)
            text = "Answer.[INST]Another turn.[/INST]"
            with self.assertRaisesRegex(RuntimeError, "another turn"):
                client.check_class_output("prose", dict(result, content=text, text=text))
            self.assertEqual(client.completion_prompt("math", task, model), body["prompt"])
            self.assertEqual(client.completion_prompt("json", task, model), client.completion_prompt("json", task))
            chat = client.completion_prompt("chat", task, model)
            self.assertIn("at least 500 words", chat)
            self.assertTrue(chat.endswith(f"{task}\n\n## Detailed explanation\n\n"))
            code = client.completion_prompt("code", task, model)
            self.assertIn(f"{task} Start with a function or class definition", code)
            self.assertTrue(code.endswith("from __future__ import annotations\n\n"))

    def test_glimmer_fallback_prefills_a_visible_recipient(self):
        client = timed_load.serve_load
        for model in client.GLIMMER_MODELS:
            with serving_fixture(False, require_default_thinking=True) as (port, state):
                task = client.CLASSES["prose"][2]
                result = {}
                client.stream_one("127.0.0.1", port, model, task, 256, False,
                                  result, prompt_class="prose")
                body, = state["requests"]
                self.assertEqual(body["prompt"],
                                 f"<|begin_of_text|><|start|>user<|message|>{task}\n\n"
                                 "Write at least 500 words.<|eot|><|start|>assistant to=user<|message|>")
                self.assertEqual(body["max_tokens"], 256)
                self.assertNotIn("stop", body)
                for label in ("prose", "math", "chat"):
                    self.assertEqual(body["prompt"], client.completion_prompt(label, task, model))
                for label in ("json", "code"):
                    self.assertEqual(client.completion_prompt(label, task, model),
                                     client.completion_prompt(label, task))
                for header in ("### Instruction", "### Response (at least 500 words)",
                               "<|start|>assistant to=self<|message|>"):
                    text = f"Answer.\n\n{header}\nAnother turn."
                    with self.assertRaisesRegex(RuntimeError, "another turn"):
                        client.check_class_output("prose", dict(result, content=text, text=text))

    def test_c1_probe_uses_the_same_code_fallback(self):
        with serving_fixture(False, require_default_thinking=True) as (port, state):
            task = timed_load.serve_load.CLASSES["code"][0]
            sample = serve_c1_probe.measure("127.0.0.1", port, "fixture", task, 256, prompt_class="code")
            self.assertEqual(state["requests"][0]["prompt"], timed_load.serve_load.completion_prompt("code", task))
            self.assertEqual(sample["decode_tokens"], 255)

    def test_code_class_uses_python_completion_at_the_standard_cap(self):
        client = timed_load.serve_load
        avifenesh = "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"
        cases = (
            (avifenesh, "code", False, True),
            (avifenesh, "prose", False, False),
            (avifenesh, "code", True, False),
            ("Qwen4-35B-A3B", "code", False, True),
            ("Qwen4-35B-A3B", "prose", False, False),
            ("Qwen4-35B-A3B", "code", True, False),
            ("fixture", "code", False, False),
        )
        with serving_fixture(False) as (port, state):
            for model, label, think, completion in cases:
                task = client.CLASSES[label][0]
                result = {}
                client.stream_one("127.0.0.1", port, model, task, 256, think, result, prompt_class=label)
                self.assertNotIn("error", result)
                self.assertFalse(result["thinking_switch_unsupported"])
                body = state["requests"][-1]
                self.assertEqual(body["max_tokens"], 256)
                if completion:
                    self.assertEqual(result["endpoint"], "/v1/completions")
                    self.assertNotIn("messages", body)
                    self.assertNotIn("chat_template_kwargs", body)
                    self.assertEqual(body["prompt"], client.completion_prompt("code", task))
                    self.assertEqual(result["prompt_sha256"], hashlib.sha256(body["prompt"].encode()).hexdigest())
                    client.check_class_output(label, result)
                else:
                    self.assertEqual(result["endpoint"], "/v1/chat/completions")
                    self.assertEqual(body["messages"][0]["content"], task)
            self.assertEqual(len(state["requests"]), len(cases))

    def test_hy41_and_ling_code_request_a_definition_in_chat(self):
        client = timed_load.serve_load
        with serving_fixture(False) as (port, state):
            for model, label, think in (
                ("tencent/Hy4.1-flash", "code", False),
                ("RadixArk/Hy4.1-flash-NVFP4", "code", False),
                ("RadixArk/Hy4.1-flash-NVFP4", "code", True),
                ("RadixArk/Hy4.1-flash-NVFP4", "json", False),
                ("Xylolabs/Ling-3.3-flash-NVFP4", "code", False),
                ("Xylolabs/Ling-3.3-flash-NVFP4", "code", True),
                ("Xylolabs/Ling-3.3-flash-NVFP4", "json", False),
            ):
                task = client.CLASSES[label][0]
                result = {}
                client.stream_one("127.0.0.1", port, model, task, 256,
                                  think, result, prompt_class=label)
                self.assertNotIn("error", result)
                self.assertEqual(result["endpoint"], "/v1/chat/completions")
                body = state["requests"][-1]
                expected = task
                if label == "code" and not think:
                    expected += " Output only Python code. Start with a function or class definition immediately after any imports."
                self.assertEqual(body["messages"], [{"role": "user", "content": expected}])
                self.assertEqual(body["max_tokens"], 256)
                self.assertEqual(result["prompt_sha256"], hashlib.sha256(expected.encode()).hexdigest())

    def test_code_fallback_prefills_the_task_and_measures_only_generated_source(self):
        with tempfile.TemporaryDirectory() as directory, serving_fixture(False, require_default_thinking=True) as (port, state):
            output = Path(directory) / "code.json"
            result = subprocess.run([
                sys.executable, str(ROOT / "scripts/timed_load.py"), "127.0.0.1", str(port),
                "--warm", "0", "--concurrency", "1", "--classes", "code", "--max-tokens", "256",
                "--json-out", str(output)], cwd=directory, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            body, = state["requests"]
            self.assertNotIn("messages", body)
            self.assertNotIn("chat_template_kwargs", body)
            task = timed_load.serve_load.CLASSES["code"][0]
            self.assertEqual(body["prompt"], f'"""{task}"""\n\nfrom __future__ import annotations\n\n')
            phase, = json.loads(output.read_text())["phases"]
            request, = phase["requests"]
            self.assertEqual(request["endpoint"], "/v1/completions")
            self.assertTrue(request["thinking_switch_unsupported"])
            self.assertFalse(request["thinking"])
            self.assertEqual(request["prompt_sha256"], hashlib.sha256(body["prompt"].encode()).hexdigest())
            self.assertEqual(request["content"], "def parse(stream):\n    return list(stream)")
            self.assertEqual(phase["engine"]["decode_tokens"], 255)

    def test_every_class_falls_back_to_visible_completion_and_hashes_the_wire_prompt(self):
        with tempfile.TemporaryDirectory() as directory, serving_fixture(False, require_default_thinking=True) as (port, state):
            output = Path(directory) / "classes.json"
            result = subprocess.run([
                sys.executable, str(ROOT / "scripts/timed_load.py"), "127.0.0.1", str(port),
                "--warm", "0", "--classes", "all", "--concurrency", "1", "--max-tokens", "256",
                "--json-out", str(output)], cwd=directory, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(output.read_text())
            self.assertFalse(report["thinking"])
            self.assertEqual(len(state["requests"]), 5)
            for body, phase in zip(state["requests"], report["phases"], strict=True):
                request, = phase["requests"]
                self.assertEqual(request["endpoint"], "/v1/completions")
                self.assertIn(timed_load.serve_load.CLASSES[phase["class"]][0], body["prompt"])
                self.assertEqual(request["prompt_sha256"], hashlib.sha256(body["prompt"].encode()).hexdigest())
                self.assertEqual(phase["engine"]["decode_tokens"], 255)
                if phase["class"] == "json":
                    self.assertTrue(body["prompt"].endswith("```json\n"))
                    self.assertTrue(request["content"].startswith('[{"country"'))

    def test_mixed_sweep_without_warmup_or_isolation(self):
        for flags in ([], ["--isolation", "1"]):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "mixed.json"
                with self.subTest(flags=flags), serving_fixture(delayed=False) as (port, state):
                    result = subprocess.run([
                        sys.executable, str(ROOT / "scripts/timed_load.py"), "127.0.0.1", str(port),
                        "--warm", "0", "--concurrency", "1,4", "--max-tokens", "8", *flags,
                        "--json-out", str(output)], cwd=directory, text=True, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    report = json.loads(output.read_text())
                    self.assertNotIn("isolation", report)
                    self.assertEqual(len(state["requests"]), 5)
                    self.assertEqual([p["class"] for p in report["phases"]], ["mixed", "mixed"])
                    self.assertEqual([p["engine"]["tokens_per_s"] for p in report["phases"]], [500, 500])

    def test_warmup_isolation_repeated_classes_preserve_work(self):
        scripts = [ROOT / "scripts/serve_load.py", ROOT / "scripts/timed_load.py"]
        runs = []
        with tempfile.TemporaryDirectory(prefix="dgpp timed load ") as directory:
            for script in scripts:
                with self.subTest(script=script), serving_fixture(delayed=True) as (port, state):
                    output = Path(directory) / "report.json"
                    result = subprocess.run([
                        sys.executable, str(script), "127.0.0.1", str(port),
                        "--warm", "1", "--isolation", "4", "--concurrency", "1,4",
                        "--classes", "prose,code", "--repeat", "2", "--max-tokens", "8",
                        "--json-out", str(output)], cwd=directory, text=True, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    report = json.loads(output.read_text())
                    isolation = report["isolation"]
                    self.assertTrue(isolation["matched"])
                    self.assertTrue(isolation["text_match"])
                    self.assertTrue(isolation["token_count_match"])
                    self.assertIsNone(isolation["first_difference_char"])
                    self.assertEqual(len(isolation["batched"]), 4)
                    self.assertEqual(len(report["phases"]), 8)
                    self.assertEqual(len(state["requests"]), 26)
                    if script.name == "timed_load.py":
                        for phase in report["phases"]:
                            engine = phase["engine"]
                            self.assertEqual(engine["tokens_generated"], 8 * phase["concurrency"])
                            self.assertEqual(engine["decode_tokens"], 7 * phase["concurrency"])
                            self.assertEqual(engine["tokens_per_s"], 500)
                    # Arrival order across worker threads is intentionally unconstrained.
                    runs.append(sorted(json.dumps(r, sort_keys=True) for r in state["requests"]))
            self.assertEqual(runs[0], runs[1])

    def test_isolation_failure_saves_complete_diagnostics_before_exit(self):
        for script in ("serve_load.py", "timed_load.py"):
            for change in ("text", "prefix", "tokens"):
                with self.subTest(script=script, change=change), tempfile.TemporaryDirectory() as directory:
                    fallback = change == "text"
                    stdout_encoding = "ascii" if script == "serve_load.py" else "utf-8"
                    with serving_fixture(False, change, fallback) as (port, state):
                        output = Path(directory) / "failed.json"
                        result = subprocess.run([
                            sys.executable, str(ROOT / "scripts" / script), "127.0.0.1", str(port),
                            "--warm", "0", "--isolation", "2", "--concurrency", "1",
                            "--max-tokens", "8", "--temperature", "0.7", "--json-out", str(output)],
                            cwd=directory, text=True, capture_output=True, encoding="utf-8", timeout=20,
                            env={**os.environ, "PYTHONIOENCODING": stdout_encoding})
                        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                        self.assertIn("transcript isolation failed", result.stderr)
                        report = json.loads(output.read_text())
                        self.assertEqual(report["schema_version"], 1)
                        self.assertEqual(report["phases"], [])
                        self.assertEqual(report["temperature"], .7)
                        self.assertFalse(report["thinking"])
                        self.assertFalse(report["thinking_requested"])
                        self.assertFalse(report["thinking_switch_unsupported"])
                        self.assertEqual(len(state["requests"]), 3)
                        isolation = report["isolation"]
                        self.assertFalse(isolation["matched"])
                        self.assertEqual(isolation["concurrency"], 2)
                        self.assertEqual(isolation["text_match"], change == "tokens")
                        self.assertEqual(isolation["token_count_match"], change != "tokens")
                        alone = isolation["alone"]
                        batched = isolation["batched"]
                        self.assertEqual(alone["text"], "answer 雪\n  exact whitespace")
                        expected = {"text": "answer 雪\n  changed whitespace 🧪",
                                    "prefix": alone["text"] + " extended", "tokens": alone["text"]}[change]
                        self.assertEqual(batched[0]["text"], expected)
                        self.assertEqual(batched[0]["tokens"], 7 if change == "tokens" else 8)
                        first_difference = {"text": 11, "prefix": len(alone["text"]), "tokens": None}[change]
                        self.assertEqual(isolation["first_difference_char"], first_difference)
                        if first_difference is None:
                            self.assertNotIn("first difference at char", result.stdout)
                            self.assertIn("completion token counts differ: alone 8 | batched 7", result.stdout)
                        else:
                            self.assertIn(f"first difference at char {first_difference}:", result.stdout)
                        if change == "text":
                            self.assertIn(r"\U0001f9ea" if stdout_encoding == "ascii" else "🧪", result.stdout)
                        captured = [r["request"] for r in [alone] + batched]
                        self.assertEqual(sorted(map(json.dumps, captured)),
                                         sorted(map(json.dumps, state["requests"])))
                        self.assertTrue(all(r["temperature"] == 0 for r in captured))
                        self.assertEqual("chat_template_kwargs" in captured[0], not fallback)
                        for response in [alone] + batched:
                            self.assertEqual(response["thinking"], "server_default" if fallback else False)
                            self.assertEqual(response.get("thinking_switch_unsupported", False), fallback)

    def test_isolation_counter_failure_preserves_comparison_and_reason(self):
        for change in (None, "text"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                with serving_fixture(False, change, counter_overshoot_at=3) as (port, state):
                    output = Path(directory) / "counters.json"
                    result = subprocess.run([
                        sys.executable, str(ROOT / "scripts/timed_load.py"), "127.0.0.1", str(port),
                        "--warm", "0", "--isolation", "2", "--concurrency", "1",
                        "--max-tokens", "8", "--json-out", str(output)],
                        cwd=directory, text=True, capture_output=True, encoding="utf-8", timeout=20,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("scheduler counters include unexpected requests or tokens", result.stderr)
                    report = json.loads(output.read_text())
                    self.assertEqual(report["phases"], [])
                    isolation = report["isolation"]
                    self.assertEqual(isolation["matched"], change is None)
                    self.assertIn(isolation["counter_reconciliation_error"], result.stderr)
                    responses = [isolation["alone"]] + isolation["batched"]
                    self.assertEqual(len(state["requests"]), 3)
                    self.assertEqual(sorted(map(json.dumps, [r["request"] for r in responses])),
                                     sorted(map(json.dumps, state["requests"])))
                    self.assertTrue(all(r["tokens"] == 8 and r["text"] for r in responses))

    def test_isolation_thinking_fallback_does_not_change_phase_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            with serving_fixture(False, thinking_fallback_requests=3) as (port, state):
                output = Path(directory) / "thinking.json"
                result = subprocess.run([
                    sys.executable, str(ROOT / "scripts/timed_load.py"), "127.0.0.1", str(port),
                    "--warm", "0", "--isolation", "2", "--concurrency", "1",
                    "--max-tokens", "8", "--json-out", str(output)],
                    cwd=directory, text=True, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads(output.read_text())
                self.assertFalse(report["thinking"])
                self.assertFalse(report["thinking_switch_unsupported"])
                self.assertTrue(report["isolation"]["alone"]["thinking_switch_unsupported"])
                self.assertEqual(len(report["phases"]), 1)
                self.assertEqual(len(state["requests"]), 4)

    def test_nonfinite_temperature_is_rejected_before_contacting_server(self):
        for script in ("serve_load.py", "timed_load.py"):
            for temperature in ("nan", "inf", "-inf"):
                with self.subTest(script=script, temperature=temperature), tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "invalid.json"
                    result = subprocess.run([
                        sys.executable, str(ROOT / "scripts" / script), "127.0.0.1", "0",
                        "--isolation", "2", f"--temperature={temperature}", "--json-out", str(output)],
                        cwd=directory, text=True, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("--temperature must be finite", result.stderr)
                    self.assertFalse(output.exists())


    def test_request_bodies_are_recorded_only_for_isolation(self):
        for script in ("serve_load.py", "timed_load.py"):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                with serving_fixture(False, thinking_fallback_requests=3) as (port, state):
                    output = Path(directory) / "request-scope.json"
                    result = subprocess.run([
                        sys.executable, str(ROOT / "scripts" / script), "127.0.0.1", str(port),
                        "--warm", "0", "--isolation", "2", "--concurrency", "1",
                        "--max-tokens", "8", "--json-out", str(output)],
                        cwd=directory, text=True, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    report = json.loads(output.read_text())
                    isolation = report["isolation"]
                    responses = [isolation["alone"], *isolation["batched"]]
                    self.assertEqual(len(state["requests"]), 4)
                    self.assertCountEqual([r["request"] for r in responses], state["requests"][:3])
                    self.assertTrue(all("chat_template_kwargs" not in r["request"] for r in responses))
                    self.assertIn("chat_template_kwargs", state["requests"][3])
                    self.assertEqual(len(report["phases"]), 1)
                    self.assertEqual(len(report["phases"][0]["requests"]), 1)
                    measured = report["phases"][0]["requests"][0]
                    self.assertIn("prompt_sha256", measured)
                    self.assertNotIn("request", measured)


if __name__ == "__main__":
    unittest.main()
