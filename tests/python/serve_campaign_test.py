#!/usr/bin/env python3
"""serve_campaign.py's readers on a synthetic record directory: the decode-only
and wall rates per class and concurrency, the cold-prefill medians, the
context cells, the quality summary, the API tally, the plain/default match
and the isolation verdict, and the plain-knobs derivation."""
import contextlib
import hashlib
import io
import json
import os
import pathlib
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import serve_campaign as sc  # noqa: E402
import serve_sonar  # noqa: E402


def phase(cls, c, engine_rate, wall_rate, text=None):
    if text is None:
        text = {"code": "def run(): pass", "json": '[{"a":1}]'}.get(cls, "x")
    return {"class": cls, "concurrency": c, "engine": {"tokens_per_s": engine_rate},
            "metrics": {"wall_tokens_per_s": wall_rate}, "requests": [{"text": text, "tokens": 256}] * c}


def write_records(d):
    phases = []
    for cls_i, cls in enumerate(sc.CLASSES):
        for c in (1, 2, 4, 8):
            # three repetitions whose median is 10 * c + cls_i (engine) and 9 * c + cls_i (wall)
            for rep_rate in (-1, 0, 1):
                phases.append(phase(cls, c, 10 * c + cls_i + rep_rate, 9 * c + cls_i + rep_rate))
    (d / "decode.json").write_text(json.dumps({"phases": phases}))
    samples = []
    for n in sc.PREFILL_TARGETS:
        for ms in (n - 1, n, n + 1):
            samples.append({"requested_tokens": n, "prefill_ms": ms, "usage": {"prompt_tokens": n + 5, "prompt_tokens_details": {"cached_tokens": 0}}})
    (d / "prefill.json").write_text(json.dumps({"samples": samples}))
    ctx = []
    for n in (0, 32768):
        for r in range(3):
            ctx.append({"requested_tokens": n, "repeat": r, "engine": {"prefill_ms": 1000 * (n // 32768 + 1)},
                        "ms_per_pass": 100 + r, "engine_tokens_per_s": 20 - r,
                        "answer": {"usage": {"prompt_tokens": n or 100, "prompt_tokens_details": {"cached_tokens": 0 if r == 0 else n}}}})
    (d / "context.json").write_text(json.dumps({"samples": ctx, "skipped": [{"target": 65536, "reason": "exceeds request limit", "limit": 40000}]}))
    (d / "eval.log").write_text("== humaneval: 160/164\n" + json.dumps({"humaneval": {"n": 164, "passed": 160, "truncated": 2},
                                                                         "gsm8k": {"n": 300, "passed": 294, "truncated": 1},
                                                                         "extract": {"n": 100, "passed": 100, "truncated": 0}}) + "\n")
    (d / "api.log").write_text("ok   stop: fine\nok   n: fine\nFAIL usage: missing\n")
    default = {"phases": [phase(cls, 1, 1, 1, text=f"{cls}-answer") for cls in sc.CLASSES for _ in range(3)]}
    (d / "transcripts_default.json").write_text(json.dumps(default))
    (d / "plain").mkdir()
    plain_phases = [phase(cls, 1, 1, 1, text=f"{cls}-answer" if cls != "chat" else "chat-other") for cls in sc.CLASSES for _ in range(3)]
    (d / "plain" / "transcripts_plain.json").write_text(json.dumps({"phases": plain_phases}))
    (d / "isolation.log").write_text("== isolation: prompt 0 alone (256 tokens) vs beside 7 others (256 tokens): DIFFERENT\ntranscript isolation failed\n")
    (d / "status.json").write_text(json.dumps({"ok": True, "opstreams_match": True}))
    (d / "nodes-before.json").write_text(json.dumps([{"rank": 0, "swap_kib": 0}]))
    (d / "source.txt").write_text("0123456789abcdef\n")
    (d / "binary.sha256").write_text("f" * 64 + "\n")
    (d / "deployment.json").write_text(json.dumps({"model": "fixture", "engine": {"max_concurrency": 8, "kv_capacity": 786432, "kv_dtype": "fp8",
                                                              "prefix_cache_gib": 20, "dflash_model": "x", "mtp_schedule": True}}))


def check_snapshot(d):
    # Execute the same standalone script the launcher sends over SSH.
    state = d / "rank0.process.json"
    state.write_text(json.dumps({"pid": 42}))
    proc = d / "proc"
    rank = proc / "42"
    rank.mkdir(parents=True)
    (rank / "exe").write_bytes(b"server")
    (rank / "status").write_text("VmSwap: 32 kB\nVmRSS: 1234 kB\n")
    expected = dict(pid=42, sha=hashlib.sha256(b"server").hexdigest(), swap_kib=32, rss_kib=1234)

    def probe():
        out = io.StringIO()
        path = pathlib.Path
        with patch.object(sys, "argv", ["-c", str(state)]), contextlib.redirect_stdout(out), \
                patch.object(pathlib, "Path", side_effect=lambda name: proc if name == "/proc" else path(name)):
            exec(sc.PROBE, {})
        return json.loads(out.getvalue())

    # Host diagnostics are optional. A missing sysctl must not mask rank swap.
    assert probe() == dict(expected, host_vm={})
    (proc / "vmstat").write_text("pgfault 8\ncompact_daemon_migrate_scanned 12000\ncompact_stall 0\npgmigrate_success 12\n")
    counters = dict(compact_daemon_migrate_scanned=12000, compact_stall=0, pgmigrate_success=12)
    assert probe() == dict(expected, host_vm=counters)
    policy = proc / "sys/vm/compaction_proactiveness"
    policy.parent.mkdir(parents=True)
    policy.write_text("0\n")
    assert probe() == dict(expected, host_vm=dict(counters, compaction_proactiveness=0))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        check_snapshot(d)
        template = d / "template.json"
        listener = {"bind_host": "127.0.0.1", "port": 18081}
        template.write_text("{}")
        assert sc.deployment_from(template, "18081")["http"] == listener
        template.write_text(json.dumps({"http": {"bind_host": "0.0.0.0", "port": 8000, "stream_flush": "wake"},
                                        "engine": {"mtp": True}}))
        deployed = sc.deployment_from(template, 18081)
        assert deployed["http"] == {**listener, "stream_flush": "wake"}
        assert sc.plain_deployment(deployed)["http"] == deployed["http"]
        write_records(d)
        s = sc.serving_cells(d)
        assert s["concurrencies"] == [1, 2, 4, 8]
        assert s["json_objects"] == [1] * 45
        assert s["decode"][1]["prose"] == 10 and s["decode"][8]["chat"] == 84, s["decode"]
        assert s["wall"][4]["json"] == 38, s["wall"]
        assert sc.span(s["decode"][2]) == "20.0–24.0"
        # A historical transcript can include source fragments in reasoning.
        original = (d / "decode.json").read_text()
        for cls in sc.CLASSES:
            data = json.loads(original)
            phase_record = next(p for p in data["phases"] if p["class"] == cls)
            phase_record["requests"][0]["usage"] = {"completion_tokens_details": {"reasoning_tokens": 256}}
            (d / "decode.json").write_text(json.dumps(data))
            try:
                sc.serving_cells(d)
                raise AssertionError(f"published a reasoning-only {cls} cell")
            except RuntimeError as e:
                assert "reasoning tokens" in str(e)
        (d / "decode.json").write_text(original)
        p = sc.prefill_cells(d)
        assert p["prefill"][2048] == 2.048 and p["cached"] == 0, p
        c = sc.context_cells(d)
        assert c["buckets"][0]["ms_per_pass"] == 101 and c["buckets"][0]["tok_s"] == 19, c["buckets"][0]
        assert c["buckets"][32768]["prefill"] == 2.0 and c["buckets"][65536] is None and c["limit"] == 40000
        e = sc.eval_cells(d)
        assert e["gsm8k"]["passed"] == 294
        assert sc.api_cells(d) == (2, 3)
        t = sc.transcript_cells(d)
        assert t["matched"] == 4 and t["detail"]["chat"]["plain_distinct"] == 1 and t["isolation"] == "different", t
        assert sc.drafts({"dflash_model": "z"}) and sc.drafts({"mtp": True}) and not sc.drafts({"mtp": False})
        plain = sc.plain_deployment({"engine": {"mtp": False, "dflash_model": "z", "mtp_schedule": True,
                                               "dflash_attention_mix": True,
                                               "draft_head": "screen", "draft_head_blocks": 16,
                                               "mtp_draft": "sampled", "mtp_verify": "block",
                                               "mtp_schedule_options": 3, "mtp_schedule_per_request": True,
                                               "mtp_schedule_best_option": True, "kv_capacity": 4}})["engine"]
        assert plain == {"mtp": False, "kv_capacity": 4}, plain
        # without a plain boot the match is not a result
        import shutil
        shutil.move(str(d / "plain"), str(d / "plain.off"))
        t2 = sc.transcript_cells(d)
        assert t2["matched"] is None and t2["plain_measured"] is False
        shutil.move(str(d / "plain.off"), str(d / "plain"))
        v = sc.validity(d)
        assert v["source"] == "0123456789ab" and v["swaps"]["nodes-before.json"] == [0]
        # The row writer runs end to end and names every table it has records for.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sc.rows(d, "Model X", 1, "opts")
        out = buf.getvalue()
        for table in ("serving", "wall", "classes", "config", "context", "context-prefill", "quality", "transcripts"):
            assert f"-- {table}\n| Model X | 1 | opts |" in out, table
        assert "| 786,432 | fp8 | 20 | adaptive (default) | DFlash2 adaptive ≤7 |" in out, out
        assert "-- serving-extra" not in out and "-- wall-extra" not in out
        # Ling uses the same draft setting as DFlash2 but verifies up to five
        # DSpark proposals. Its identical idle floor and cap fix the chunk size.
        ling = d / "ling"
        ling.mkdir()
        ling_template = sc.ROOT / "deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json"
        (ling / "deployment.json").write_text(ling_template.read_text())
        context = json.loads((d / "context.json").read_text())
        context.update(request_limit=1048576, skipped=[])
        (ling / "context.json").write_text(json.dumps(context))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sc.rows(ling, "Ling 3.3 Flash NVFP4", 4, "opts")
        assert "| adaptive / idle 2,048 | DSpark adaptive ≤5 |" in buf.getvalue()
        assert "| 1,048,576 | 2.000 |" in buf.getvalue()
        # Wider measurements retain the common C1-C8 rows and report their
        # decode and service-level rates separately, with the configured cap.
        data = json.loads((d / "decode.json").read_text())
        for cls_i, cls in enumerate(sc.CLASSES):
            for offset in (-1, 0, 1):
                data["phases"].append(phase(cls, 16, 160 + cls_i + offset, 144 + cls_i + offset))
        (d / "decode.json").write_text(json.dumps(data))
        cfg = json.loads((d / "deployment.json").read_text())
        cfg["engine"].update(max_concurrency=16, prefill_idle_budget_tokens=2048)
        (d / "deployment.json").write_text(json.dumps(cfg))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sc.rows(d, "Model X", 1, "opts")
        out = buf.getvalue()
        assert "-- serving-extra\n| Model X | 1 | opts | 16 | 160.0–164.0 |" in out, out
        assert "-- wall-extra\n| Model X | 1 | opts | 16 | 144.0–148.0 |" in out, out
        assert "| adaptive / idle cap 2048 |" in out, out
        # Exercise the runner through command construction: the one-command
        # campaign must actually produce the additional cells it can publish.
        class FakeBoot:
            host = "127.0.0.1"
            def __init__(self, directory, *args, **kwargs):
                self.directory, self.status = directory, {}
            def up(self):
                self.directory.mkdir()
            def down(self):
                self.status["opstreams_match"] = True
        for slots, wanted in ((8, "1,2,4,8"), (16, "1,2,4,8,16")):
            cfg["engine"]["max_concurrency"] = slots
            (d / "deployment.json").write_text(json.dumps(cfg))
            args = SimpleNamespace(config=str(d / "deployment.json"), out=str(d / f"run-{slots}"),
                                   port=18081, phases="serving", no_swap_scope=True, label="fixture",
                                   bin="fixture-binary", dry_run=False, mode=None, probe_tag=None, sonar_root=None)
            with patch.object(sc, "Boot", FakeBoot), patch.object(sc, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                assert sc.run_campaign(args) == 0
            command = run.call_args.args[0]
            assert command[command.index("--concurrency") + 1] == wanted, command
            assert command[command.index("--repeat") + 1] == "3", command
        for label, tag in (("control", "paired"), ("candidate", "paired"), ("default", None)):
            args.label, args.probe_tag, args.phases = label, tag, "prefill,context"
            args.out = str(d / label)
            with patch.object(sc, "Boot", FakeBoot), patch.object(sc, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                assert sc.run_campaign(args) == 0
            started = json.loads((d / label / "status.json").read_text())["started"]
            suffix = tag or f"{label}-{started[:19]}"
            commands = [call.args[0] for call in run.call_args_list]
            assert [cmd[cmd.index("--tag") + 1] for cmd in commands] == [f"campaign-{suffix}", f"ctx-{suffix}"]
        args.out, args.sonar_root, args.phases = str(d / "paired-sonar"), d / "Sonar", "prefill"
        with patch.object(sc, "Boot", FakeBoot), patch.object(sc, "run") as run, \
                patch.object(serve_sonar, "check_checkout", return_value=serve_sonar.SONAR_REVISION), \
                contextlib.redirect_stdout(io.StringIO()):
            assert sc.run_campaign(args) == 0
        assert run.call_count == 2
        command = run.call_args.args[0]
        assert command[2:] == ["scripts/serve_sonar.py", "127.0.0.1", "18081", cfg["model"],
                               str(args.sonar_root.resolve()), pathlib.Path(args.out) / "sonar"]

        # Include the first token only in the client result. Two requests
        # straddle the clock boundaries and part of the window is prefill.
        counters = dict.fromkeys(serve_sonar.METRICS, 0)
        end = dict(counters, generation_tokens=202, prompts_prefilled=2, decode_step_seconds=2)
        record = {"window": [10, 14], "scrapes": [counters, end], "records": [{10: 20, 14: 122}, {10: 0, 14: 100}]}
        rates = serve_sonar.window_rates(record, lambda r, t: r[t])
        assert rates["decode_tokens_per_s"] == 100 and rates["service_tokens_per_s"] == 50.5
        sonar = pathlib.Path(args.out) / "sonar"
        sonar.mkdir()
        for c in (1, 8):
            (sonar / f"c{c}.json").write_text(json.dumps(rates))
        (sonar / "prefill.json").write_text(json.dumps([
            dict(size=32768, prefill_ms=ms, ttft_ms=ms + 50, computed_tokens=32761) for ms in (4000, 3000, 3500)
        ]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sc.summarize(args.out)
        lines = buf.getvalue()
        assert "Sonar engine decode tok/s  C1 100.00  C8 100.00" in lines
        assert "Sonar cold 32768  prefill 3.500 s  TTFT 3.550 s" in lines
        assert "Sonar service-level tok/s (prefill and queueing included)  C1 50.50  C8 50.50" in lines
        end["prompt_tokens_cached"] = 1
        try:
            serve_sonar.window_rates(record, lambda r, t: r[t])
        except RuntimeError:
            pass
        else:
            raise AssertionError("accepted cached prompt tokens")
    print("serve_campaign_test: ok")


if __name__ == "__main__":
    main()
