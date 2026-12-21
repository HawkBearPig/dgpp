"""Bootstrap workflows exercised without hardware, downloads or system changes."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_doctor
import setup
import site_env


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "deploy").mkdir()
        self.template = self.root / "deploy/cluster_test_w1.example.json"
        self.template.write_text(json.dumps({"model": "org/model", "world_size": 1, "engine": {"mtp": True}}))
        self.config = self.root / "deploy/cluster_test_w1.json"
        self.site = self.root / ".env"
        for patcher in (patch.object(setup, "ROOT", self.root), patch.object(site_env, "ROOT", self.root),
                        patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True),
                        patch.object(sys.stdin, "isatty", return_value=False)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.output = io.StringIO()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(self.output))
        self.args = ["--non-interactive", "--template", str(self.template), "--env-file", str(self.site)]

    def fake_prerequisites(self, failed=0):
        self.stack.enter_context(patch.object(setup, "check_ssh"))
        self.stack.enter_context(patch.object(setup.cluster_doctor, "require_head"))
        self.stack.enter_context(patch.object(setup, "configure_roce", return_value={}))
        self.stack.enter_context(patch.object(setup, "build_checks", return_value=failed))
        self.stack.enter_context(patch.object(cluster_doctor, "check_cluster", return_value=0))

    def test_fresh_configuration_and_repeat_preserve_tuning_and_credentials(self):
        self.site.write_text("# private site\nHF_TOKEN='secret-do-not-print'\nUNRELATED=$(do-not-run)\n")
        self.site.chmod(0o600)
        args = [*self.args, "--configure-only", "--cache-dir", "~/models/hub"]
        self.assertEqual(setup.main(args), 0)
        values = site_env.read_env(self.site)
        self.assertEqual(values["DGPP_NODES"], "127.0.0.1")
        self.assertEqual(values["DGPP_CLUSTER_CONFIG"], str(self.config))
        self.assertEqual(values["HF_HUB_CACHE"], "~/models/hub")
        self.assertEqual(site_env.resolve_config(self.config)["http"]["bind_host"], "0.0.0.0")
        tuned = self.config.read_text().replace('"mtp": true', '"mtp": false')
        self.config.write_text(tuned)
        original = self.site.read_bytes()
        self.assertEqual(setup.main(["--non-interactive", "--configure-only", "--env-file", str(self.site)]), 0)
        self.assertEqual(self.site.read_bytes(), original)
        self.assertEqual(self.config.read_text(), tuned)
        self.assertEqual(stat.S_IMODE(self.site.stat().st_mode), 0o600)
        self.assertIn("HF_TOKEN='secret-do-not-print'", self.site.read_text())
        self.assertNotIn("secret-do-not-print", self.output.getvalue())

    def test_invalid_nodes_or_override_does_not_write_configuration(self):
        for nodes in ("head head", "$(touch marker)", "head"):
            self.template.write_text(json.dumps({"model": "org/model", "world_size": 2}))
            with self.assertRaises(ValueError):
                setup.main([*self.args, "--configure-only", "--nodes", nodes])
            self.assertFalse(self.site.exists())
            self.assertFalse(self.config.exists())

    def test_shared_cache_mode_persists_without_adding_server_keys(self):
        args = [*self.args, "--configure-only"]
        setup.main([*args, "--cache-mode", "shared", "--cache-dir", "/mnt/models/hub",
                    "--ngram-cache-dir", "~/local/ngram"])
        setup.main(args)
        values = site_env.settings()
        self.assertEqual(site_env.hf_cache_mode(values), "shared")
        env = site_env.resolve_config(self.config, values)["node_env"][0]
        self.assertEqual(env["HF_HUB_CACHE"], "/mnt/models/hub")
        self.assertEqual(env["DGPP_NGRAM_CACHE_DIR"], "~/local/ngram")
        self.assertNotIn("DGPP_HF_CACHE_MODE", env)

    def test_upgrade_keeps_existing_site_paths_and_server_config(self):
        # A site set up before either cache option existed. The head uses
        # HF_HOME, the peer has its own Hub and resident image locations.
        self.site.write_text(
            f'DGPP_CLUSTER_CONFIG="{self.config}"\nDGPP_NODES="head peer"\n'
            'HF_HOME="~/models"\nDGPP_RESIDENT_CACHE_DIR="/local/resident"\n'
            'DGPP_NODE_OVERRIDES=\'{"peer":{"HF_HUB_CACHE":"/data/hub",'
            '"DGPP_RESIDENT_CACHE_DIR":"~/images"}}\'\n')
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2,
                                           "engine": {"ngram_table": "mmap"}}))
        before = self.site.read_bytes(), self.config.read_bytes()
        setup.main(["--non-interactive", "--configure-only", "--env-file", str(self.site)])
        self.assertEqual((self.site.read_bytes(), self.config.read_bytes()), before)
        values = site_env.settings()
        self.assertEqual(site_env.hf_cache_mode(values), "separate")
        original = site_env.resolve_config(self.config, values)
        self.assertEqual(original["node_env"], [
            {"HF_HUB_CACHE": "~/models/hub", "DGPP_RESIDENT_CACHE_DIR": "/local/resident"},
            {"HF_HUB_CACHE": "/data/hub", "DGPP_RESIDENT_CACHE_DIR": "~/images"},
        ])
        # Distribution and local table storage are independent. Neither
        # can introduce new keys into an installed server's strict JSON.
        shared = site_env.resolve_config(self.config, {**values, "DGPP_HF_CACHE_MODE": "shared"})
        self.assertEqual(shared, original)
        local = {**values, "DGPP_NGRAM_CACHE_DIR": "~/tables"}
        self.assertEqual(site_env.hf_cache_mode(local), "separate")
        self.assertEqual(site_env.server_config(site_env.resolve_config(self.config, local)), original)

    def test_exported_conflict_is_reported_before_writes(self):
        with patch.dict(os.environ, {"DGPP_NODES": "head"}):
            with self.assertRaisesRegex(ValueError, "unset"):
                setup.main([*self.args, "--configure-only", "--nodes", "127.0.0.1"])
        self.assertFalse(self.site.exists())
        self.assertFalse(self.config.exists())

    def test_interactive_upgrade_leaves_implicit_cache_locations_unpinned(self):
        self.site.write_text(f'DGPP_CLUSTER_CONFIG="{self.config}"\nDGPP_NODES="127.0.0.1"\n'
                             'HF_HOME="/models"\nDGPP_NGRAM_CACHE_DIR="/local/existing-tables"\n')
        for deployment in ("", "/prior/weights"):
            with self.subTest(deployment=deployment), patch.dict(os.environ, {"XDG_CACHE_HOME": "/prior"}), \
                    patch.object(sys.stdin, "isatty", return_value=True), \
                    patch.object(setup, "ask", side_effect=lambda label, default="": default):
                self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                                   "paths": {"resident_cache": deployment}}))
                setup.main(["--configure-only", "--env-file", str(self.site)])
                settings = site_env.read_env(self.site)
                self.assertNotIn("DGPP_RESIDENT_CACHE_DIR", settings)
                self.assertNotIn("HF_HUB_CACHE", settings)
                env = site_env.resolve_config(self.config, site_env.DEFAULTS | settings)["node_env"][0]
                self.assertEqual(env["HF_HUB_CACHE"], "/models/hub")
                self.assertEqual(env["DGPP_NGRAM_CACHE_DIR"], "/local/existing-tables")
                self.assertEqual(cluster_doctor.resident_root({**os.environ, **env}, deployment),
                                 deployment or "/prior/dgpp/resident")

    def test_probe_uses_rank_resident_directory_before_deployment_and_xdg(self):
        env = {"XDG_CACHE_HOME": "/xdg", "DGPP_NGRAM_CACHE_DIR": "/tables",
               "HF_HUB_CACHE": "/hub", "DGPP_RESIDENT_CACHE_DIR": "/prior"}
        self.assertEqual(cluster_doctor.resident_root(env, "/deployment"), "/prior")
        self.assertIsNone(cluster_doctor.resident_root({**env, "DGPP_RESIDENT_CACHE": "off"}, "/deployment"))
        del env["DGPP_RESIDENT_CACHE_DIR"]
        self.assertEqual(cluster_doctor.resident_root(env, "/deployment"), "/deployment")
        self.assertEqual(cluster_doctor.resident_root(env, ""), "/xdg/dgpp/resident")
        del env["XDG_CACHE_HOME"]
        self.assertEqual(cluster_doctor.resident_root(env, None), str(Path.home() / ".cache/dgpp/resident"))

    def test_exported_input_is_saved_even_when_file_does_not_exist(self):
        with patch.dict(os.environ, {"DGPP_NODES": "127.0.0.1"}):
            setup.main([*self.args, "--configure-only", "--nodes", "127.0.0.1"])
        self.assertEqual(site_env.read_env(self.site)["DGPP_NODES"], "127.0.0.1")

    def test_exported_relative_config_can_select_the_same_deployment(self):
        with patch.dict(os.environ, {"DGPP_CLUSTER_CONFIG": "deploy/cluster_test_w1.json"}):
            setup.main([*self.args, "--configure-only"])
        self.assertEqual(site_env.read_env(self.site)["DGPP_CLUSTER_CONFIG"], str(self.config))

    def test_conflicting_existing_deployment_is_never_overwritten(self):
        self.config.write_text(json.dumps({"model": "org/other", "world_size": 1}))
        before = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, "different deployment"):
            setup.main([*self.args, "--configure-only"])
        self.assertEqual(self.config.read_bytes(), before)
        self.assertFalse(self.site.exists())

    def test_read_only_check_creates_no_files_and_runs_no_preparation(self):
        self.fake_prerequisites()
        with patch.object(setup, "run") as run, patch.object(setup, "prepare_model") as model:
            self.assertEqual(setup.main([*self.args, "--check", "--model-action", "verify"]), 0)
        run.assert_not_called()
        model.assert_not_called()
        self.assertFalse(self.config.exists())
        self.assertFalse(self.site.exists())
        self.assertIn("readiness have not been checked", self.output.getvalue())

    def test_fresh_interactive_run_selects_template_and_saves_prompt_defaults(self):
        self.fake_prerequisites()
        with patch.object(sys.stdin, "isatty", return_value=True), \
                patch.object(setup, "ask", side_effect=lambda label, default="": default), \
                patch.object(setup, "run") as run, patch.object(setup, "install_packages") as install:
            self.assertEqual(setup.main(["--env-file", str(self.site), "--model-action", "verify"]), 0)
        install.assert_not_called()
        values = site_env.read_env(self.site)
        self.assertEqual(values["DGPP_NODES"], "127.0.0.1")
        self.assertEqual(values["DGPP_HTTP_PORT"], "18080")
        self.assertEqual(values["DGPP_HTTP_BIND"], "0.0.0.0")
        self.assertEqual(values["HF_HUB_CACHE"], "~/.cache/huggingface/hub")
        self.assertEqual(values["DGPP_RESIDENT_CACHE_DIR"], "~/.cache/dgpp/resident")
        self.assertFalse(any("up" in call.args[0] for call in run.call_args_list))

    def test_http_bind_flag_saves_valid_addresses_and_preserves_them_on_rerun(self):
        for address in ("127.0.0.1", "192.0.2.10", "0.0.0.0"):
            with self.subTest(address=address):
                self.assertEqual(setup.main([*self.args, "--configure-only", "--http-bind", address]), 0)
                self.assertEqual(site_env.read_env(self.site)["DGPP_HTTP_BIND"], address)
                original = self.site.read_bytes()
                self.assertEqual(setup.main([*self.args, "--configure-only"]), 0)
                self.assertEqual(self.site.read_bytes(), original)
                self.assertEqual(site_env.resolve_config(self.config)["http"]["bind_host"], address)

    def test_interactive_http_bind_prompt_uses_existing_value_and_saves_choice(self):
        self.site.write_text('DGPP_HTTP_BIND="127.0.0.1"\n')
        prompts = []

        def answer(label, default=""):
            if label.startswith("HTTP bind address"):
                prompts.append((label, default))
                return "0.0.0.0"
            return default

        with patch.object(sys.stdin, "isatty", return_value=True), patch.object(setup, "ask", side_effect=answer):
            self.assertEqual(setup.main(["--template", str(self.template), "--env-file", str(self.site),
                                         "--configure-only"]), 0)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0][1], "127.0.0.1")
        self.assertEqual(site_env.read_env(self.site)["DGPP_HTTP_BIND"], "0.0.0.0")

    def test_invalid_or_export_conflicting_http_bind_does_not_write_files(self):
        for address in ("localhost", "::1", "999.1.1.1", ""):
            with self.subTest(address=address), self.assertRaisesRegex(ValueError, "DGPP_HTTP_BIND"):
                setup.main([*self.args, "--configure-only", "--http-bind", address])
            self.assertFalse(self.site.exists())
            self.assertFalse(self.config.exists())
        with patch.dict(os.environ, {"DGPP_HTTP_BIND": "127.0.0.1"}), \
                self.assertRaisesRegex(ValueError, "exported DGPP_HTTP_BIND"):
            setup.main([*self.args, "--configure-only", "--http-bind", "0.0.0.0"])
        self.assertFalse(self.site.exists())
        self.assertFalse(self.config.exists())

    def test_deployment_http_bind_wins_and_conflicting_flag_is_reported(self):
        cfg = json.loads(self.template.read_text())
        cfg["http"] = {"bind_host": "127.0.0.1"}
        self.template.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "deployment sets http.bind_host"):
            setup.main([*self.args, "--configure-only", "--http-bind", "0.0.0.0"])
        self.assertFalse(self.site.exists())
        self.assertFalse(self.config.exists())
        self.assertEqual(setup.main([*self.args, "--configure-only", "--http-bind", "127.0.0.1"]), 0)
        self.assertEqual(self.config.read_text(), self.template.read_text())
        self.assertEqual(site_env.resolve_config(self.config)["http"]["bind_host"], "127.0.0.1")
        self.assertIn("set by deployment http.bind_host", self.output.getvalue())

    def test_failed_prerequisites_do_not_build_download_or_start(self):
        self.fake_prerequisites(failed=1)
        with patch.object(setup, "run") as run, patch.object(setup, "prepare_model") as model:
            with self.assertRaisesRegex(ValueError, "prerequisites failed"):
                setup.main([*self.args, "--start", "--model-action", "verify"])
        run.assert_not_called()
        model.assert_not_called()
        self.assertNotIn("Setup complete", self.output.getvalue())

    def test_full_workflow_builds_then_syncs_then_checks_then_starts(self):
        self.fake_prerequisites()
        calls = []
        with patch.object(setup, "run", side_effect=lambda command, **kw: calls.append([str(c) for c in command])):
            self.assertEqual(setup.main([*self.args, "--start", "--model-action", "sync"]), 0)
        self.assertEqual(calls[0][:3], ["cmake", "--preset", "release"])
        self.assertIn("-DDGPP_ENABLE_IBV=ON", calls[0])
        self.assertEqual(calls[1][:2], ["cmake", "--build"])
        self.assertTrue(calls[2][1].endswith("download_model.py"))
        self.assertIn("--sync-only", calls[2])
        self.assertEqual(calls[3][2], "doctor")
        self.assertEqual(calls[4][2], "up")
        self.assertNotIn("--replace", calls[4])
        self.assertFalse((self.root / ".venv").exists())

    def test_failed_final_preflight_does_not_start_or_claim_success(self):
        self.fake_prerequisites()
        def command(cmd, **kwargs):
            if "doctor" in cmd:
                raise RuntimeError("preflight failed")
        with patch.object(setup, "run", side_effect=command) as run:
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                setup.main([*self.args, "--start", "--skip-build", "--model-action", "verify"])
        self.assertFalse(any("up" in call.args[0] for call in run.call_args_list))
        self.assertNotIn("Setup complete", self.output.getvalue())

    def test_existing_checkpoint_auto_syncs_without_hub_or_venv(self):
        cfg = {"model": "org/model", "node_env": [{}]}
        with patch.object(cluster_doctor, "cached_snapshot", return_value=self.root), \
                patch.object(cluster_doctor, "checkpoint_size", return_value=42):
            self.assertEqual(setup.model_action("auto", cfg), "sync")
        with patch.object(cluster_doctor, "cached_snapshot", side_effect=ValueError("missing")):
            self.assertEqual(setup.model_action("auto", cfg), "download")
        with patch.object(setup, "run") as run:
            setup.prepare_model("verify", self.config)
        self.assertEqual(run.call_count, 1)
        self.assertIn("--verify-only", run.call_args.args[0])

    def test_download_prepares_venv_and_requirements_before_downloader(self):
        with patch.object(setup, "run") as run:
            setup.prepare_model("download", self.config)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0][1:3], ["-m", "venv"])
        self.assertEqual(commands[1][1:4], ["-m", "pip", "install"])
        self.assertTrue(str(commands[2][1]).endswith("download_model.py"))

    def test_engram_setup_generates_on_head_before_sync_and_reuses_sidecar(self):
        cfg = {"model": "org/model", "node_env": [{}], "engine": {"engram_source": "org/base"}}
        with patch.object(cluster_doctor, "cached_snapshot", return_value=self.root), \
                patch.object(cluster_doctor, "checkpoint_size", return_value=42) as pack, \
                patch.object(cluster_doctor, "snapshot_size", return_value=43) as source, \
                patch.object(setup, "run") as run:
            self.assertEqual(setup.model_action("auto", cfg), "download")
            pack.assert_called_once_with(self.root, external_engram=True)
            source.assert_called_once_with(self.root, engram="source")
            setup.prepare_model("download", self.config, engram_source="org/base")
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("numpy", commands[1])
            self.assertIn("--local-only", commands[2])
            self.assertTrue(str(commands[3][1]).endswith("dsv41_engram_tables.py"))
            self.assertNotIn("--check", commands[3])
            self.assertIn("--sync-only", commands[4])
            (self.root / cluster_doctor.ENGRAM_SIDECAR).write_text("{}")
            self.assertEqual(setup.model_action("auto", cfg), "sync")
            run.reset_mock()
            setup.prepare_model("download", self.config, engram_source="org/base")
            self.assertIn("--check", run.call_args_list[3].args[0])
            run.reset_mock()
            setup.prepare_model("verify", self.config, engram_source="org/base")
            self.assertEqual(run.call_count, 1)
            self.assertIn("--verify-only", run.call_args.args[0])

    def test_token_file_is_only_forwarded_to_download_and_never_saved(self):
        self.fake_prerequisites()
        token_file = self.root / ".hf_token"
        token_file.write_text("private-token")
        with patch.object(setup, "run") as run:
            setup.main([*self.args, "--token-file", str(token_file), "--model-action", "download"])
            setup.main([*self.args, "--token-file", str(token_file), "--model-action", "sync"])
        commands = [c.args[0] for c in run.call_args_list if "--token-file" in c.args[0]]
        self.assertEqual(len(commands), 1)
        self.assertTrue(str(commands[0][1]).endswith("download_model.py"))
        self.assertEqual(commands[0][-2:], ["--token-file", token_file])
        for text in (self.site.read_text(), self.config.read_text(), self.output.getvalue(), str(run.call_args_list)):
            self.assertNotIn("private-token", text)
        self.assertNotIn(str(token_file), self.site.read_text())

    def test_ssh_failure_has_recovery_and_does_not_disable_host_verification(self):
        cfg = {"nodes": ["head", "peer"], "ssh_user": "ops"}
        with patch.object(setup.subprocess, "run", return_value=Mock(returncode=255, stderr="Host key verification failed")) as run:
            with self.assertRaisesRegex(ValueError, "SSH access"):
                setup.check_ssh(cfg)
        self.assertIn("StrictHostKeyChecking=yes", run.call_args.args[0])
        # The probe never reads the terminal: queued answers stay for the prompts.
        self.assertIs(run.call_args.kwargs.get("stdin"), subprocess.DEVNULL)
        self.assertIn("ssh-copy-id ops@peer", self.output.getvalue())
        self.assertIn("fingerprint", self.output.getvalue())

    def test_unattended_package_install_never_requests_a_sudo_password_or_peer_build_tools(self):
        cfg = {"nodes": ["head", "peer"], "ssh_user": "ops"}
        with patch.object(setup, "run") as run, patch.object(setup, "check_ssh") as ssh, \
                patch.object(setup.os, "geteuid", return_value=1000), \
                patch.object(setup.shutil, "which", return_value="/usr/bin/apt-get"):
            setup.install_packages(cfg, interactive=False)
        ssh.assert_called_once_with(cfg)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0][:2], ["sudo", "-n"])
        self.assertIn("build-essential", commands[1])
        self.assertEqual(commands[2][0], "ssh")
        self.assertNotIn("-t", commands[2])
        self.assertIn("sudo -n", commands[2][-1])
        self.assertIn("DEBIAN_FRONTEND=noninteractive", commands[2][-1])
        self.assertNotIn("build-essential", commands[2][-1])

    def test_roce_choices_keep_rank_order_and_unrelated_node_settings(self):
        values = {**site_env.DEFAULTS, "DGPP_NODES": "head peer", "DGPP_NODE_OVERRIDES":
                  json.dumps({"peer": {"HF_HUB_CACHE": "/disk/hub"}})}
        cfg = {"nodes": ["head", "peer"], "node_env": site_env.node_environments(values)}
        inventories = {host: [{"device": nic, "usable": True, "gids": [{"index": 3}]}]
                       for host, nic in (("head", "nic0"), ("peer", "nic2"))}
        report = {"inventories": inventories, "selections": {}, "errors": {}}
        with patch.object(setup.discover_roce, "inspect_cluster", return_value=report), \
                patch.object(setup.discover_roce, "print_report"), \
                patch.object(setup, "ask", side_effect=["nic0", "3", "nic2", "3"]):
            updates = setup.configure_roce(cfg, values, True)
        overrides = json.loads(updates["DGPP_NODE_OVERRIDES"])
        self.assertEqual(overrides["peer"]["HF_HUB_CACHE"], "/disk/hub")
        self.assertEqual(overrides["head"]["DGPP_ROCE_DEVICES"], "nic0")
        self.assertEqual(overrides["peer"]["DGPP_ROCE_DEVICES"], "nic2")
        setup.save_env(self.site, updates)
        self.assertEqual(site_env.read_env(self.site)["DGPP_NODE_OVERRIDES"], updates["DGPP_NODE_OVERRIDES"])

    def test_roce_choices_offer_peer_devices_found_in_host_routes(self):
        # Four nodes cabled a - b - c - d. Their host routes say which port leads to which peer.
        def row(device, address, routes):
            return {"device": device, "usable": True, "gids": [{"index": 3, "address": address, "host_routes": routes}]}
        inventories = {"a": [row("nic1", "198.51.100.11", ["198.51.100.20", "198.51.100.30", "198.51.100.40"])],
                       "b": [row("nic0", "198.51.100.20", ["198.51.100.11"]),
                             row("nic1", "198.51.100.21", ["198.51.100.30", "198.51.100.40"])],
                       "c": [row("nic0", "198.51.100.30", ["198.51.100.11", "198.51.100.21"]),
                             row("nic1", "198.51.100.31", ["198.51.100.40"])],
                       "d": [row("nic0", "198.51.100.40", ["198.51.100.11", "198.51.100.21", "198.51.100.31"])]}
        report = {"inventories": inventories, "selections": {}, "errors": {}}
        def configure(answers, overrides=None):
            values = {**site_env.DEFAULTS, "DGPP_NODES": "a b c d", "DGPP_NODE_OVERRIDES": json.dumps(overrides or {})}
            cfg = {"nodes": ["a", "b", "c", "d"], "node_env": site_env.node_environments(values)}
            with patch.object(setup.discover_roce, "inspect_cluster", return_value=report), \
                    patch.object(setup.discover_roce, "print_report"), patch.object(setup, "ask", side_effect=answers):
                updates = setup.configure_roce(cfg, values, True)
            return json.loads(updates["DGPP_NODE_OVERRIDES"]), site_env.node_environments(values)
        # Accepting every default takes the detected layout: one lane a node, and the launcher gets ranks.
        prompts = []
        def accept(label, default=""):
            prompts.append(label)
            return default
        overrides, environments = configure(accept)
        self.assertEqual(overrides["b"], {"DGPP_ROCE_DEVICES": "nic1", "DGPP_ROCE_GID_INDICES": "3",
                                          "DGPP_ROCE_PEER_DEVICES": "a=nic0@3"})
        self.assertEqual(overrides["c"]["DGPP_ROCE_PEER_DEVICES"], "d=nic1@3")
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments], [None, "0=nic0@3", "3=nic1@3", None])
        # Only the nodes with a second port are asked about peers.
        self.assertEqual([label.split(":")[0] for label in prompts if "NODE=DEVICE" in label], ["b", "c"])
        # A saved entry is the default on a rerun, and "-" removes it.
        saved = {"b": {"DGPP_ROCE_DEVICES": "nic1", "DGPP_ROCE_PEER_DEVICES": "a=nic0"}}
        self.assertEqual(configure(accept, saved)[0]["b"]["DGPP_ROCE_PEER_DEVICES"], "a=nic0")
        answers = iter(["nic1", "3", "nic1", "3", "-", "nic0", "3", "-", "nic0", "3"])
        overrides, environments = configure(lambda label, default="": next(answers), saved)
        self.assertNotIn("DGPP_ROCE_PEER_DEVICES", overrides["b"])
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments], [None] * 4)
        # A device or index that is not in the node's inventory is refused before anything is saved.
        for entry in ("a=nic9", "a=nic0@7"):
            answers = iter(["nic1", "3", "nic1", "3", entry])
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "locally eligible device"):
                configure(lambda label, default="": next(answers))

    def test_roce_choices_behind_a_switch_ask_nothing_new(self):
        # Four nodes behind a switch, two eligible functions each. One lane or two, the prompts are the
        # devices and their GID indices and nothing else: a further question would exhaust the answers.
        nodes = ["a", "b", "c", "d"]
        def row(device, address):
            return {"device": device, "usable": True, "gids": [{"index": 3, "address": address, "host_routes": []}]}
        inventories = {host: [row("nic0", f"198.51.100.{rank + 1}"), row("nic1", f"203.0.113.{rank + 1}")]
                       for rank, host in enumerate(nodes)}
        report = {"inventories": inventories, "selections": {}, "errors": {}}
        for lanes, answers in (("nic0 nic1", ["nic0 nic1", "3", "3"] * 4), ("nic0", ["nic0", "3"] * 4)):
            values = {**site_env.DEFAULTS, "DGPP_NODES": " ".join(nodes)}
            cfg = {"nodes": nodes, "node_env": site_env.node_environments(values)}
            with self.subTest(lanes=lanes), patch.object(setup.discover_roce, "inspect_cluster", return_value=report), \
                    patch.object(setup.discover_roce, "print_report"), patch.object(setup, "ask", side_effect=answers) as ask:
                overrides = json.loads(setup.configure_roce(cfg, values, True)["DGPP_NODE_OVERRIDES"])
                self.assertEqual(ask.call_count, len(answers))
                self.assertEqual(overrides["c"], {"DGPP_ROCE_DEVICES": lanes,
                                                  "DGPP_ROCE_GID_INDICES": " ".join("3" for _ in lanes.split())})

    def test_preparation_probe_does_not_require_checkpoint_or_binary(self):
        spec = {"rank": 0, "nodes": ["127.0.0.1"], "model": "org/model", "env": {"HF_HUB_CACHE": str(self.root)},
                "paths": {}, "http_bind": "127.0.0.1", "ports": {"http": 0}, "binary": None, "preparing": True}
        with patch.object(cluster_doctor, "cached_snapshot") as snapshot, \
                patch.object(cluster_doctor, "command", return_value=Mock(returncode=0, stdout="", stderr="")):
            report = cluster_doctor.probe(spec)
        snapshot.assert_not_called()
        checks = {item["check"] for item in report["checks"]}
        self.assertNotIn("checkpoint", checks)
        self.assertIn("model cache", checks)
        self.assertIn("runtime libraries", checks)
        spec["preparing"] = False
        with patch.object(cluster_doctor, "cached_snapshot", side_effect=ValueError("missing")), \
                patch.object(cluster_doctor, "command", return_value=Mock(returncode=0, stdout="", stderr="")):
            report = cluster_doctor.probe(spec)
        self.assertTrue(any(item["check"] == "checkpoint" and item["status"] == "fail" for item in report["checks"]))

    @unittest.skipIf(os.geteuid() == 0, "root ignores directory permissions")
    def test_read_only_model_cache_blocks_preparation_but_not_serving(self):
        # `dgpp-cluster up` runs this probe: a read-only checkpoint store must
        # not refuse a start. Preparation (download / sync) does need to write.
        store = self.root / "models"
        store.mkdir()
        store.chmod(0o500)
        self.addCleanup(store.chmod, 0o700)
        spec = {"rank": 0, "nodes": ["127.0.0.1"], "model": "org/model", "env": {"HF_HUB_CACHE": str(store)},
                "paths": {}, "http_bind": "127.0.0.1", "ports": {"http": 0}, "binary": None, "preparing": False}
        def cache_check():
            with patch.object(cluster_doctor, "cached_snapshot", side_effect=ValueError("missing")), \
                    patch.object(cluster_doctor, "command", return_value=Mock(returncode=0, stdout="", stderr="")):
                report = cluster_doctor.probe(spec)
            return next(item for item in report["checks"] if item["check"] == "model cache")
        self.assertEqual(cache_check()["status"], "ok")
        spec["preparing"] = True
        check = cache_check()
        self.assertEqual(check["status"], "fail")
        self.assertIn("not writable", check["detail"])
        spec.update(shared_cache=True, nodes=["127.0.0.1", "127.0.0.2"],
                    ports={"http": 0, "fabric": 0, "journal": 0})
        self.assertEqual(cache_check()["status"], "fail")
        spec["rank"] = 1
        self.assertEqual(cache_check()["status"], "ok")

    def test_dependency_checks_detect_old_cmake_and_cuda_and_missing_headers(self):
        def probe(command, **kwargs):
            text = "cmake version 3.24.1" if command[0] == "cmake" else "release 12.9, V12.9"
            return Mock(returncode=1 if "infiniband" in kwargs.get("input", "") else 0, stdout=text, stderr="")
        with patch.object(setup.subprocess, "run", side_effect=probe), patch.object(setup, "cuda_compiler", return_value=["nvcc"]):
            self.assertEqual(setup.build_checks(False), 3)
        self.assertIn("install libibverbs-dev", self.output.getvalue())
        self.assertIn("CUDACXX", self.output.getvalue())

    def test_old_interpreter_gets_the_version_message_not_a_traceback(self):
        # The gate runs before the project imports, and the file itself must
        # parse on the interpreters it turns away.
        text = (ROOT / "scripts/setup.py").read_text()
        import ast
        ast.parse(text, feature_version=(3, 7))
        self.assertLess(text.index("sys.version_info < (3, 10)"), text.index("import cluster_doctor"))
        probe = ("import runpy, sys\nsys.version_info = (3, 9, 0, 'final', 0)\n"
                 "runpy.run_path(%r, run_name='setup_probe')\n" % str(ROOT / "scripts/setup.py"))
        result = subprocess.run([sys.executable, "-c", probe], text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Python 3.10+", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_wrapper_has_no_inline_python(self):
        text = (ROOT / "scripts/setup.sh").read_text()
        self.assertNotRegex(text, r"\bpython[\d.]*\s+(?:-[cu]\b|-(?=\s|$)|<<)")

    def test_wrapper_runs_from_another_directory(self):
        result = subprocess.run([str(ROOT / "scripts/setup.sh"), "--list-templates"], cwd=self.root,
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cluster_qwen-3.8-flash-next_nvfp4_w1.example.json", result.stdout)


if __name__ == "__main__":
    unittest.main()
