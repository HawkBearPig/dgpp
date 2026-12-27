"""Checkpoint distribution and NIC discovery tests; no real models or SSH."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import cache_sync
import cluster_doctor
import discover_roce
import download_model
import site_env


class HubError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.response = Mock(status_code=status)


def fake_hub(snapshot_download, **modules):
    return patch.dict(sys.modules, {
        "huggingface_hub": Mock(snapshot_download=snapshot_download, **modules),
        "huggingface_hub.errors": Mock(HfHubHTTPError=HubError),
    })


class SetupToolsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "head/hub"
        self.snapshot = self.cache / "models--org--model/snapshots/revision"
        self.snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json"):
            (self.snapshot / name).write_text("{}")
        (self.snapshot / "chat_template.jinja").write_text("{{ messages }}")
        blob = self.snapshot.parent.parent / "blobs/weights"
        blob.parent.mkdir()
        header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        blob.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
        (self.snapshot / "model.safetensors").symlink_to("../../blobs/weights")
        cache_sync.activate(self.snapshot)
        self.config = self.root / "cluster.json"
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 4}))
        self.env_file = self.root / ".env"
        self.env_file.write_text(
            f'DGPP_NODES="127.0.0.1 peer1 peer2 peer3"\nDGPP_SSH_USER="tester"\n'
            f'HF_HUB_CACHE="{self.cache}"\nHF_ACCESS_TOKEN="not-for-peers"\n'
            'DGPP_NODE_OVERRIDES=\'{"peer2":{"HF_HUB_CACHE":"/peer/cache"}}\'\n')
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.root / "head"),
                    "DGPP_ENV_FILE": str(self.env_file),
                    "DGPP_CLUSTER_CONFIG": str(self.root / "wrong.json")}
        self.output = io.StringIO()
        redirect = contextlib.redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def invoke(self, *args):
        with patch.dict(os.environ, self.env, clear=True), patch.object(download_model.shutil, "which", return_value="available"):
            download_model.main(["--config", str(self.config), *args])

    def test_one_hub_download_then_ordered_peer_sync(self):
        events = []
        def download(*args, token):
            self.assertIsNone(token)
            events.append(("hub", args))
            return self.snapshot
        def sync(snapshot, target, env):
            events.append((target, env))
            self.assertEqual(snapshot, self.snapshot)
            self.assertNotIn("HF_ACCESS_TOKEN", env)
        with patch.object(download_model, "download", side_effect=download) as hub, patch.object(download_model, "sync_snapshot", side_effect=sync):
            self.invoke()
        hub.assert_called_once_with("org/model", "main", self.cache, token=None)
        self.assertEqual([event[0] for event in events], ["hub", "tester@peer1", "tester@peer2", "tester@peer3"])
        self.assertEqual(events[2][1]["HF_HUB_CACHE"], "/peer/cache")

    def test_sync_only_never_contacts_hub(self):
        with patch.object(download_model, "download") as hub, patch.object(download_model, "sync_snapshot") as sync:
            self.invoke("--sync-only")
        hub.assert_not_called()
        self.assertEqual(sync.call_count, 3)

    def test_verify_only_does_not_download_sync_or_activate(self):
        with patch.object(download_model, "download") as hub, patch.object(download_model, "sync_snapshot") as sync, patch.object(download_model, "activate") as activate, patch.object(download_model, "peer_cache") as verify:
            self.invoke("--verify-only")
        hub.assert_not_called()
        sync.assert_not_called()
        activate.assert_not_called()
        self.assertEqual(verify.call_count, 3)
        self.assertTrue(all(call.kwargs == {"verify": True, "revision": "revision"} for call in verify.call_args_list))

    def test_local_only_skips_peers(self):
        with patch.object(download_model, "sync_snapshot") as sync, patch.object(download_model, "peer_cache") as verify:
            self.invoke("--verify-only", "--local-only")
        sync.assert_not_called()
        verify.assert_not_called()

    def test_standalone_model_uses_standard_cache(self):
        self.env_file.write_text("")
        # Put the fixture at the normal per-user cache location.
        standard = self.root / "head/.cache/huggingface/hub"
        shutil.copytree(self.cache, standard, symlinks=True)
        snapshot = standard / "models--org--model/snapshots/revision"
        with patch.dict(os.environ, self.env, clear=True), patch.object(download_model, "download", return_value=snapshot) as hub, patch.object(download_model, "sync_snapshot") as sync:
            download_model.main(["--model", "org/model"])
        hub.assert_called_once_with("org/model", "main", standard, token=None)
        sync.assert_not_called()

    def test_standalone_model_uses_shared_site_cache_without_peers(self):
        self.env["DGPP_HF_CACHE_MODE"] = "shared"
        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(download_model, "download", return_value=self.snapshot) as hub, \
                patch.object(download_model, "sync_snapshot") as sync, \
                patch.object(download_model, "peer_cache") as verify:
            download_model.main(["--model", "org/model"])
        hub.assert_called_once_with("org/model", "main", self.cache, token=None)
        sync.assert_not_called()
        verify.assert_not_called()

    def test_cache_precedence(self):
        self.assertEqual(cluster_doctor.cache_root({"HF_HOME": "/hf"}), Path("/hf/hub"))
        self.assertEqual(cluster_doctor.cache_root({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hub"}), Path("/hub"))

    def test_hub_api_downloads_full_snapshot_into_selected_cache(self):
        snapshot_download = Mock(return_value=str(self.snapshot))
        with fake_hub(snapshot_download):
            self.assertEqual(download_model.download("org/model", "commit", self.cache), self.snapshot)
        snapshot_download.assert_called_once_with(repo_id="org/model", revision="commit", cache_dir=str(self.cache),
                                                  max_workers=4, token=None)

    def test_hub_limit_precedence_and_peer_sync(self):
        self.env_file.write_text(self.env_file.read_text() + "DGPP_HF_LIMIT_MBPS=8\n")
        with patch.object(download_model, "download", return_value=self.snapshot) as hub, \
                patch.object(download_model, "sync_snapshot") as sync:
            self.invoke()
            hub.assert_called_once_with("org/model", "main", self.cache, token=None, rate=1_000_000)
            self.assertEqual(sync.call_count, 3)
            for call in sync.call_args_list:
                self.assertNotIn("DGPP_HF_LIMIT_MBPS", call.args[2])
                self.assertFalse(call.kwargs)
            self.env["DGPP_HF_LIMIT_MBPS"] = "12.5"
            self.invoke("--local-only")
            self.assertEqual(hub.call_args.kwargs["rate"], 1_562_500)
            self.invoke("--limit-mbps", "0", "--local-only")
            self.assertNotIn("rate", hub.call_args.kwargs)

    def test_hub_limit_applies_to_companions_and_filtered_engram_download(self):
        base = self.make_engram_snapshots()
        table = self.cache / "models--org--table/snapshots/v1"
        table.mkdir(parents=True)
        shutil.copyfile(self.snapshot / "model.safetensors", table / "table.safetensors")
        self.env["DGPP_HF_LIMIT_MBPS"] = "100"
        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(download_model, "download", side_effect=[self.snapshot, table, base]) as hub:
            download_model.main(["--model", "org/model", "--ngram-table-model", "org/table",
                                 "--engram-source", "org/base", "--limit-mbps", "2.5"])
        self.assertEqual([c.kwargs["rate"] for c in hub.call_args_list], [312_500] * 3)
        self.assertEqual(set(hub.call_args.kwargs["allow_patterns"]), cluster_doctor.ENGRAM_FILES)

    def test_invalid_hub_limit_stops_before_download_and_is_ignored_offline(self):
        with patch.object(download_model, "download") as hub, patch.object(download_model, "sync_snapshot"):
            for value in ("-1", "inf", "nan", "1e-8", "slow"):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "--limit-mbps"):
                    self.invoke("--limit-mbps", value)
            self.env["DGPP_HF_LIMIT_MBPS"] = "invalid"
            with self.assertRaisesRegex(ValueError, "DGPP_HF_LIMIT_MBPS"):
                self.invoke()
            self.invoke("--sync-only")
            self.invoke("--verify-only", "--local-only")
            hub.assert_not_called()

    def test_hub_workers_share_one_clock_and_retry_charges_new_bytes_once(self):
        constants = SimpleNamespace(HF_HUB_DISABLE_XET=False, HF_HUB_ENABLE_HF_TRANSFER=True,
                                    DOWNLOAD_CHUNK_SIZE=10 * 1024 * 1024, MAX_HTTP_DOWNLOAD_SIZE=50_000_000_000)

        def http_get(url, temp_file, *, resume_size=0):
            self.assertEqual(temp_file.tell(), resume_size)
            temp_file.write(b"abcd")
            if url == "retry" and not resume_size:
                files.http_get(url=url, temp_file=temp_file, resume_size=4)

        files = SimpleNamespace(http_get=http_get)

        def snapshot_download(**kwargs):
            self.assertTrue(constants.HF_HUB_DISABLE_XET)
            self.assertFalse(constants.HF_HUB_ENABLE_HF_TRANSFER)
            self.assertEqual(constants.DOWNLOAD_CHUNK_SIZE, 10)
            with self.assertRaisesRegex(ValueError, "50 GB.*Xet.*--limit-mbps 0"):
                files.http_get("oversize", io.BytesIO(), expected_size=50_000_000_001)
            output = io.BytesIO()
            files.http_get("retry", output)
            self.assertEqual(output.getvalue(), b"abcdabcd")
            files.http_get("other", io.BytesIO())
            files.http_get("after-read", io.BytesIO())
            files.http_get("after-idle", io.BytesIO())
            raise OSError("interrupted")

        with fake_hub(snapshot_download, constants=constants, file_download=files), \
                patch.object(download_model, "time") as clock:
            # Three simultaneous writes, a 1 ms read after those finish, then a stall.
            clock.monotonic.side_effect = [0, 0, 0, 0.013, 10]
            with self.assertRaisesRegex(OSError, "interrupted"):
                download_model.download("org/model", "main", self.cache, rate=1000)
            delays = [round(c.args[0], 6) for c in clock.sleep.call_args_list]
            self.assertEqual(delays, [0.004, 0.008, 0.012, 0.003, 0.004])
        self.assertIs(files.http_get, http_get)
        self.assertFalse(constants.HF_HUB_DISABLE_XET)
        self.assertTrue(constants.HF_HUB_ENABLE_HF_TRANSFER)
        self.assertEqual(constants.DOWNLOAD_CHUNK_SIZE, 10 * 1024 * 1024)

    def test_token_file_overrides_hub_defaults_for_standalone_download(self):
        token_file = self.root / "head/.hf_token"
        token_file.write_text("file-secret\n")
        hub = Mock(return_value=str(self.snapshot))
        with patch.dict(os.environ, {**self.env, "HF_TOKEN": "exported-secret"}, clear=True), fake_hub(hub):
            download_model.main(["--model", "org/model", "--token-file", "~/.hf_token"])
            self.assertEqual(hub.call_args.kwargs["token"], "file-secret")
            self.assertEqual(os.environ["HF_TOKEN"], "exported-secret")
        self.assertNotIn("secret", self.output.getvalue())

    def test_invalid_token_file_fails_before_download_without_disclosing_contents(self):
        path = self.root / "token"
        for contents in (None, b"  \n", b"file-secret\nsecond", b"file-secret\x00", b"file-secret\xff"):
            if contents is not None:
                path.write_bytes(contents)
            with self.subTest(contents=contents), patch.object(download_model, "download") as hub:
                with self.assertRaisesRegex(ValueError, "--token-file") as error:
                    self.invoke("--token-file", str(path))
                self.assertNotIn("file-secret", str(error.exception))
                hub.assert_not_called()

    def test_access_denial_does_not_echo_hub_response_or_contact_peers(self):
        path = self.root / "token"
        path.write_text("file-secret")
        for status in (401, 403):
            with self.subTest(status=status), fake_hub(Mock(side_effect=HubError(status, "file-secret"))), \
                    patch.object(download_model, "peer_cache") as peer, patch.object(download_model, "sync_snapshot") as sync:
                with self.assertRaisesRegex(ValueError, f"org/model .*{status}.*approval") as error:
                    self.invoke("--token-file", str(path))
                self.assertNotIn("file-secret", str(error.exception))
                self.assertNotIn("file-secret", self.output.getvalue())
                peer.assert_not_called()
                sync.assert_not_called()

    def test_pinned_revision_requires_activation_before_sync(self):
        pinned = self.snapshot.parent / "pinned"
        shutil.copytree(self.snapshot, pinned, symlinks=True)
        with patch.object(download_model, "download", return_value=pinned), patch.object(download_model, "sync_snapshot") as sync:
            with self.assertRaisesRegex(ValueError, "another revision is active"):
                self.invoke("--revision", "pinned")
            sync.assert_not_called()
            self.invoke("--revision", "pinned", "--activate")
        self.assertEqual((pinned.parent.parent / "refs/main").read_text().strip(), "pinned")
        self.assertEqual(sync.call_count, 3)

    def test_failed_peer_stops_sync(self):
        with patch.object(download_model, "sync_snapshot", side_effect=RuntimeError("transfer failed")) as sync:
            with self.assertRaisesRegex(RuntimeError, "transfer failed"):
                self.invoke("--sync-only")
        sync.assert_called_once()

    def test_wrong_coordinator_rejected_before_download(self):
        with patch.object(cluster_doctor.socket, "gethostbyname", side_effect=OSError("not local")), patch.object(download_model, "download") as hub:
            with self.assertRaisesRegex(ValueError, "rank 0"):
                self.invoke()
        hub.assert_not_called()

    def test_manifest_contains_only_selected_snapshot_and_blobs(self):
        repository = self.snapshot.parent.parent
        (repository / "snapshots/other").mkdir()
        (repository / "snapshots/other/private").write_text("unrelated")
        (self.cache / "token").write_text("not-for-peers")
        self.assertEqual(set(cache_sync.snapshot_files(self.snapshot).splitlines()), {
            "blobs/weights", "snapshots/revision/config.json", "snapshots/revision/tokenizer.json",
            "snapshots/revision/chat_template.jinja", "snapshots/revision/model.safetensors"})

    def test_manifest_uses_immediate_targets_for_shared_blobs(self):
        blob = self.snapshot.parent.parent / "blobs/weights"
        shared = self.cache / "blobs/9d/shared-weights"
        shared.parent.mkdir(parents=True)
        blob.rename(shared)
        nested = self.snapshot / "nested/weights-copy"
        nested.parent.mkdir()
        nested.symlink_to("../../../blobs/weights")
        for target in ("../../blobs/9d/shared-weights", str(shared)):
            with self.subTest(target=target):
                blob.unlink(missing_ok=True)
                blob.symlink_to(target)
                self.assertEqual(set(cache_sync.snapshot_files(self.snapshot).splitlines()), {
                    "blobs/weights", "snapshots/revision/config.json", "snapshots/revision/tokenizer.json",
                    "snapshots/revision/chat_template.jinja", "snapshots/revision/model.safetensors",
                    "snapshots/revision/nested/weights-copy"})

    def test_absolute_and_escaping_symlinks_rejected(self):
        shared = self.cache / "blobs/9d/shared-weights"
        shared.parent.mkdir(parents=True)
        shared.write_text("outside the repository")
        link = self.snapshot / "bad-link"
        for target in (str(self.snapshot / "config.json"), str(self.snapshot.parent.parent / "blobs/weights"),
                       "../../refs/main", "../../blobs/../refs/main", "../../blobs/missing",
                       "../../../blobs/9d/shared-weights", "../../blobs"):
            with self.subTest(target=target):
                link.symlink_to(target)
                with self.assertRaises((ValueError, OSError)):
                    cache_sync.snapshot_files(self.snapshot)
                link.unlink()

    def test_invalid_blob_chains_rejected_before_contacting_peer(self):
        blob = self.snapshot.parent.parent / "blobs/weights"
        blob.unlink()
        (blob.parent / "loop").symlink_to("weights")
        shared_directory = self.cache / "blobs/9d"
        shared_directory.mkdir(parents=True)
        for target in ("../../blobs/9d/missing", "loop", "../../blobs/9d"):
            with self.subTest(target=target), patch.object(cache_sync, "peer_cache") as peer:
                blob.symlink_to(target)
                with self.assertRaises((ValueError, OSError, RuntimeError)):
                    cache_sync.sync_snapshot(self.snapshot, "tester@fake-peer", {})
                peer.assert_not_called()
                blob.unlink()

    def test_activation_keeps_old_ref_if_checkpoint_invalid(self):
        ref = self.snapshot.parent.parent / "refs/main"
        ref.write_text("old-revision")
        (self.snapshot / "model.safetensors").unlink()
        with self.assertRaises(OSError):
            cache_sync.activate(self.snapshot)
        self.assertEqual(ref.read_text(), "old-revision")

    def test_failed_transfer_never_activates_peer(self):
        with patch.object(cache_sync, "peer_cache", return_value={"repository": "/cache/models--org--model"}), patch.object(cache_sync, "ssh", return_value="/tmp/dgpp-cache-sync.12345678") as ssh, patch.object(cache_sync.subprocess, "run", side_effect=[Mock(), subprocess.CalledProcessError(23, "rsync")]):
            with self.assertRaises(subprocess.CalledProcessError):
                cache_sync.sync_snapshot(self.snapshot, "tester@fake-peer", {})
        self.assertFalse(any("--activate" in call.args[1] for call in ssh.call_args_list))
        self.assertIn("rmdir", ssh.call_args_list[-1].args[1])

    def local_transport(self):
        peer = self.root / "peer"
        peer.mkdir()
        binaries = self.root / "bin"
        binaries.mkdir()
        fake_ssh = binaries / "ssh"
        shutil.copyfile(ROOT / "tests/fixtures/local_ssh.py", fake_ssh)
        fake_ssh.chmod(0o755)
        return {**self.env, "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                "DGPP_TEST_PEER_HOME": str(peer)}

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_existing_site_syncs_separate_hubs_with_identical_home_relative_paths(self):
        # The same ~/hub setting on both nodes still means two caches.
        env = self.local_transport()
        self.env_file.write_text('DGPP_NODES="127.0.0.1 fake-peer"\nDGPP_SSH_USER="tester"\nHF_HUB_CACHE="~/hub"\n')
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2}))
        peer = self.root / "peer/hub"
        with patch.dict(os.environ, env, clear=True), patch.object(download_model, "download") as hub:
            download_model.main(["--config", str(self.config), "--sync-only"])
            download_model.main(["--config", str(self.config), "--verify-only"])
            hub.assert_not_called()
        copied = cluster_doctor.cached_snapshot("org/model", peer) / "model.safetensors"
        self.assertEqual(copied.read_bytes(), (self.snapshot / "model.safetensors").read_bytes())
        self.assertFalse(copied.samefile(self.snapshot / "model.safetensors"))
        self.assertFalse(list(self.root.rglob("*.ngram")))

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_draft_snapshot_shares_target_tokenizer_and_checks_its_own_config(self):
        env = self.local_transport()
        self.env_file.write_text('DGPP_NODES="127.0.0.1 fake-peer"\nDGPP_SSH_USER="tester"\nHF_HUB_CACHE="~/hub"\n')
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2,
                                           "engine": {"dflash_model": "org/assistant"}}))
        draft = self.cache / "models--org--assistant/snapshots/draft-revision"
        draft.mkdir(parents=True)
        (draft / "config.json").write_text("{}")
        shutil.copyfile(self.snapshot / "model.safetensors", draft / "model.safetensors")
        with patch.dict(os.environ, env, clear=True), \
                patch.object(download_model, "download", side_effect=[self.snapshot, draft]) as hub:
            args = ["--config", str(self.config)]
            download_model.main([*args, "--revision", "revision"])
            self.assertEqual(hub.call_args_list[1].args, ("org/assistant", "main", self.cache))
            download_model.main([*args, "--verify-only"])
            peer = cluster_doctor.cached_snapshot("org/assistant", self.root / "peer/hub")
            self.assertEqual(peer.name, draft.name)
            self.assertFalse((peer / "tokenizer.json").exists())
            (peer / "config.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "config.json"):
                download_model.main([*args, "--verify-only"])
            download_model.main([*args, "--sync-only"])
            self.assertEqual((peer / "config.json").read_text(), "{}")
            (draft / "config.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "draft config.json"):
                download_model.main([*args, "--local-only", "--verify-only"])
            self.assertEqual(hub.call_count, 2)

    def test_explicit_draft_path_stays_local(self):
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                           "engine": {"dflash_model": str(self.root / "draft")}}))
        with patch.object(download_model, "download", return_value=self.snapshot) as hub:
            self.invoke()
        hub.assert_called_once_with("org/model", "main", self.cache, token=None)

    def make_engram_snapshots(self):
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                           "engine": {"engram_source": "org/base"}}))
        (self.snapshot / "config.json").write_text(json.dumps({
            "model_type": "deepseek_v41", "quantization_config": {"quant_method": "deepseek_v41_exl3"}}))
        (self.snapshot / "exl3_moe_plan.json").write_text("{}")
        mapping = {"weight": "model.safetensors", **cluster_doctor.ENGRAM_WEIGHTS}
        (self.snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        base = self.cache / "models--org--base/snapshots/base-revision"
        base.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "dgpp_engram_tables.json"):
            (base / name).write_text("{}")
        (base / "encoding").mkdir()
        (base / "encoding/encoding.py").write_text("")
        for name in set(cluster_doctor.ENGRAM_WEIGHTS.values()):
            keys = [key for key, shard in mapping.items() if shard == name]
            header = json.dumps({key: {"dtype": "F32", "shape": [1], "data_offsets": [4*i, 4*i+4]}
                                 for i, key in enumerate(keys)}).encode()
            (base / name).write_bytes(struct.pack("<Q", len(header)) + header + bytes(len(keys) * 4))
        # An unrelated base-model shard should never be required or copied.
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"other": "unused.safetensors"}}))
        return base

    def test_engram_external_references_are_limited_to_the_pack_and_known_tensors(self):
        base = self.make_engram_snapshots()
        hub = Mock(side_effect=[str(self.snapshot), str(base)])
        with fake_hub(hub):
            self.invoke()
        calls = hub.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertNotIn("allow_patterns", calls[0].kwargs)
        self.assertEqual(calls[1].kwargs["repo_id"], "org/base")
        self.assertEqual(set(calls[1].kwargs["allow_patterns"]), cluster_doctor.ENGRAM_FILES)
        self.invoke("--verify-only")
        with self.assertRaises(FileNotFoundError):
            cluster_doctor.checkpoint_size(self.snapshot)
        index = self.snapshot / "model.safetensors.index.json"
        data = json.loads(index.read_text())
        data["weight_map"]["other"] = "model-00047-of-00048.safetensors"
        index.write_text(json.dumps(data))
        with self.assertRaises(FileNotFoundError):
            self.invoke("--verify-only")
        del data["weight_map"]["other"]
        data["weight_map"]["layers.1.engram.q_weight"] = "other.safetensors"
        index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "external Engram tensors"):
            self.invoke("--verify-only")

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_engram_sync_only_copies_and_validates_the_two_required_base_shards(self):
        base = self.make_engram_snapshots()
        (base / "unused.safetensors").write_bytes(b"unrelated base weights")
        with patch.dict(os.environ, self.local_transport(), clear=True):
            for snapshot, kind, model in ((self.snapshot, "pack", "org/model"), (base, "source", "org/base")):
                cache_sync.sync_snapshot(snapshot, "tester@fake-peer", {}, engram=kind)
                checked = cache_sync.peer_cache("tester@fake-peer", model, {}, verify=True,
                                                revision=snapshot.name, engram=kind)
        peer = Path(checked["snapshot"])
        self.assertEqual({str(p.relative_to(peer)) for p in peer.rglob("*") if p.is_file()},
                         cluster_doctor.ENGRAM_FILES | {"dgpp_engram_tables.json"})
        path = base / "model-00048-of-00048.safetensors"
        path.write_bytes(path.read_bytes().replace(b"engram.wkv.scale", b"engram.bad.scale"))
        with self.assertRaisesRegex(ValueError, "missing tensor"):
            self.invoke("--verify-only")
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke("--verify-only")

    def test_shared_hub_download_sync_and_verify_without_rsync(self):
        env = self.local_transport()
        env["HF_TOKEN"] = "exported-secret"
        token_file = self.root / ".hf_token"
        token_file.write_text("file-secret\n")
        # The two ranks reach the same store at different paths.
        alias = self.root / "peer/shared hub"
        alias.symlink_to(self.cache, target_is_directory=True)
        overrides = json.dumps({"fake-peer": {"HF_HUB_CACHE": str(alias)}})
        self.env_file.write_text(
            f'DGPP_NODES="127.0.0.1 fake-peer"\nDGPP_SSH_USER="tester"\nHF_HUB_CACHE="{self.cache}"\n'
            f'DGPP_HF_CACHE_MODE=shared\nDGPP_NODE_OVERRIDES=\'{overrides}\'\n')
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2,
                                           "engine": {"ngram_table_model": "org/table"}}))
        table = self.cache / "models--org--table/snapshots/v1"
        table.mkdir(parents=True)
        shutil.copyfile(self.snapshot / "model.safetensors", table / "table.safetensors")
        before = {p: p.lstat().st_mtime_ns for p in self.cache.rglob("*")}
        with patch.dict(os.environ, env, clear=True), \
                patch.object(download_model, "download", side_effect=[self.snapshot, table]) as hub, \
                patch.object(shutil, "which", side_effect=lambda name: name if name == "ssh" else None), \
                patch.object(subprocess, "run", wraps=subprocess.run) as run:
            args = ["--config", str(self.config), "--token-file", str(token_file)]
            download_model.main(args)
            token_file.unlink()
            for flag in ("--sync-only", "--verify-only"):
                download_model.main([*args, flag])
        self.assertEqual(hub.call_count, 2)
        self.assertEqual(hub.call_args_list[0].args, ("org/model", "main", self.cache))
        self.assertEqual(hub.call_args_list[1].args, ("org/table", "main", self.cache))
        self.assertTrue(all(c.kwargs["token"] == "file-secret" for c in hub.call_args_list))
        self.assertEqual(run.call_count, 6)
        self.assertTrue(all(c.args[0][0] == "ssh" for c in run.call_args_list))
        self.assertTrue(all("HF_TOKEN" not in c.kwargs["env"] for c in run.call_args_list))
        for credential in ("exported-secret", "file-secret", str(token_file)):
            self.assertNotIn(credential, str(run.call_args_list))
            self.assertNotIn(credential, self.output.getvalue())
        self.assertEqual(before, {p: p.lstat().st_mtime_ns for p in self.cache.rglob("*")})
        self.assertFalse((table.parent.parent / "refs/main").exists())

    def test_cache_mode_flag_overrides_site_in_both_directions(self):
        for configured, flag in (("separate", "shared"), ("shared", "separate")):
            self.env["DGPP_HF_CACHE_MODE"] = configured
            with self.subTest(flag=flag), patch.object(download_model, "sync_snapshot") as sync, \
                    patch.object(download_model, "peer_cache") as verify:
                self.invoke("--sync-only", "--cache-mode", flag)
                self.assertEqual(sync.call_count, 3 if flag == "separate" else 0)
                self.assertEqual(verify.call_count, 3 if flag == "shared" else 0)
                for call in verify.call_args_list:
                    self.assertNotIn("DGPP_HF_CACHE_MODE", call.args[2])
                    self.assertEqual(call.kwargs, {"verify": True, "revision": "revision"})

    def test_invalid_site_mode_stops_before_download(self):
        self.env["DGPP_HF_CACHE_MODE"] = "sharedd"
        with patch.object(download_model, "download") as hub, self.assertRaisesRegex(ValueError, "DGPP_HF_CACHE_MODE"):
            self.invoke()
        hub.assert_not_called()

    def test_shared_cache_verification_failure_does_not_try_to_copy(self):
        env = self.local_transport()
        peer = self.root / "peer/hub"
        shutil.copytree(self.cache, peer, symlinks=True)
        (peer / "models--org--model/refs/main").write_text("other")
        (peer / "models--org--model/snapshots/other").mkdir()
        self.env_file.write_text('DGPP_NODES="127.0.0.1 fake-peer"\nDGPP_SSH_USER="tester"\nHF_HUB_CACHE="~/hub"\n')
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2}))
        with patch.dict(os.environ, env, clear=True), patch.object(download_model, "sync_snapshot") as sync:
            with self.assertRaisesRegex(RuntimeError, "revision"):
                download_model.main(["--config", str(self.config), "--cache-mode", "shared", "--sync-only"])
        sync.assert_not_called()

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_separate_cache_activates_standalone_table_without_tokenizer(self):
        env = self.local_transport()
        table = self.cache / "models--org--table/snapshots/v1"
        table.mkdir(parents=True)
        shutil.copyfile(self.snapshot / "model.safetensors", table / "table.safetensors")
        with patch.dict(os.environ, env, clear=True):
            cache_sync.sync_snapshot(table, "tester@fake-peer", {}, shards_only=True)
            checked = cache_sync.peer_cache("tester@fake-peer", "org/table", {}, verify=True,
                                            revision="v1", shards_only=True)
        self.assertEqual(checked["size"], cluster_doctor.shard_bytes(table))
        self.assertEqual((Path(checked["repository"]) / "refs/main").read_text().strip(), "v1")

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_real_rsync_over_local_test_transport(self):
        self.check_real_rsync()

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_real_rsync_with_relative_shared_blobs(self):
        self.check_real_rsync(shared_links="relative")

    @unittest.skipUnless(shutil.which("rsync"), "rsync integration requires rsync")
    def test_real_rsync_with_absolute_shared_blobs(self):
        self.check_real_rsync(shared_links="absolute")

    def check_real_rsync(self, shared_links=None):
        if shared_links:
            source_blob = self.snapshot.parent.parent / "blobs/weights"
            shared = self.cache / "blobs/9d/shared-weights"
            shared.parent.mkdir(parents=True)
            source_blob.rename(shared)
            source_blob.symlink_to(shared if shared_links == "absolute" else "../../blobs/9d/shared-weights")
        (self.cache / "token").write_text("not-for-peers")
        env = self.local_transport()
        env["HF_TOKEN"] = "exported-secret"
        peer = Path(env["DGPP_TEST_PEER_HOME"])
        destination = peer / ".cache/huggingface/hub/models--org--model"
        (destination / "refs").mkdir(parents=True)
        (destination / "refs/main").write_text("old-revision")
        (destination / "snapshots/old-revision").mkdir(parents=True)
        unrelated = destination / "snapshots/old-revision/keep"
        unrelated.write_text("keep this")
        # Existing same-size corrupt content must be repaired, not size-skipped.
        blob = destination / "blobs/weights"
        blob.parent.mkdir()
        original = (self.snapshot / "model.safetensors").read_bytes()
        if shared_links == "relative":
            # Repair a prior transfer that preserved the shared-store link.
            blob.symlink_to("../../blobs/9d/shared-weights")
        else:
            blob.write_bytes(b"x" * len(original))
        with patch.dict(os.environ, env, clear=True):
            with patch.object(cache_sync.subprocess, "run", wraps=subprocess.run) as run:
                cache_sync.sync_snapshot(self.snapshot, "tester@fake-peer", {})
            self.assertTrue(all("HF_TOKEN" not in call.kwargs["env"] for call in run.call_args_list))
            transfers = [call for call in run.call_args_list
                         if call.args[0][0] == "rsync" and "--files-from=-" in call.args[0]]
            self.assertEqual(len(transfers), 1)
            # Absolute links could accidentally work while the source is present.
            shutil.rmtree(self.cache)
            verified = cache_sync.peer_cache("tester@fake-peer", "org/model", {}, verify=True, revision="revision")
            with self.assertRaisesRegex(RuntimeError, "revision"):
                cache_sync.peer_cache("tester@fake-peer", "org/model", {}, verify=True, revision="wrong")
        self.assertEqual((destination / "refs/main").read_text().strip(), "revision")
        copied = destination / "snapshots/revision/model.safetensors"
        self.assertTrue(copied.is_symlink())
        self.assertEqual(os.readlink(copied), "../../blobs/weights")
        self.assertTrue(blob.is_file())
        self.assertFalse(blob.is_symlink())
        self.assertEqual(copied.read_bytes(), original)
        self.assertEqual(unrelated.read_text(), "keep this")
        self.assertEqual(verified["repository"], str(destination))
        self.assertFalse((peer / ".cache/huggingface/token").exists())
        self.assertFalse((destination.parent / "token").exists())
        self.assertFalse((destination.parent / "blobs").exists())

    def test_explicit_config_forwarded_by_bash_wrapper(self):
        result = subprocess.run(["bash", str(ROOT / "scripts/serve_run.sh"), "resolve", "--config", str(self.config)], env=self.env, text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["model"], "org/model")

    def test_discovery_maps_spark_device_to_interface(self):
        port = self.root / "infiniband/rocep1s0f0/ports/1"
        for directory in ("gid_attrs/types", "gid_attrs/ndevs", "gids"):
            (port / directory).mkdir(parents=True)
        (port / "state").write_text("4: ACTIVE")
        (port / "link_layer").write_text("Ethernet")
        for index, gid in (("0", "fe80::1"), ("3", "::ffff:192.0.2.11")):
            (port / "gid_attrs/types" / index).write_text("RoCE v2")
            (port / "gid_attrs/ndevs" / index).write_text("enp1s0f0np0")
            (port / "gids" / index).write_text(gid)
        addresses = [{"ifname": "enp1s0f0np0", "mtu": 9000,
                      "addr_info": [{"local": "192.0.2.11", "prefixlen": 24}]}]
        # The subnet's own route is not a host route. The one to a single address through this port is.
        routes = [{"dst": "192.0.2.0/24", "dev": "enp1s0f0np0", "scope": "link"},
                  {"dst": "192.0.2.12", "dev": "enp1s0f0np0", "scope": "link"}]
        def ip(argv, **_):
            reply = addresses if argv[-1] == "address" else routes if argv[2] == "-4" else []
            return Mock(returncode=0, stdout=json.dumps(reply))
        with patch.object(cluster_doctor, "command", ip):
            rows = cluster_doctor.roce_inventory(self.root / "infiniband")
        self.assertTrue(rows[0]["usable"])
        self.assertEqual(rows[0]["gids"], [{"index": 3, "address": "192.0.2.11", "interface": "enp1s0f0np0", "mtu": 9000,
                                            "ips": ["192.0.2.11/24"], "host_routes": ["192.0.2.12"]}])
        self.assertEqual(discover_roce.suggestions(rows), {"DGPP_ROCE_DEVICES": "rocep1s0f0", "DGPP_ROCE_GID_INDICES": "3"})
        rows[0]["gids"].append({"index": 4})
        self.assertNotIn("DGPP_ROCE_GID_INDICES", discover_roce.suggestions(rows))
        rows[0]["usable"] = False
        self.assertIsNone(discover_roce.suggestions(rows))

    def test_discovery_gives_a_route_to_the_gid_its_source_names(self):
        # A cable port that kept its older address and got a second one for the host routes: two GIDs.
        port = self.root / "infiniband/rocep1s0f1/ports/1"
        for directory in ("gid_attrs/types", "gid_attrs/ndevs", "gids"):
            (port / directory).mkdir(parents=True)
        (port / "state").write_text("4: ACTIVE")
        (port / "link_layer").write_text("Ethernet")
        for index, gid in (("3", "::ffff:192.0.2.11"), ("5", "::ffff:198.51.100.11")):
            (port / "gid_attrs/types" / index).write_text("RoCE v2")
            (port / "gid_attrs/ndevs" / index).write_text("enp1s0f1np1")
            (port / "gids" / index).write_text(gid)
        addresses = [{"ifname": "enp1s0f1np1", "mtu": 9000, "addr_info": [
            {"local": "192.0.2.11", "prefixlen": 31}, {"local": "198.51.100.11", "prefixlen": 32}]}]

        def claimed(route):
            def ip(argv, **_):
                reply = addresses if argv[-1] == "address" else [route] if argv[2] == "-4" else []
                return Mock(returncode=0, stdout=json.dumps(reply))
            with patch.object(cluster_doctor, "command", ip):
                rows = cluster_doctor.roce_inventory(self.root / "infiniband")
            return {gid["index"]: gid["host_routes"] for gid in rows[0]["gids"]}

        route = {"dst": "198.51.100.20", "dev": "enp1s0f1np1", "scope": "link"}
        self.assertEqual(claimed({**route, "prefsrc": "198.51.100.11"}), {3: [], 5: ["198.51.100.20"]})
        self.assertEqual(claimed({**route, "prefsrc": "192.0.2.11"}), {3: ["198.51.100.20"], 5: []})
        # A route with no source belongs to every GID of its port. So does one whose source is an
        # address this port does not carry: it picks none of them, and the peer must not vanish.
        for source in ({}, {"prefsrc": "203.0.113.7"}):
            with self.subTest(source=source):
                self.assertEqual(claimed({**route, **source}), {3: ["198.51.100.20"], 5: ["198.51.100.20"]})
        # With one address on the port such a route still names the peer, as it did before sources were read.
        for name in ("gid_attrs/types/3", "gid_attrs/ndevs/3", "gids/3"):
            (port / name).unlink()
        self.assertEqual(claimed({**route, "prefsrc": "203.0.113.7"}), {5: ["198.51.100.20"]})

    def test_discovery_does_not_guess_more_than_two_lanes(self):
        self.assertIsNone(discover_roce.suggestions([]))
        self.assertIsNone(discover_roce.suggestions([{"usable": True}] * 3))

    def test_empty_explicit_config_is_rejected_by_every_entry_point(self):
        commands = [("dgpp-cluster", "resolve"), ("site_env.py", "resolve"),
                    ("download_model.py",), ("discover_roce.py",),
                    ("prepare_data.py", "tokens")]
        for command in commands:
            for value in ("", "   "):
                with self.subTest(command=command, value=value):
                    result = subprocess.run([sys.executable, str(ROOT / "scripts" / command[0]),
                                             *command[1:], "--config", value], env=self.env,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("--config must not be empty", result.stderr)
                    self.assertEqual(result.stdout, "")

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("c++"), "requires CMake and a host compiler")
    def test_missing_cuda_compiler_reports_setup_action(self):
        result = subprocess.run(["cmake", "-S", str(ROOT), "-B", str(self.root / "cmake-missing"),
                                 "-DCMAKE_CUDA_COMPILER=NOTFOUND"], env=self.env,
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CUDA compiler not found", result.stderr)
        self.assertIn("CUDACXX=", result.stderr)
        self.assertNotIn("Failed to detect a default CUDA architecture", result.stderr)

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("c++"), "requires CMake and a host compiler")
    def test_invalid_explicit_cuda_root_does_not_fall_back(self):
        result = subprocess.run(["cmake", "-S", str(ROOT), "-B", str(self.root / "cmake-root"),
                                 f"-DCUDAToolkit_ROOT={self.root / 'absent'}"], env=self.env,
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No nvcc under CUDAToolkit_ROOT=", result.stderr)

    def test_release_packaging_preserves_testing_build_directory(self):
        build = self.root / "build-ci"
        build.mkdir()
        cache = build / "CMakeCache.txt"
        for build_type in ("Debug", "RelWithDebInfo", ""):
            original = f"CMAKE_BUILD_TYPE:STRING={build_type}\n"
            cache.write_text(original)
            for arguments in ([], ["--no-build"]):
                with self.subTest(build_type=build_type, arguments=arguments):
                    result = subprocess.run(["bash", str(ROOT / "scripts/release.sh"), *arguments],
                                            env={**self.env, "DGPP_BUILD_DIR": str(build)},
                                            capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("release requires a Release build", result.stderr)
                    self.assertEqual(cache.read_text(), original)

    @unittest.skipUnless(shutil.which("c++") and shutil.which("readelf"), "requires a host compiler and readelf")
    def test_release_packaging_rejects_debug_artifact(self):
        build = self.root / "build-release"
        build.mkdir()
        (build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\nDGPP_SANITIZE:STRING=\n")
        subprocess.run(["c++", "-g", "-x", "c++", "-", "-o", str(build / "dgpp-serve")],
                       input="int main() { return 0; }\n", text=True, capture_output=True, check=True, timeout=30)
        result = subprocess.run(["bash", str(ROOT / "scripts/release.sh"), "--no-build"],
                                env={**self.env, "DGPP_BUILD_DIR": str(build)},
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("release binary contains debug information", result.stderr)

    def test_release_packaging_rejects_sanitizer_build(self):
        build = self.root / "build-release"
        build.mkdir()
        (build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\nDGPP_SANITIZE:STRING=address\n")
        result = subprocess.run(["bash", str(ROOT / "scripts/release.sh"), "--no-build"],
                                env={**self.env, "DGPP_BUILD_DIR": str(build)},
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("release cannot contain sanitizer instrumentation", result.stderr)

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("c++"), "requires CMake and a host compiler")
    def test_bundled_pcre2_install_requires_only_linked_library(self):
        # Exercise the actual dependency setup without CUDA or downloads.
        # Like PCRE2, this fixture installs both its core and POSIX libraries,
        # but the consumer links/builds only the core library.
        source = self.root / "release-fixture"
        dependency = source / "pcre2"
        dependency.mkdir(parents=True)
        (dependency / "core.cpp").write_text("int pcre_fixture() { return 0; }\n")
        (dependency / "posix.cpp").write_text("int unused_posix_fixture() { return 0; }\n")
        (dependency / "pcre2.h").write_text("int pcre_fixture();\n")
        (dependency / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.25)\nproject(pcre2 LANGUAGES CXX)\n"
            "add_library(pcre2-8-static STATIC core.cpp)\n"
            "add_library(pcre2-posix-static STATIC posix.cpp)\n"
            "install(TARGETS pcre2-8-static pcre2-posix-static ARCHIVE DESTINATION lib)\n"
            "install(FILES pcre2.h DESTINATION include)\n")
        (source / "main.cpp").write_text("int pcre_fixture(); int main() { return pcre_fixture(); }\n")
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.25)\nproject(release_fixture LANGUAGES CXX)\n"
            # Empty defined results force the bundled branch even if the host
            # has development headers; FetchContent uses our local fixture.
            'set(PCRE2_INCLUDE_DIR "")\nset(PCRE2_LIBRARY "")\n'
            f'set(FETCHCONTENT_SOURCE_DIR_PCRE2 "{dependency.as_posix()}")\n'
            f'include("{(ROOT / "cmake/pcre2.cmake").as_posix()}")\n'
            "add_executable(consumer main.cpp)\n"
            "target_link_libraries(consumer PRIVATE dgpp_pcre2)\n"
            "install(TARGETS consumer RUNTIME DESTINATION bin)\n")
        build, stage = self.root / "release-build", self.root / "release-stage"
        commands = (["cmake", "-S", str(source), "-B", str(build)],
                    ["cmake", "--build", str(build), "--target", "consumer"],
                    ["cmake", "--install", str(build), "--prefix", str(stage)])
        for command in commands:
            result = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(list(build.rglob("*posix*.a")), "unused POSIX library must not be required")
        self.assertEqual({p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()},
                         {"bin/consumer"}, "dependency development files must not enter the release")
        subprocess.run([str(stage / "bin/consumer")], check=True, timeout=10)

    def test_discovery_selection_matches_device_order_and_overrides(self):
        rows = [{"device": device, "port": port, "active": active}
                for device, port, active in (("z", "1", True), ("a", "1", True),
                                            ("b", "2", True), ("c", "1", False))]
        self.assertEqual(discover_roce.selection(rows, {}),
                         {"mode": "automatic", "devices": ["a", "z"], "gid_indices": None})
        self.assertEqual(discover_roce.selection(rows, {"DGPP_ROCE_DEVICES": "z a", "DGPP_ROCE_GID_INDICES": "3 4"}),
                         {"mode": "configured", "devices": ["z", "a"], "gid_indices": ["3", "4"]})

    def test_discovery_preserves_partial_results_and_checks_later_peers(self):
        rows = [{"device": "nic0", "port": "1", "active": True, "usable": True,
                 "gids": [{"interface": "eth0", "ips": ["192.0.2.1/24"], "address": "192.0.2.1", "mtu": 9000, "index": 3}]}]
        for json_mode in (False, True):
            for error in (Mock(returncode=255, stderr="Host key verification failed"),
                          subprocess.TimeoutExpired("ssh", 30)):
                with self.subTest(json_mode=json_mode, error=error):
                    output = io.StringIO()
                    with patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(output), \
                            patch.object(cluster_doctor, "roce_inventory", return_value=rows), \
                            patch.object(discover_roce.subprocess, "run", side_effect=[error,
                                         Mock(returncode=0, stdout=json.dumps(rows)),
                                         Mock(returncode=0, stdout="[]")]) as remote:
                        result = discover_roce.main(["--config", str(self.config), *(["--json"] if json_mode else [])])
                    self.assertEqual(result, 1)
                    self.assertEqual(remote.call_count, 3)
                    if json_mode:
                        data = json.loads(output.getvalue())
                        self.assertEqual(set(data["inventories"]), {"127.0.0.1", "peer2", "peer3"})
                        self.assertEqual(set(data["errors"]), {"peer1"})
                        self.assertNotIn("peer1", data["selections"])
                    else:
                        self.assertIn("locally eligible", output.getvalue())
                        self.assertIn("Deployment lane order (automatic): nic0", output.getvalue())
                        self.assertIn("FAIL peer1: inventory unknown", output.getvalue())
                        self.assertIn("peer2: verbs device", output.getvalue())

    def test_local_discovery_success_and_single_node_selection(self):
        with patch.object(cluster_doctor, "roce_inventory", return_value=[]), \
                patch.object(discover_roce.subprocess, "run") as remote:
            self.assertEqual(discover_roce.main([]), 0)
        remote.assert_not_called()
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1}))
        with patch.dict(os.environ, self.env, clear=True), patch.object(cluster_doctor, "roce_inventory", return_value=[]):
            self.assertEqual(discover_roce.main(["--config", str(self.config)]), 0)
        self.assertIn("not needed (single node)", self.output.getvalue())

    def test_doctor_does_not_invent_lane_counts_for_failed_probes(self):
        with patch.dict(os.environ, self.env, clear=True):
            cfg = site_env.resolve_config(self.config)
        report = {"rank": 0, "devices": ["nic0", "nic1"], "checks": []}
        with patch.object(cluster_doctor, "probe", return_value=report), \
                patch.object(cluster_doctor.subprocess, "run", return_value=Mock(returncode=255, stderr="Host key verification failed")):
            self.assertEqual(cluster_doctor.check_cluster(cfg, None, "/log", "/stage", "tester"), 1)
        output = self.output.getvalue()
        self.assertNotIn("lane counts differ", output)
        self.assertIn("lane counts are unknown", output)
        self.assertIn("Preflight: 3 failed check(s)", output)

    def test_real_lane_mismatch_still_prints_summary(self):
        with patch.dict(os.environ, self.env, clear=True):
            cfg = site_env.resolve_config(self.config)
        report = {"rank": 0, "devices": ["nic0", "nic1"], "checks": []}
        peer = {"rank": 1, "devices": ["nic0"], "checks": []}
        with patch.object(cluster_doctor, "probe", return_value=report), \
                patch.object(cluster_doctor.subprocess, "run", return_value=Mock(returncode=0, stdout=json.dumps(peer))):
            self.assertEqual(cluster_doctor.check_cluster(cfg, None, "/log", "/stage", "tester"), 1)
        output = self.output.getvalue()
        self.assertIn("lane counts differ between successfully inspected nodes", output)
        self.assertIn("Preflight: 1 failed check(s)", output)

    def test_missing_checkpoint_recovery_uses_head_download_and_sync(self):
        spec = {"rank": 0, "nodes": ["127.0.0.1"], "model": "org/missing", "env": {"HF_HUB_CACHE": str(self.cache)},
                "paths": {}, "http_bind": "127.0.0.1", "ports": {"http": 0}, "binary": None}
        with patch.object(cluster_doctor, "command", return_value=Mock(returncode=0, stdout="")):
            report = cluster_doctor.probe(spec)
        check = next(check for check in report["checks"] if check["check"] == "checkpoint")
        self.assertEqual(check["status"], "fail")
        self.assertIn("on rank 0 run .venv/bin/python scripts/download_model.py --config FILE", check["detail"])
        self.assertIn("--sync-only", check["detail"])
        self.assertNotIn("download the complete checkpoint on this node", check["detail"])


if __name__ == "__main__":
    unittest.main()
