"""Download once on rank 0, then verify a shared cache or sync separate caches.

Use --config FILE for a deployment or --model ORG/NAME for a local download.
The default cache is ~/.cache/huggingface/hub; HF_HUB_CACHE and HF_HOME override
it. Only rank 0 contacts Hugging Face. In shared mode peers verify the active
revision over SSH. In separate mode peers receive the selected snapshot and
blobs over rsync/SSH. Stop deployments using this checkpoint before changing it.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from cache_sync import activate, peer_cache, sync_snapshot
from cluster_doctor import ENGRAM_FILES, cache_root, cached_snapshot, require_head, snapshot_size
from site_env import HF_CACHE_MODES, cache_environment, config_argument, hf_cache_mode, resolve_config, settings


def read_token(path):
    """Read a rank-0 credential without including its contents in errors."""
    try:
        token = path.expanduser().read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        raise ValueError("cannot read --token-file on rank 0, expected a text file containing one Hugging Face token") from None
    if not token or not token.isprintable() or " " in token:
        raise ValueError("--token-file must contain one nonempty Hugging Face token")
    return token


def download_rate(value):
    """Convert decimal megabits/s to bytes/s, reserving zero for unlimited."""
    try:
        mbps = float(value)
        rate = int(mbps * 125_000)
        if rate > 0 or mbps == 0:
            return rate
    except (ValueError, OverflowError):
        pass
    raise ValueError("--limit-mbps or DGPP_HF_LIMIT_MBPS must be a finite rate of at least 1 byte/s, or 0 for unlimited")


@contextmanager
def limit_hub_downloads(rate):
    if not rate:
        yield
        return

    from huggingface_hub import constants, file_download

    # Both Hub 0.x and 1.x synchronously write each HTTP chunk before reading
    # the next. Pace that loop, keeping the client's auth, retries and cache.
    # All snapshot workers reserve time on one clock. Idle time earns no burst.
    lock = threading.Lock()
    deadline = 0.0

    class LimitedWriter:
        def __init__(self, output):
            self.output = output

        def __getattr__(self, name):
            return getattr(self.output, name)

        def write(self, data):
            nonlocal deadline
            duration = len(data) / rate
            with lock:
                now = time.monotonic()
                # Count time spent reading and writing between chunks. Restart
                # the clock after a stall instead of catching up in a burst.
                if now - deadline >= duration:
                    deadline = now
                deadline += duration
                delay = deadline - now
            time.sleep(delay)
            return self.output.write(data)

    http_get = file_download.http_get

    def limited_get(url, temp_file, **kwargs):
        # The Hub's usual error suggests installing Xet, even when it is
        # already installed and intentionally disabled for the rate cap.
        size = kwargs.get("expected_size")
        if size and not kwargs.get("resume_size") and size > constants.MAX_HTTP_DOWNLOAD_SIZE:
            raise ValueError("capped Hugging Face downloads use HTTP, which supports individual files up to "
                             f"{constants.MAX_HTTP_DOWNLOAD_SIZE / 1e9:g} GB. This file requires Xet. "
                             "Use --limit-mbps 0 only if an unlimited download is safe.")
        # Hub retries can call http_get recursively on the same file.
        if not isinstance(temp_file, LimitedWriter):
            temp_file = LimitedWriter(temp_file)
        return http_get(url, temp_file, **kwargs)

    # Native transfer backends bypass the HTTP loop. Limit read-ahead per
    # worker to 10 ms of traffic or 64 KiB instead of the Hub's 10 MiB.
    chunk_size = min(64 * 1024, max(1, rate // 100))
    with (patch.object(constants, "HF_HUB_DISABLE_XET", True),
          patch.object(constants, "HF_HUB_ENABLE_HF_TRANSFER", False, create=True),
          patch.object(constants, "DOWNLOAD_CHUNK_SIZE", chunk_size),
          patch.object(file_download, "http_get", limited_get)):
        yield


def download(model, revision, root, *, token=None, allow_patterns=None, rate=0):
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as error:
        raise ValueError("use .venv/bin/python scripts/download_model.py with requirements-download.txt installed") from error
    try:
        # None preserves the Hub client's HF_TOKEN and saved-login behaviour.
        options = {"allow_patterns": allow_patterns} if allow_patterns else {}
        with limit_hub_downloads(rate):
            return Path(snapshot_download(repo_id=model, revision=revision, cache_dir=str(root),
                                          max_workers=4, token=token, **options))
    except HfHubHTTPError as error:
        status = getattr(error.response, "status_code", None)
        if status in (401, 403):
            raise ValueError(f"Hugging Face denied access to {model} (HTTP {status}). "
                             "Check the account's model approval and token read permissions. "
                             "Use --token-file FILE, export HF_TOKEN or run hf auth login on rank 0.") from None
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=config_argument, help="deployment JSON for rank 0 and peer cache settings")
    source.add_argument("--model", help="Hugging Face repository for a local-only download")
    parser.add_argument("--token-file", type=Path, metavar="FILE",
                        help="read a Hugging Face token on rank 0 for this download, overriding HF_TOKEN and saved login")
    parser.add_argument("--limit-mbps", metavar="MBPS",
                        help="cap total Hugging Face downloads in megabits/s, leaving peer sync unchanged "
                             "(overrides DGPP_HF_LIMIT_MBPS, default 0 for unlimited)")
    parser.add_argument("--cache-dir", type=Path, help="local-only override; use .env for deployment cache paths")
    parser.add_argument("--cache-mode", choices=HF_CACHE_MODES,
                        help="shared verifies peers in place, separate copies by rsync (overrides DGPP_HF_CACHE_MODE, default separate)")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--activate", action="store_true", help="explicitly select a non-main downloaded revision")
    parser.add_argument("--local-only", action="store_true", help="skip peers for this invocation")
    parser.add_argument("--ngram-table-model", help="local-only: the repository holding the Qwen n-gram table's shards")
    parser.add_argument("--engram-source", help="local-only: the DeepSeek-V4.1 release supplying Engram shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sync-only", action="store_true", help="use the active snapshot without Hub access, verifying shared or syncing separate caches")
    mode.add_argument("--verify-only", action="store_true", help="check active snapshots locally and over SSH, without downloads or writes")
    args = parser.parse_args(argv)
    if args.config and args.cache_dir:
        parser.error("use HF_HUB_CACHE or DGPP_NODE_OVERRIDES in .env with --config")
    if (args.sync_only or args.verify_only) and (args.activate or args.revision != "main"):
        parser.error("sync-only and verify-only use the active snapshot; omit --revision and --activate")
    if args.sync_only and (not args.config or args.local_only):
        parser.error("--sync-only needs --config and cannot be combined with --local-only")
    values = settings()
    cache_mode = args.cache_mode or hf_cache_mode(values)
    cfg = resolve_config(args.config, values) if args.config else None
    if cfg:
        require_head(cfg["nodes"][0])
    model = cfg["model"] if cfg else args.model
    engine = (cfg or {}).get("engine") or {}
    table_model = engine.get("ngram_table_model") if cfg else args.ngram_table_model
    engram_source = engine.get("engram_source") if cfg else args.engram_source
    pack = {"engram": "pack"} if engram_source else {}
    draft_model = engine.get("dflash_model")
    # The server also accepts a local directory. Only Hub IDs are distributed.
    if draft_model and (Path(draft_model).is_dir() or len(draft_model.split("/")) != 2 or
                        any(part in ("", ".", "..", "~") for part in draft_model.split("/"))):
        draft_model = None
    env = {**os.environ, **(cfg["node_env"][0] if cfg else cache_environment(values))}
    root = args.cache_dir.expanduser() if args.cache_dir else cache_root(env)
    peers = list(enumerate(cfg["nodes"]))[1:] if cfg and not args.local_only else []
    verify_peers = args.verify_only or cache_mode == "shared"
    if peers:
        for tool in (["ssh"] if verify_peers else ["ssh", "rsync"]):
            if not shutil.which(tool):
                parser.error(f"{tool} is required for peer cache preparation")
        if cache_mode == "shared":
            print("Shared Hub cache selected. Verifying peers in place without rsync.", flush=True)
    # Only rank 0 contacts the Hub, including for any companion repositories.
    offline = args.sync_only or args.verify_only
    if offline:
        snapshot = cached_snapshot(model, root)
    else:
        limit = args.limit_mbps if args.limit_mbps is not None else values.get("DGPP_HF_LIMIT_MBPS", "0")
        rate = download_rate(limit)
        hub_options = {"token": read_token(args.token_file) if args.token_file else None}
        if rate:
            print(f"Limiting Hugging Face downloads to {rate / 125_000:g} Mbps across all workers.", flush=True)
            hub_options["rate"] = rate
        snapshot = download(model, args.revision, root, **hub_options)
    size = snapshot_size(snapshot, **pack)
    if args.activate:
        activate(snapshot, **pack)
    if cached_snapshot(model, root).resolve() != snapshot.resolve():
        raise ValueError("another revision is active; use --activate to select the downloaded revision before syncing")
    print(f"Verified on rank 0: {model}, revision {snapshot.name}, {size / 2**30:.1f} GiB of indexed weights", flush=True)
    for rank, host in peers:
        target = f"{cfg['ssh_user']}@{host}"
        if verify_peers:
            peer_cache(target, model, cfg["node_env"][rank], verify=True, revision=snapshot.name, **pack)
            print(f"Verified rank {rank} ({host}): revision {snapshot.name}", flush=True)
        else:
            sync_snapshot(snapshot, target, cfg["node_env"][rank], **pack)
    # A separate draft has a config and weights, but shares the target's
    # tokenizer. An external Qwen n-gram table needs only its shards.
    for repo, label, kind in ((draft_model, "draft", {"draft": True}),
                              (table_model, "n-gram table", {"shards_only": True}),
                              (engram_source, "Engram source", {"engram": "source"})):
        if not repo:
            continue
        if offline:
            companion = cached_snapshot(repo, root)
        elif kind.get("engram"):
            # Keep the active base revision, including its generated sidecar.
            # Fetch only the two Engram shards and metadata used by this pack.
            revision = "main"
            if (root / ("models--" + repo.replace("/", "--")) / "refs/main").is_file():
                revision = cached_snapshot(repo, root).name
            companion = download(repo, revision, root, allow_patterns=sorted(ENGRAM_FILES), **hub_options)
        else:
            companion = download(repo, "main", root, **hub_options)
        size = snapshot_size(companion, **kind)
        if cached_snapshot(repo, root).resolve() != companion.resolve():
            raise ValueError(f"another revision of the {label} repository is active; activate it before syncing")
        print(f"Verified on rank 0: {label} {repo}, revision {companion.name}, {size / 2**30:.1f} GiB of shards", flush=True)
        for rank, host in peers:
            target = f"{cfg['ssh_user']}@{host}"
            if verify_peers:
                peer_cache(target, repo, cfg["node_env"][rank], verify=True, revision=companion.name, **kind)
                print(f"Verified rank {rank} ({host}): {label} revision {companion.name}", flush=True)
            else:
                sync_snapshot(companion, target, cfg["node_env"][rank], **kind)
    print("Snapshot validation checks metadata and shard lengths.")
    if peers and not verify_peers:
        print("Transfers use rsync content checksums.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"checkpoint setup: {error}", file=sys.stderr)
        raise SystemExit(2)
