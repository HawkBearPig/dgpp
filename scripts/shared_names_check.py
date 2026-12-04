#!/usr/bin/env python3
"""Guard against shared engine code re-acquiring a family name (issue #201).

The engine's shared mechanisms — the speculative verify/verdict kernels, the
compressed-matrix and routed-expert types, the cross-family helpers, the
resident-image-dir hub — must keep neutral names, wherever they are used. A
family name on shared code produces wrong-family diagnostics (a non-GLM family
failing with a glm_* message) and makes the shared layer look family-specific.

This is a REGRESSION GUARD, not a blanket "no Glm* in src/engine" rule:
src/engine and src/serve legitimately hold GLM-FAMILY-SPECIFIC code (the GLM
vision frontend, the GLM TP-bus samplers, the GlmFamily serve dispatch), which
keeps its GLM name on purpose. The check forbids only the specific shared
symbols that issue #201 moved, from reappearing under their old family names in
the shared engine, the serve app, or a non-GLM family's sources.

Run from the repository root. Exit status 1 lists every reintroduction.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

# Directories whose code is family-agnostic shared machinery, plus every
# non-GLM family's sources. The GLM families (glm, glm4, glm_dsa) are exempt:
# they may name shared things after themselves internally, but no one else may.
SHARED_DIRS = ["src/engine", "src/serve", "apps"]
NON_GLM_FAMILY_DIRS = [
    "src/models/qwen",
    "src/models/mimo",
    "src/models/flint",
    "src/models/inkling2",
    "src/models/minimax",
    "src/models/dory",
    "src/models/ergo",
    "src/models/dsv4",
    "src/models/dsv41",
    "src/kernels",
    "src/common",
]

# Old family-named shared symbols that must not come back (issue #201 groups
# A-E). Each entry is a literal token; a hit is a regression.
FORBIDDEN = [
    # (A) speculative verify/verdict kernels
    "glm_spec_positions",
    "glm_spec_commit",
    "glm_spec_next_tokens",
    "glm_spec_draft_rows",
    "glm_spec_gather_feed",
    "glm_spec_chain_row",
    "glm_batch_rows",
    "glm_upload_i32",
    "glm_upload_i64",
    "glm_upload_words",
    "glm_publish_seq",
    "glm_publish_f32",
    "glm_stage_wait",
    "glm_device_store_u8x2",
    # (B) shared matrix / MoE / spec types
    "GlmQuantMatrix",
    "GlmFp4Matrix",
    "GlmPackedMatrix",
    "GlmMoeConfig",
    "GlmMoeWeights",
    "GlmMoeRouterRef",
    "GlmSpecSegment",
    "GlmSpecDrafts",
    # (C) routed-expert launch files
    "glm_moe_launch",
    # (D) cross-family helpers
    "minimax_compact_segments",
    "MimoKvPool",
    "MimoKvCache",
]

TOKEN = re.compile(r"\b(" + "|".join(re.escape(s) for s in FORBIDDEN) + r")\b")
SOURCE_EXT = (".cpp", ".cu", ".hpp", ".h", ".cuh")


def tracked_files(root: str, dirs: list[str]) -> list[str]:
    out = subprocess.run(
        ["git", "-C", root, "ls-files", "-z", "--", *dirs],
        check=True,
        capture_output=True,
    ).stdout
    return sorted(
        p for p in out.decode().split("\0") if p.endswith(SOURCE_EXT)
    )


def main() -> int:
    root = os.getcwd()
    dirs = SHARED_DIRS + NON_GLM_FAMILY_DIRS
    failures: list[str] = []
    for path in tracked_files(root, dirs):
        full = os.path.join(root, path)
        try:
            text = open(full, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            m = TOKEN.search(line)
            if m:
                failures.append(f"{path}:{n}: {m.group(1)} — {line.strip()}")
    if failures:
        print(
            "Shared code re-acquired a family name (issue #201). Move it back to "
            "a neutral name; the shared engine must not carry glm_/Glm* names:",
            file=sys.stderr,
        )
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    print(f"shared-names check: clean ({len(dirs)} directories)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())