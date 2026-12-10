#!/usr/bin/env python3
"""Find obsolete family names for shared code in tracked C++ and CUDA sources."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys


SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}
# Keep identifier boundaries so family-specific APIs and test names stay valid.
OBSOLETE = re.compile(
    r"\b(?:"
    r"glm_spec_(?:positions(?:_batched|_spans)?|commit|(?:verify_)?next_tokens(?:_batched)?"
    r"|draft_rows(?:_batched)?|gather_feed(?:_spans)?|chain_row(?:_window)?|chain_rows_batched)"
    r"|glm_(?:batch_rows|upload_(?:i32|i64|words)|publish_(?:seq|f32)|stage_wait|device_store_u8x2)"
    r"|Glm(?:QuantMatrix|Fp4Matrix|PackedMatrix)(?:Host)?"
    r"|QwenMoe(?:Layer|Weights)|models/qwen/moe_layer\.(?:hpp|cpp)"
    r"|GlmMoe(?:Config|Weights|RouterRef|Layer)|GlmSpec(?:Segments?|Drafts)"
    r"|MimoKv(?:Pool(?:Shape)?|Cache)|minimax_compact_segments|qsa_kv_append(?:_fp8)?"
    r"|dgpp_models_mimo_kv|(?:glm_spec\.(?:hpp|cu)|glm_moe\.cu|glm_moe_launch\.hpp)"
    r"|models/(?:mimo/kv_pool\.(?:hpp|cpp)|glm/(?:moe\.hpp|moe_layer\.(?:hpp|cpp)))"
    r")\b"
)


def main() -> int:
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src", "apps", "benchmarks", "tests", "CMakeLists.txt"]
    )
    failures = []
    for name in os.fsdecode(paths).split("\0"):
        path = Path(name)
        if path.suffix not in SOURCE_SUFFIXES and name != "CMakeLists.txt":
            continue
        if OBSOLETE.search(name):
            failures.append(f"{name}: obsolete shared source path")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = OBSOLETE.search(line)
            if match:
                failures.append(f"{name}:{number}: {match[0]}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("Shared code naming check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
