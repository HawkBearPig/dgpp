#!/usr/bin/env python3
"""Exercise the naming check against tracked source files in a small fixture."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(__file__).resolve().parents[2] / "scripts" / "shared_names_check.py"


class SharedNamesCheckTest(unittest.TestCase):
    def check_files(self, files):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            return subprocess.run([sys.executable, CHECK], cwd=root, capture_output=True, text=True)

    def test_old_symbols_in_shared_headers_and_new_families(self):
        files = {
            "src/engine/graph_engine.hpp": "glm_spec_positions_batched();\nglm_spec_chain_rows_batched();",
            "src/models/quant_matrix.hpp": "struct GlmQuantMatrix;\nstruct GlmFp4MatrixHost;",
            "src/loaders/weight_build.hpp": "GlmPackedMatrixHost weights;",
            "src/models/new_family/decode.cu": "GlmSpecSegments saved;\nGlmMoeLayer* moe;",
            "src/models/flint/forward.cpp": "QwenMoeLayer* shared;",
            "src/models/dflash2/drafter.cpp": "qsa_kv_append();",
            "src/kernels/glm_spec.hpp": "#pragma once",
            "CMakeLists.txt": "add_library(shared src/models/mimo/kv_pool.cpp)",
        }
        result = self.check_files(files)
        self.assertEqual(result.returncode, 1, result.stderr)
        for name in files:
            self.assertIn(name + ":", result.stderr)
        for symbol in ("glm_spec_chain_rows_batched", "GlmFp4MatrixHost", "GlmMoeLayer", "QwenMoeLayer"):
            self.assertIn(symbol, result.stderr)

    def test_neutral_and_family_specific_names(self):
        result = self.check_files({
            "src/models/glm/loader.cpp": "GlmLayerStream stream;\nMoeLayer* layer;",
            "src/engine/decode.cu": "spec_positions_batched();\npaged_kv_append();",
            "tests/cuda/glm_tp_test.cpp": "DGPP_TEST(glm_spec_accept_matches_reference_loopback) {}",
        })
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
