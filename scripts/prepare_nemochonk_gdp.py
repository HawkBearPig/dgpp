"""Compile the optional GB10 Flash TP4 GDP prefill kernels into a build header.

Only the two fixed-shape kernels from FlashInfer experimental b12x are
compiled. Keep the compiler, Python adapter and source checkout off the
serving path. The driver launch ABI in prefill.cpp is specific to this
revision and CuTe DSL 4.9.1.
"""

import argparse
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.request

REVISION = "2aedcc95d37a518792762a38cb3b4ab0b090b892"
ROOT = "flashinfer/experimental/b12x"
URL = f"https://raw.githubusercontent.com/local-inference-lab/flashinfer/{REVISION}"
# FlashInfer, Apache-2.0. Verify both local and downloaded inputs before import.
FILES = {
    "sequence/gdp_prefill/_tuning.py": "4d60c2ecad8be0c24187cbff1e5000b3bda4fbecabb546025ec670ff2b8faeab",
    "sequence/gdp_prefill/_cute_kernels.py": "fd2fec7ab050ad25e479555bff7e81c77c3e25a9210a3d49647a642cb9c981f3",
    "_lib/intrinsics/atomics.py": "fb6c071dbfe2bf7941ca483519cef64f6a6b853c3a9a82c9619f7ccb704fa66e",
    "_lib/intrinsics/math.py": "0f2d79da98a98a3d2d77429ada97b7ccdf98ff138fc6e0b06f0a13efb0cb1cdf",
    "_lib/intrinsics/memory.py": "fc6190ad699d4252c5c79616a6c7231259008178e7dc29cfd7c3128aeca5a1bb",
    "_lib/intrinsics/mma.py": "ccad808705cac4982b13f550af9273d7067b950236581a37ccee876c90a88d2f",
    "_lib/intrinsics/packed.py": "61dc442bb01961c46ba161e10a9f28bdf9fc90c7a50a7202e1588ea177cb1392",
    "_lib/intrinsics/reduction.py": "c5d17fa5f77320fe0574f056852c0424ed5749b7e4895cabcffc4acf5eb295e4",
}


def extract(source):
    """Isolate the launchers from the torch adapter, cache and unrelated kernels."""
    files = {}
    for name, digest in FILES.items():
        if source:
            data = (source / ROOT / name).read_bytes()
        else:
            with urllib.request.urlopen(f"{URL}/{ROOT}/{name}", timeout=45) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} does not match {REVISION}")
        files[Path(name).name] = data.decode().replace("from b12x._lib.intrinsics.", "from intr.")

    Path("intr").mkdir()
    Path("intr/__init__.py").touch()
    tuning = files.pop("_tuning.py")
    geometry = tuning[tuning.index("BACKEND ="):tuning.index("def recurrence_shared_bytes")]
    Path("geometry.py").write_text("from dataclasses import dataclass\n" + geometry)
    code = files.pop("_cute_kernels.py")
    code = code[:code.index("class _CommitConvStateKernel:")]
    code = code.replace("import torch", "").replace("from ._tuning import (", "from geometry import (")
    code = "\n".join(line for line in code.splitlines()
                     if not line.startswith(("from b12x.", "register_program_cache(")))
    code = code[:code.index("def _numeric_type")] + code[code.index("def _tri_block_id"):]
    Path("gdp_kernels.py").write_text(code + "\n")
    for name, text in files.items():
        (Path("intr") / name).write_text(text)


def kernels():
    if version("nvidia-cutlass-dsl") != "4.9.1":
        raise ValueError("The b12x kernel launch ABI requires nvidia-cutlass-dsl 4.9.1")
    import gdp_kernels as k
    from gdp_kernels import BFloat16, Float32, Int32, Int64, Uint8, cuda, cute, cutlass

    def ptr(dtype):
        return cute.runtime.make_ptr(dtype, 16, cutlass.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    def compile_one(name, kernel, types, scalars):
        result = cute.compile(kernel, *map(ptr, types), *scalars, cuda.CUstream(0),
                              options="--keep-cubin --keep-ptx --gpu-arch=sm_121a")
        ptx = result.artifacts.PTX
        entries = re.findall(r"\.entry (\w+)\s*\((.*?)\)", ptx.decode() if isinstance(ptx, bytes) else ptx, re.S)
        if len(entries) != 1:
            raise ValueError(f"unexpected {name} entry points")
        symbol, params = entries[0]
        # The host driver launcher omits arguments optimized out by CuTe.
        expected = (["u64"] * 15 + ["f32", "f32", "u32", "f32", "u32"] if name == "prepare"
                    else ["u64"] * 19 + ["u32", "u32"])
        if re.findall(r"\.param\s+\.(\w+)", params) != expected:
            raise ValueError(f"unexpected {name} launch ABI")
        data = result.artifacts.CUBIN
        lines = [",".join(map(str, data[i:i+32])) for i in range(0, len(data), 32)]
        return (f'constexpr char {name}_name[] = "{symbol}";\n'
                f'alignas(16) constexpr unsigned char {name}[] = {{\n' + ",\n".join(lines) + "\n};\n")

    opts = dict(heads=10, num_householder=3, tiles_capacity=1024, window_tiles=32)
    prepare = k._PrepareKernel(**opts, qk_l2norm=True, fused_gate=True)
    recurrence = k._RecurrenceKernel(**opts, rows=1, v_split=16, stages=3,
                                     checkpoint_export=True, null_state_index=None)
    conv = [BFloat16] * 3 + [Int32, Uint8]
    yield compile_one("prepare", prepare, [BFloat16] * 6 + [Int32] * 3 + [BFloat16, Float32] + conv,
                      [Int64(1)]*8 + [Float32(1.), Float32(1e-6), Int32(1), Float32(-20.), Int32(0)])
    yield compile_one("recurrence", recurrence, [BFloat16] + [Int32] * 9 + [cutlass.Int8, Float32, BFloat16] + conv,
                      [Int64(1)]*10 + [Int32(0), Int32(1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", type=Path, help="root of the pinned FlashInfer checkout")
    src.add_argument("--download", action="store_true", help="fetch the pinned files from GitHub")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve() if args.source else None
    out = args.output.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        original = Path.cwd()
        os.chdir(tmp)
        sys.path.insert(0, tmp)
        try:
            extract(source)
            body = "".join(kernels())
        finally:
            sys.path.pop(0)
            os.chdir(original)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(f"// Generated from {URL} (Apache-2.0) for SM121a.\n"
                   "namespace dgpp::nemo::wy {\n" + body + "}\n")


if __name__ == "__main__":
    main()
