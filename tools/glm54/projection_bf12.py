"""Host-only round-trip and size audit of dgpp BF12 on the original GLM pack."""

import ctypes as ct
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def library(src, tmp):
    def part(ext, first, last):
        text = (src / f"bf12_gemv.{ext}").read_text()
        start = text.index(first)
        return text[start : text.index(last, start)]

    code = (
        """#include <bits/stdc++.h>
#define __host__
#define __device__
"""
        + part("hpp", "namespace dgpp {", "// Packs w[n, k]")
        + part(
            "cuh", "namespace bf12_gemv {", "__host__ __device__ inline int tail_bytes"
        )
        + """
}
namespace {
using bf12_gemv::Tail;
using bf12_gemv::tail_of;
"""
        + part("cu", "struct Slot {", "bool bf12_gemv_accepts")
        + """
extern "C" int audit(const uint16_t* w,int n,int k,long long* sizes) {
  auto h=bf12_encode(w,n,k,4);
  if (!h.ok) return 1;
  std::vector<uint16_t> y(n*k);
  bf12_decode(h,n,k,y.data());
  if (memcmp(w,y.data(),2*n*k)) return -1;
  sizes[0]=h.packed.size()+4*(h.rows.size()+h.esc.size())+2*h.raw.size();
  sizes[1]=h.escapes;
  sizes[2]=h.raw_rows;
  return 0;
}
}
"""
    )
    out = tmp / "host.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-shared",
            "-pthread",
            "-x",
            "c++",
            "-",
            "-o",
            str(out),
        ],
        input=code.encode(),
        check=True,
    )
    return ct.CDLL(str(out))


def run(lib):
    import torch
    from safetensors import safe_open

    totals = {}
    for i in range(78):
        with safe_open(f"baseline4/layer-{i:02}.safetensors", framework="pt") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open exposes keys()
                router = key.endswith("mlp.gate.weight")
                if not (
                    router
                    or ".indexer." in key
                    and key.endswith(".weight")
                    and "k_norm" not in key
                ):
                    continue
                t = f.get_tensor(key)
                assert t.dtype == torch.bfloat16 and t.is_contiguous()
                for mode in ["router"] if router else ["index", "split_index"]:
                    ranks = (
                        t.chunk(4) if mode == "split_index" and ".wq_b." in key else [t]
                    )
                    for rank, x in enumerate(ranks):
                        stats = (ct.c_longlong * 3)()
                        rc = lib.audit(ct.c_void_p(x.data_ptr()), *x.shape, stats)
                        assert rc == 0, (key, rc)
                        for j in [rank] if len(ranks) == 4 else range(4):
                            a = totals.setdefault(f"{mode}-{j}", Counter())
                            visits = 1 + int(router and 26 <= i < 54)
                            a.update(
                                matrices=1,
                                raw=x.nbytes * visits,
                                packed=stats[0] * visits,
                                escapes=stats[1],
                                raw_rows=stats[2],
                                resident_saving=x.nbytes - stats[0],
                            )
    assert totals["router-0"]["matrices"] == 75 and totals["index-0"]["matrices"] == 63
    print(json.dumps(totals))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        run(library(Path(__file__).resolve().parents[2] / "src/kernels", Path(d)))
