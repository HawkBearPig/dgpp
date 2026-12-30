"""Measure arithmetic sensitivity to GEMM shape on identical states within each visit."""

import json
from pathlib import Path

import torch
from loop_math import blend, gate
from safetensors import safe_open


@torch.inference_mode()
def main(visit):
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path("audit")

    def state(step):
        with safe_open(root / "trace" / f"teacher{step}.st", framework="pt") as f:
            return f.get_tensor("y").cuda()

    x, y = state(25), state(53)
    with safe_open("baseline4/top.safetensors", framework="pt") as f:
        w, b = (
            f.get_tensor("loop_region_gate_1_0." + k).cuda() for k in ("weight", "bias")
        )
        if visit == 2:
            # Recover the exact BF16 input to visit two before varying arithmetic.
            x = blend(x, y, gate(x, w, b, "native"), "native")
            y = state(81)
            w, b = (
                f.get_tensor("loop_region_gate_1_1." + k).cuda()
                for k in ("weight", "bias")
            )
    results = {}
    for mode in ("native", "fp32", "fp32-reduce", "fp32-row"):
        base = gate(x, w, b, mode)
        if mode == "fp32-row":
            oracle = gate(x, w, b, "fp32")
            torch.testing.assert_close(base, oracle, atol=2e-6, rtol=0)
            print("max difference vs FP32 torch", float((base - oracle).abs().max()))
        expected = blend(x, y, base, mode)
        results[mode] = {}
        for size in (1, 8, 2048, 32768, 491520):
            if size >= len(x):
                padded = torch.nn.functional.pad(x, (0, 0, 0, size - len(x)))
                beta = gate(padded, w, b, mode)[: len(x)]
                del padded
            else:
                z = x[:2048] if size <= 8 else x
                beta = torch.cat([gate(a, w, b, mode) for a in z.split(size)])
            n = len(beta)
            actual = blend(x[:n], y[:n], beta, mode)
            delta = (base[:n].float() - beta.float()).abs()
            r = {
                "rows": n,
                "gate_changed": int((delta > 0).sum()),
                "max_gate_delta": float(delta.max()),
                "blend_changed": int((expected[:n] != actual).any(1).sum()),
                "components_changed": int((expected[:n] != actual).sum()),
            }
            if mode == "fp32-row":
                assert r["gate_changed"] == r["components_changed"] == 0
            results[mode][size] = r
            print(mode, size, r, flush=True)
    (root / f"gate-stability-{visit}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(1)
    main(2)
