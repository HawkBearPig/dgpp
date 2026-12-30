"""Portable per-expert safetensors for the GLM pilot. Gate precedes up."""

from pathlib import Path

import torch
from exllamav3.modules.quant.exl3 import LinearEXL3
from model import DEVICE, DTYPE
from safetensors.torch import load_file, save_file


def decode(state, prefix, k, n):
    names = {
        name.removeprefix(prefix): value
        for name, value in state.items()
        if name.startswith(prefix)
    }
    assert set(names) == {"suh", "svh", "trellis", "mul1"}
    assert names["suh"].numel() == k and names["svh"].numel() == n
    layer = LinearEXL3(None, k, n, out_dtype=torch.half, **names)
    return layer.get_weight_tensor().to(DTYPE)


def unpack(path):
    state = load_file(path, device=str(DEVICE))
    assert len(state) == 8
    return decode(state, "gate_up.", 6144, 4096), decode(state, "down.", 2048, 6144)


def write_checked(path, bits, states, expected):
    payload = {
        prefix + name: value.contiguous()
        for prefix, state in zip(("gate_up.", "down."), states, strict=True)
        for name, value in state.items()
    }
    assert (
        sum(t.nbytes for t in payload.values()) == bits * 3 * 6144 * 2048 // 8 + 36872
    )
    tmp = path.with_suffix(".part")
    save_file(payload, tmp, metadata={"format": "glm54-exl3-pilot", "bits": str(bits)})
    for a, b in zip(unpack(tmp), expected, strict=True):
        if not torch.equal(a, b):
            raise RuntimeError(f"EXL3 replay mismatch at {path}")
    tmp.replace(path)


if __name__ == "__main__":
    from capture import rows
    from fit import ExpertFit
    from model import layer
    from stream import load

    with torch.inference_mode():
        inputs = load(Path("sensitivity/step3.st"))["x"]
        n = sum(len(t) for _, t in rows()[0])
        fit = ExpertFit(layer(3).mlp, inputs[:n], 3)
        for bits in (3, 4, 5):
            up, a = fit.up([207, 75], bits)
            down, b = fit.down([207, 75], up, bits)
            print(bits, {k: list(v.shape) for k, v in a[0].items()}, flush=True)
            for j in range(2):
                path = Path(f"sensitivity/check-{bits}-{j}.safetensors")
                write_checked(path, bits, (a[j], b[j]), (up[j], down[j]))
                print("round trip", bits, j, path.stat().st_size, flush=True)
