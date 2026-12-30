"""Hold the existing four-bit experts across CPU/GPU for short cached generation."""

import json
from pathlib import Path

import torch
from codec import LinearEXL3
from model import CFG, PREFIX, glm, read
from pack import digest


def matrix(raw, e, name):
    p = f"mlp.experts.{e}.{name}."
    kw = {k: raw[p + k] for k in ["suh", "svh", "trellis", "mul1"]}
    assert kw["trellis"].shape[-1] == 64
    return LinearEXL3(
        None, kw["suh"].numel(), kw["svh"].numel(), out_dtype=torch.half, **kw
    )


def expert(raw, e):
    return (matrix(raw, e, "gate_up"), matrix(raw, e, "down"))


def acquire(i):
    path = Path(f"baseline4/layer-{i:02}.safetensors")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n))
    data = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)[
        8 + n :
    ]
    # Keep all recurrent layers on the GPU. Offload only the packed codes.
    host = 3 <= i < 26 or 54 <= i < 58
    names = [k for k in meta if k.endswith(".trellis")]
    offset = min([meta[k]["data_offsets"][0] for k in names]) if host else len(data)
    gpu = data[:offset].cuda()
    cpu = data[offset:].clone() if host else None
    raw = {}
    for key, spec in meta.items():
        if key == "__metadata__":
            continue
        lo, hi = spec["data_offsets"]
        buf = cpu[lo - offset : hi - offset] if lo >= offset else gpu[lo:hi]
        dtype = {
            "I32": torch.int32,
            "I16": torch.int16,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
        }[spec["dtype"]]
        raw[key] = buf.view(dtype).view(spec["shape"])
    with torch.device("meta"):
        block = glm.GlmLoopDecoderLayer(CFG, i)
    pre = f"{PREFIX}layers.{i}."
    native = {k.removeprefix(pre): v for k, v in raw.items() if k.startswith(pre)}
    missing, extra = block.load_state_dict(native, assign=True, strict=False)
    assert not extra and all(k.startswith("mlp.experts.") for k in missing)
    block.self_attn.indexer = None  # below 2048, the full index set is always selected
    static = None if host or i < 3 else [expert(raw, e) for e in range(256)]
    return block.eval(), raw if host else None, static


@torch.inference_mode()
def main():
    assert (
        digest(Path("baseline4/SHA256SUMS"))
        == json.loads(Path("audit/context-comparison/inputs.json").read_text())[
            "pack_manifest"
        ]
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    keys = [
        PREFIX + "embed_tokens.weight",
        PREFIX + "norm.weight",
        "lm_head.weight",
    ] + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    top = read(keys)
    layers = []
    for i in [*range(3), *range(26, 54), *range(58, 78), *range(3, 26), *range(54, 58)]:
        layers.append((i, acquire(i)))
        print(
            "loaded",
            i,
            len(layers),
            round(torch.cuda.memory_allocated() / 2**30, 2),
            flush=True,
        )
    from live_decode import generate

    generate(dict(layers), top)


if __name__ == "__main__":
    main()
