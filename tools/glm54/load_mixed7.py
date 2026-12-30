"""Single-GPU text reference reader for the GLM-5.4 EXL3 releases."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from projection_codec import decode_planes
from safetensors import safe_open
from safetensors.torch import load_file

PREFIX = "model.language_model."


def config(folder):
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopTextConfig

    spec = json.loads((Path(folder) / "config.json").read_text())
    recipe = json.loads((Path(folder) / "recipe.json").read_text())
    if (
        recipe["format"] != "glm54-exl3-rotated7-v1"
        or recipe["rotation"] != "signed-H128-seed54-except-head"
    ):
        raise ValueError("Expected GLM-5.4 mixed seven v2")
    spec["text_config"]["num_nextn_predict_layers"] = 0
    cfg = GlmLoopTextConfig.from_dict(spec["text_config"])
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    return cfg, recipe["widths"]


def unpack(f, key, width, k, n, device):
    from exllamav3.modules.quant.exl3 import LinearEXL3

    state = {
        tag: f.get_tensor(key + "." + tag).to(device)
        for tag in ("trellis", "suh", "svh", "mul1")
    }
    for tag, dtype, shape in (
        ("trellis", torch.int16, (k // 16, n // 16, 16 * width)),
        ("suh", torch.float16, (k,)),
        ("svh", torch.float16, (n,)),
        ("mul1", torch.int32, ()),
    ):
        t = state[tag]
        if t.dtype != dtype or tuple(t.shape) != shape:
            raise ValueError(f"Invalid {key}.{tag}")
    return (
        LinearEXL3(None, k, n, out_dtype=torch.float16, **state)
        .get_weight_tensor()
        .bfloat16()
    )


def load_layer(folder, index, cfg, widths, device="cuda:0"):
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopDecoderLayer

    if not 0 <= index < 78:
        raise IndexError(index)
    prefix = f"{PREFIX}layers.{index}."
    with torch.device("meta"):
        block = GlmLoopDecoderLayer(cfg, index)
    folder = Path(folder)
    raw = load_file(folder / f"projection-{index:02}.safetensors", device=str(device))
    native = {}
    for k, t in raw.items():
        if not k.startswith(prefix):
            raise ValueError(k)
        key = k.removeprefix(prefix)
        if k.endswith(".planes"):
            name = k.removesuffix(".planes")
            native[name.removeprefix(prefix)] = decode_planes(
                t, raw[name + ".scale"], True
            )
        elif not k.endswith(".scale"):
            native[key] = t
    if index >= 3:
        with safe_open(
            folder / f"layer-{index:02}.safetensors", framework="pt", device=str(device)
        ) as f:
            gu = torch.empty((256, 4096, 6144), device=device, dtype=torch.bfloat16)
            down = torch.empty((256, 6144, 2048), device=device, dtype=torch.bfloat16)
            for e, (a, b) in enumerate(widths[str(index)]):
                key = f"mlp.experts.{e}."
                gu[e].copy_(unpack(f, key + "gate_up", a, 6144, 4096, device).T)
                down[e].copy_(unpack(f, key + "down", b, 2048, 6144, device).T)
            if len(widths[str(index)]) != 256:
                raise ValueError("Expected 256 expert width pairs")
            native["mlp.experts.gate_up_proj"] = gu
            native["mlp.experts.down_proj"] = down
    block.load_state_dict(native, strict=True, assign=True)
    return block.eval()


@torch.inference_mode()
def logits(folder, ids, device="cuda:0", progress=False):
    """Score one unpadded sequence. Return FP32 last-position logits."""
    from transformers.models.glm_loop.modeling_glm_loop import (
        GlmLoopRMSNorm,
        GlmLoopRotaryEmbedding,
    )

    folder = Path(folder)
    cfg, widths = config(folder)
    n = len(ids)
    if not 1 <= n <= 8192:
        raise ValueError("This reference example accepts 1 to 8192 tokens")
    with safe_open(folder / "top.safetensors", framework="pt", device="cpu") as f:
        x = f.get_tensor(PREFIX + "embed_tokens.weight")[ids].unsqueeze(0).to(device)
        gates = [
            tuple(
                f.get_tensor(f"loop_region_gate_1_{c}.{suffix}").to(device)
                for suffix in ("weight", "bias")
            )
            for c in range(2)
        ]
        norm = GlmLoopRMSNorm(6144, cfg.rms_norm_eps)
        norm.weight = torch.nn.Parameter(
            f.get_tensor(PREFIX + "norm.weight").to(device), requires_grad=False
        )
        head = decode_planes(
            f.get_tensor("lm_head.weight.planes").to(device),
            f.get_tensor("lm_head.weight.scale").to(device),
            False,
        )
    positions = torch.arange(n, device=device)
    pe = GlmLoopRotaryEmbedding(cfg).to(device)(x, positions[None])
    diff = positions[:, None] - positions[None, :]

    def mask(blocked):
        return x.new_zeros(1, 1, n, n).masked_fill_(blocked, torch.finfo(x.dtype).min)

    causal = mask(diff < 0)
    window = mask((diff < 0) | (diff >= cfg.loop_swa_window))
    prev = None
    banks = {}
    for step, i in enumerate([*range(54), *range(26, 78)]):
        if progress:
            print(f"{step + 1}/106, physical layer {i}", flush=True)
        second = 54 <= step < 82
        if i == 26:
            start = x
            beta = F.linear(F.rms_norm(x, (6144,)), *gates[int(second)]).sigmoid()
        block = load_layer(folder, i, cfg, widths, device)
        extra = {}
        if second:
            prev, kv = banks.pop(i)
            extra.update(loop_prefix_key_values=kv, loop_window_mask=window)
        x, prev, kv = block(
            x,
            position_embeddings=pe,
            attention_mask=causal,
            prev_topk_indices=prev,
            **extra,
        )
        if 26 <= step < 54:
            banks[i] = prev, kv
        if i == 53:
            x = start + beta * (x - start)
        del block
    return F.linear(norm(x[0, -1:]), head)[0].float()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("ids", type=int, nargs="+")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    values, indices = logits(args.folder, args.ids, progress=True).topk(5)
    for token, value in zip(indices.tolist(), values.tolist(), strict=True):
        print(token, value)
