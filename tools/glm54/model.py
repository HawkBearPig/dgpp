"""Stream the GLM-5.4 text backbone in physical layer order on one GPU."""

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.glm_loop import modeling_glm_loop as glm

ROOT = Path("bf16")
PREFIX = "model.language_model."
DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
INDEX = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
CFG = glm.GlmLoopTextConfig.from_pretrained(ROOT)
CFG._attn_implementation = "sdpa"
assert (
    CFG.loop_prelude_layers,
    CFG.loop_layers,
    CFG.loop_cycles,
    CFG.loop_coda_layers,
) == (26, 28, 2, 24)


def read(keys):
    files = defaultdict(list)
    for k in keys:
        files[INDEX[k]].append(k)
    tensors = {}
    for name, group in sorted(files.items()):
        for retry in range(240):
            if (ROOT / name).exists():
                break
            if not retry:
                print("waiting for", name, flush=True)
            time.sleep(15)
        with safe_open(ROOT / name, framework="pt", device="cpu") as f:
            for k in group:
                tensors[k] = f.get_tensor(k).to(DEVICE)
    return tensors


def layer(i, packed=None):
    prefix = f"{PREFIX}layers.{i}."
    with torch.device("meta"):
        block = glm.GlmLoopDecoderLayer(CFG, i)
    if packed is None:
        state = read(k for k in INDEX if k.startswith(prefix))
    else:
        state = packed(i)
    state = {k.removeprefix(prefix): v for k, v in state.items()}
    if i >= 3:
        base = "mlp.experts."
        for name, parts in [("gate_up", ("gate", "up")), ("down", ("down",))]:
            state[base + name + "_proj"] = torch.stack(
                [
                    state.pop(f"{base}{e}.{p}_proj.weight")
                    for e in range(256)
                    for p in parts
                ]
            ).view(256, -1, 6144 if name == "gate_up" else 2048)
    block.load_state_dict(state, strict=True, assign=True)
    return block.eval()


def masks(x):
    n = x.shape[1]
    pos = torch.arange(n, device=DEVICE)
    delta = pos[:, None] - pos[None, :]

    def make(mask):
        return x.new_zeros((1, 1, n, n)).masked_fill_(mask, torch.finfo(x.dtype).min)

    return make(delta < 0), make((delta < 0) | (delta >= CFG.loop_swa_window))


def routes(ids, weights):
    order = ids.flatten().argsort(stable=True)
    sizes = torch.bincount(ids.flatten(), minlength=256).tolist()
    return list(zip((order // 8).split(sizes), weights.flatten()[order].split(sizes)))


def feed(block, h, x, pairs):
    mlp = block.mlp
    if pairs is None:
        return h + mlp(x)
    routed = torch.zeros_like(x)
    ex = mlp.experts
    for i, (idx, w) in enumerate(pairs):
        if idx.numel():
            gate, up = (x[idx] @ ex.gate_up_proj[i].T).chunk(2, dim=-1)
            out = (torch.nn.functional.silu(gate) * up) @ ex.down_proj[i].T
            routed.index_add_(0, idx, (out * w[:, None]).to(x.dtype))
    return h + (routed + mlp.shared_experts(x))


@torch.inference_mode()
def smoke():
    rotary = glm.GlmLoopRotaryEmbedding(CFG).to(DEVICE)
    h = read([PREFIX + "embed_tokens.weight"])[PREFIX + "embed_tokens.weight"][
        :256
    ].reshape(1, 256, -1)
    pe = rotary(h, torch.arange(256, device=DEVICE)[None])
    mask, _window = masks(h)
    prev = None
    for i in range(4):
        block = layer(i)
        kwargs = {
            "position_embeddings": pe,
            "attention_mask": mask,
            "prev_topk_indices": prev,
        }
        ref, top, _kv = block(h, **kwargs)
        a, _, prev, _ = block.self_attn(block.input_layernorm(h), **kwargs)
        residual = (h + a).flatten(0, 1)
        x = block.post_attention_layernorm(residual)
        pairs = None
        if i >= 3:
            _, w, idx = block.mlp.gate(x)
            pairs = routes(idx, w)
        actual = feed(block, residual, x, pairs).view_as(h)
        print(i, (ref - actual).abs().max().item(), torch.equal(prev, top), flush=True)
        assert torch.equal(ref, actual) and torch.equal(prev, top)
        h = ref


if __name__ == "__main__":
    smoke()
