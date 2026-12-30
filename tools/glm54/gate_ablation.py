"""Isolate loop gate GEMM shape with fixed BF16 inputs and first-cycle banks."""

from pathlib import Path

import torch
import torch.nn.functional as F
from compare import compare
from loop_suffix import mlp
from model import CFG, PREFIX, glm, layer, masks, read
from stream import batches, load


@torch.inference_mode()
def main():
    root = Path("audit")
    trace = root / "trace"
    samples = torch.load(root / "matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    ids = torch.cat([ids for _, ids in rows]).cuda()
    n = len(ids)
    ref = load(trace / "source/final.st")
    assert torch.equal(ref["ids"][:n], ids)
    base = ref["h"][:n]
    rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, size in batches(rows):
        x = base[:size][None]
        contexts[size] = (*masks(x), rotary(x, torch.arange(size, device="cuda")[None]))
    key = PREFIX + "norm.weight"
    top = read(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)

    def gate(h, c, pad):
        # Change only linear's row count, keeping normalization and sigmoid fixed.
        z = F.rms_norm(h, (6144,))
        if pad:
            z = F.pad(z, (0, 0, 0, 491520 - n))
        return F.linear(
            z,
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
        )[:n].sigmoid()

    start = load(trace / "teacher25.st")["y"][:n]
    delta = load(trace / "teacher53.st")["y"][:n] - start
    gates = [gate(start, 0, p) for p in (False, True)]
    print("first gate differences", int((gates[0] != gates[1]).sum()), flush=True)
    starts = [start + b * delta for b in gates]
    betas = [gate(h, 1, p) for h, p in zip(starts, (False, True))]
    states = [h.clone() for h in starts]
    for i in range(26, 78):
        block = layer(i)
        anchor = CFG.indexer_types[i] == "full"
        if anchor:
            if i < 54:
                idx = load(trace / "source" / f"index{i}.st")["ids"][:n].int()
                banks = [idx, idx]
            else:
                banks = [
                    torch.empty((n, 2048), device="cuda", dtype=torch.int32)
                    for _ in states
                ]
        if i < 54:
            kv = load(trace / "source" / f"kv{i}.st")["kv"][:n]
        for arm, h in enumerate(states):
            for sl, size in batches(rows):
                mask, window, pe = contexts[size]
                extra = {}
                if i < 54:
                    extra.update(
                        loop_prefix_key_values=kv[sl][None, None].split(
                            [512, 64], dim=-1
                        ),
                        loop_window_mask=window,
                    )
                if i < 54 or not anchor:
                    extra["prev_topk_indices"] = banks[arm][sl, : min(size, 2048)][None]
                a, _, indices, _ = block.self_attn(
                    block.input_layernorm(h[sl][None]),
                    position_embeddings=pe,
                    attention_mask=mask,
                    **extra,
                )
                h[sl].add_(a[0])
                if i >= 54 and anchor:
                    banks[arm][sl, : min(size, 2048)].copy_(indices[0])
            y = mlp(block, h)
            if i == 53:
                y = starts[arm] + betas[arm] * (y - starts[arm])
            states[arm] = y
        del block
        print(i, flush=True)
    assert torch.equal(norm(states[0]), base)
    print("exact control", flush=True)
    for role in ("observation", "assistant"):
        compare(
            rows,
            base,
            norm(states[1]),
            root / f"gate-only-{role}.json",
            [s[role] for s in samples],
        )


if __name__ == "__main__":
    main()
