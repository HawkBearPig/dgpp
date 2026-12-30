"""Identify the first arithmetic differences between stacked and isolated inputs."""

from pathlib import Path

import torch
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import Pack
from stream import load


def check(key, x, y):
    d = (x != y).reshape(len(x), -1).any(1)
    if d.any():
        print(
            key,
            int(d.sum()),
            int(d.nonzero()[0]),
            (x.float() - y.float()).abs().max().item(),
            flush=True,
        )


@torch.inference_mode()
def main():
    samples = torch.load("audit/matched.pt", weights_only=True)
    n = sum(len(s["ids"]) for s in samples)
    ids = load(Path("audit/broad/source/final.st"))["ids"]
    k = PREFIX + "embed_tokens.weight"
    base = read([k])[k][ids]
    x = base[n : n + 8192][None]
    rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    pe = rotary(x, torch.arange(8192, device="cuda")[None])
    mask, _ = masks(x)
    prev = None
    for i in range(4):
        block = layer(i, Pack(Path("baseline4")))
        a, _, prev, _ = block.self_attn(
            block.input_layernorm(x),
            position_embeddings=pe,
            attention_mask=mask,
            prev_topk_indices=prev,
        )
        row = (x + a)[0]
        # Shift a repeated row across the original batch offset modulo the
        # 32,768-token chunk width, holding input values and length fixed.
        offset = n % 32768
        test = base[:32768].clone()
        test[:8192] = row
        test[offset : offset + 8192] = row

        def check_row(name, v, i=i, offset=offset):
            check((i, name), v[:8192], v[offset : offset + 8192])

        z = block.post_attention_layernorm(test)
        check_row("norm", z)
        if i < 3:
            m = block.mlp
            gate = m.gate_proj(z)
            check_row("gate", gate)
            up = m.up_proj(z)
            check_row("up", up)
            hidden = m.act_fn(gate) * up
            check_row("hidden", hidden)
            check_row("down", m.down_proj(hidden))
            v = feed(block, test, z, None)
        else:
            logits, w, idx = block.mlp.gate(z)
            check_row("logits", logits)
            check_row("router", idx)
            check_row("weights", w)
            v = feed(block, test, z, routes(idx, w))
        check_row("output", v)
        x = v[:8192].clone()[None]
        print("done", i, flush=True)
        del block
    h = load(Path("audit/broad/gold69.st"))["y"]
    gate = layer(70, Pack(Path("baseline4")))
    x = gate.post_attention_layernorm(h)
    del h
    l, w, idx = gate.mlp.gate(x)
    for m in [n, 0]:
        j = x[m : m + 8192].clone()
        r, weights, chosen = gate.mlp.gate(j)
        check(("router_logits", m), l[m : m + 8192], r)
        check(("router_weights", m), w[m : m + 8192], weights)
        check(("router_ids", m), idx[m : m + 8192], chosen)
        a = feed(gate, x[m : m + 8192], j, routes(chosen, weights))
        b = feed(gate, x, x, routes(idx, w))[m : m + 8192]
        check(("expert_output", m), b, a)
    print("done router")


if __name__ == "__main__":
    main()
