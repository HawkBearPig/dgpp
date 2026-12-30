"""Frozen differentiable attention and router immediately after each loop blend."""

import torch
from model import CFG, PREFIX, glm, masks
from pack import native


def frozen(i):
    assert i in (26, 54) and CFG.indexer_types[i] == "full"
    with torch.device("meta"):
        block = glm.GlmLoopDecoderLayer(CFG, i)
    prefix = f"{PREFIX}layers.{i}."
    missing, extra = block.load_state_dict(
        {k.removeprefix(prefix): v for k, v in native(i).items()},
        assign=True,
        strict=False,
    )
    assert not extra and all(k.startswith("mlp.experts.") for k in missing)
    return block.eval().requires_grad_(False)


def context(rotary, x):
    n = len(x)
    return (*masks(x[None]), rotary(x[None], torch.arange(n, device=x.device)[None]))


def predict(block, h, ctx, bank):
    mask, window, pe = ctx
    kw = {}
    if bank:
        kv, idx = bank
        kw.update(
            loop_prefix_key_values=kv[None, None].split([512, 64], dim=-1),
            loop_window_mask=window,
            prev_topk_indices=idx[None, :, : min(len(h), 2048)].int(),
        )
    a = block.self_attn(
        block.input_layernorm(h[None]),
        position_embeddings=pe,
        attention_mask=mask,
        **kw,
    )[0][0]
    router = block.mlp.gate
    raw = router(block.post_attention_layernorm(h + a))[0]
    return a, raw.float().sigmoid() + router.e_score_correction_bias


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    for i in (26, 54):
        block = frozen(i)
        for n in (2048, 8495):
            x = torch.randn(
                n, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            bank = (
                (
                    torch.randn(n, 576, device=x.device, dtype=x.dtype),
                    torch.arange(2048, device=x.device).expand(n, -1),
                )
                if i == 26
                else None
            )
            a, r = predict(block, x, context(rotary, x), bank)
            (a.float().square().mean() + r.mean()).backward()
            assert (
                x.grad is not None
                and torch.isfinite(x.grad).all()
                and x.grad.abs().max() > 0
            )
            print(
                i,
                n,
                float(x.grad.abs().max()),
                torch.cuda.max_memory_allocated() / 2**30,
            )
