"""Cached short-context greedy probe with the original four-bit weights."""

import json
import time
from pathlib import Path

import torch
from live_tasks import check, tasks
from live_weights import expert
from loop_math import blend, gate
from model import CFG, PREFIX, glm, routes
from transformers import AutoTokenizer

ROOT = Path("audit/live")
EOS = {154820, 154827, 154829}


class Cache:
    def __init__(self):
        self.data = {}

    def update(self, k, r, i, **kwargs):
        if i in self.data:
            a, b = self.data[i]
            k, r = torch.cat([a, k], 2), torch.cat([b, r], 2)
        self.data[i] = (k, r)
        return k, r


def project(op, x):
    # Direct EXL3 for small batches. Use reconstruction for long prefills.
    return op.forward(x.half().contiguous(), {}).bfloat16()


def moe(block, raw, static, h):
    mlp = block.mlp
    x = block.post_attention_layernorm(h)
    if raw is None and static is None:
        return h + mlp(x)
    _, wt, ix = mlp.gate(x)
    pairs = routes(ix, wt)
    routed = torch.zeros_like(x)
    for e, (idx, w) in enumerate(pairs):
        if not idx.numel():
            continue
        if raw is not None:
            prefix = f"mlp.experts.{e}."
            state = {
                prefix + part + "." + k: raw[prefix + part + "." + k].to(
                    "cuda", non_blocking=True
                )
                for part in ("gate_up", "down")
                for k in ("trellis", "mul1", "suh", "svh")
            }
            up, down = expert(state, e)
        else:
            up, down = static[e]
        g, u = project(up, x[idx]).chunk(2, -1)
        z = torch.nn.functional.silu(g) * u
        out = project(down, z)
        routed.index_add_(0, idx, (out * w[:, None]).to(x.dtype))
    return h + (routed + mlp.shared_experts(x))


def forward(layers, top, cache, ids, pads, rot):
    batch, n = ids.shape
    past = cache.data[0][0].shape[2] if cache.data else 0
    end = past + n
    assert end < 2048
    x = top[PREFIX + "embed_tokens.weight"][ids]
    qpos = torch.arange(past, end, device="cuda")
    pe = rot(x, (qpos[None] - pads[:, None]).clamp_min(0))
    keys = torch.arange(end, device="cuda")
    delta = qpos[:, None] - keys[None, :]
    bad = (delta[None] < 0) | (keys[None, None, :] < pads[:, None, None])

    def mask(deny):
        return x.new_zeros((batch, 1, n, end)).masked_fill_(
            deny[:, None], torch.finfo(x.dtype).min
        )

    m = mask(bad)
    window = mask(bad | (delta[None] >= CFG.loop_swa_window))
    indices = keys[None, None, :].expand(batch, n, -1)
    h = x.view(-1, 6144)
    for step, i in enumerate([*range(54), *range(26, 78)]):
        block, raw, static = layers[i]
        second = 54 <= step < 82
        if i == 26:
            origin = h
            p = f"loop_region_gate_1_{int(second)}."
            beta = gate(h, top[p + "weight"], top[p + "bias"], "native")
        a = block.self_attn(
            block.input_layernorm(h.view(batch, n, -1)),
            position_embeddings=pe,
            attention_mask=m,
            cache=cache,
            loop_cache_idx=step,
            prev_topk_indices=indices,
            loop_prefix_key_values=cache.data[i] if second else None,
            loop_window_mask=window,
        )[0]
        h = moe(block, raw, static, h + a.view_as(h))
        if i == 53:
            h = blend(origin, h, beta, "native")
    h = h.view(batch, n, -1)[:, -1].contiguous()
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    norm.weight = torch.nn.Parameter(top[PREFIX + "norm.weight"], requires_grad=False)
    return norm(h)


def generate(layers, top):
    tok = AutoTokenizer.from_pretrained("bf16", local_files_only=True)
    names = []
    prompts = []
    for name, question, _ in tasks():
        ms = [{"role": "user", "content": question}]
        ids = tok.apply_chat_template(ms, add_generation_prompt=True, return_dict=False)
        assert ids[-2:] == [154828, 154841]
        prompts.append(ids + [154842])
        names.append(name)
    old = torch.load("audit/xytest/text.pt", weights_only=True)
    for j in range(0, 40, 5):
        ids = old[j][1].tolist()
        names.append(f"chat{j}")
        prompts.append(ids[: ids.index(154842) + 1])
    # Repeat the same natural prompts with sampling to measure path-selection bias.
    n_greedy = len(prompts)
    prompts.extend(prompts[-8:])
    names.extend(["sample" + k[4:] for k in names[-8:]])
    rng = torch.Generator(device="cuda").manual_seed(54)
    size = max(map(len, prompts))
    pads = torch.tensor([size - len(p) for p in prompts], device="cuda")
    ids = torch.tensor([[154820] * (size - len(p)) + p for p in prompts], device="cuda")
    cache = Cache()
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    answers = [[] for _ in names]
    states = []
    print("batch", size, len(names), flush=True)
    for step in range(256):
        t = time.monotonic()
        h = forward(layers, top, cache, ids, pads, rot)
        logits = h @ top["lm_head.weight"].T
        assert torch.isfinite(logits).all()
        ids = logits.argmax(-1, keepdim=True)
        probs, order = logits[n_greedy:].float().softmax(-1).sort(descending=True)
        probs.masked_fill_(probs.cumsum(-1) - probs >= 0.95, 0.0)
        ids[n_greedy:] = order.gather(1, torch.multinomial(probs, 1, generator=rng))
        states.append(h.cpu())
        for a, k in zip(answers, ids.flatten().tolist(), strict=True):
            if not a or a[-1] not in EOS:
                a.append(k)
        done = sum(a[-1] in EOS for a in answers)
        if step % 8 == 0 or step == 255 or done == len(names):
            print(
                "step",
                step,
                round(time.monotonic() - t, 2),
                done,
                torch.cuda.max_memory_allocated() / 2**30,
                flush=True,
            )
            temp = ROOT / "partial.pt"
            torch.save((names, prompts, answers, torch.stack(states)), temp)
            temp.replace(ROOT / "generation.pt")
        if done == len(names):
            break
    result = {}
    for i, (name, a) in enumerate(zip(names, answers, strict=True)):
        text = tok.decode(a, skip_special_tokens=True)
        result[name] = {
            "tokens": len(a),
            "ended": a[-1] in EOS,
            "thinking": any(t in (154841, 154842) for t in a),
            "correct": check(name, text) if i < len(tasks()) else None,
            "text": text,
        }
    (ROOT / "answers.json").write_text(json.dumps(result, indent=2))
    print("complete", flush=True)
