#!/usr/bin/env python3
"""Compare the Ling fixture to a full-sequence NumPy forward from the stored tensors.

Implements BailingMoeV3VL at Xylolabs revision 9a343b5. The decode check recomputes
the entire extended sequence, independent of the native recurrent state and KV cache.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

# Tiny per-expert products are faster without a thread pool per call.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from dsv41_reference_dump import E2M1_TABLE, bf16, e4m3_decode
from glm_reference_dump import read_safetensors_index
from mimo_reference_dump import load_np, sigmoid


def norm(x, weight, eps=1e-6):
    return weight * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def softmax(x, axis=-1):
    p = np.exp(x - x.max(axis=axis, keepdims=True))
    return p / p.sum(axis=axis, keepdims=True)


def kda(x, w, cfg):
    n, heads, d = len(x), cfg["num_attention_heads"], cfg["head_dim"]

    def conv(name):
        weights = w(name + "_conv1d.weight")[:, 0, :]
        projected = bf16(x @ w(name + "_proj.weight").T)
        padded = np.pad(projected, ((weights.shape[1] - 1, 0), (0, 0)))
        y = sum(padded[i:i+n] * tap for i, tap in enumerate(weights.T))
        return bf16(y * sigmoid(y)).reshape(n, heads, d)

    q, k, v = (conv(name) for name in "qkv")
    q, k = (t / np.sqrt((t * t).sum(-1, keepdims=True) + 1e-6) for t in (q, k))
    beta = sigmoid(bf16(x @ w("b_proj.weight").T))
    f = bf16(x @ w("f_proj.weight").T) + w("dt_bias")
    decay = np.exp(cfg["kda_lower_bound"] * sigmoid(f.reshape(n, heads, d) * np.exp(w("A_log"))[:, None]))
    state = np.zeros((heads, d, d))
    out = np.empty_like(q)
    for i in range(n):
        state *= decay[i, :, :, None]
        delta = v[i] - np.einsum("hd,hdv->hv", k[i], state)
        state += k[i, :, :, None] * (delta * beta[i, :, None])[:, None, :]
        out[i] = np.einsum("hd,hdv->hv", q[i], state) / np.sqrt(d)
    gate = sigmoid(bf16(x @ w("g_proj.weight").T)).reshape(n, heads, d)
    rows = bf16(norm(bf16(out), w("o_norm.weight")) * gate)
    return bf16(rows.reshape(n, -1) @ w("o_proj.weight").T)


def rotate(x, positions, theta):
    """The rotary channels are adjacent complex pairs."""
    angle = positions[:, None, None] * theta ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1])
    c, s = bf16(np.cos(angle)), bf16(np.sin(angle))
    even, odd = x[..., ::2], x[..., 1::2]
    re = bf16(even * c) - bf16(odd * s)
    im = bf16(odd * c) + bf16(even * s)
    return bf16(np.stack([re, im], axis=-1).reshape(x.shape))


def selection(x, q_low, w, cfg):
    n, r = len(x), cfg["index_compress_ratio"]
    d, rot = cfg["index_head_dim"], cfg["qk_rope_head_dim"]
    groups, budget = n // r, cfg["index_topk"] // r
    keep = np.tri(n, dtype=bool)
    if groups <= budget:
        return keep

    def blocked(key):
        return bf16(x[:groups*r] @ w(key).T).reshape(groups, r, d)

    weights = softmax(blocked("wk_gate.weight") + w("wk_gate_ape"), axis=1)
    pooled = bf16((blocked("wk.weight") * weights).sum(axis=1))
    centered = pooled - pooled.mean(-1, keepdims=True)
    keys = bf16(norm(centered, w("k_norm.weight"), cfg["index_k_norm_eps"]) + w("k_norm.bias"))
    keys[:, :rot] = rotate(keys[:, None, :rot], np.arange(groups) * r, cfg["rope_theta"])[:, 0]
    q = bf16(q_low @ w("wq_b.weight").T).reshape(n, cfg["index_n_heads"], d)
    q[:, :, :rot] = rotate(q[:, :, :rot], np.arange(n), cfg["rope_theta"])
    scores = np.maximum(q @ keys.T, 0)
    scores = (scores * bf16(x @ w("weights_proj.weight").T)[:, :, None]).sum(axis=1)
    for i in range(n):
        full = (i + 1) // r
        if full > budget:
            chosen = np.argsort(-scores[i, :full], kind="stable")[:budget]
            keep[i, :full*r] = np.repeat(np.isin(np.arange(full), chosen), r)
    return keep


def csa(x, w, cfg):
    n, heads = len(x), cfg["num_attention_heads"]
    pos, theta = np.arange(n), cfg["rope_theta"]
    low = bf16(norm(bf16(x @ w("q_a_proj.weight").T), w("q_a_layernorm.weight")))
    q = bf16(low @ w("q_b_proj.weight").T).reshape(n, heads, -1)
    kv = bf16(x @ w("kv_a_proj_with_mqa.weight").T)
    q_plain, q_rot = np.split(q, [cfg["qk_nope_head_dim"]], axis=-1)
    latent, k_rot = np.split(kv, [cfg["kv_lora_rank"]], axis=-1)
    latent = bf16(norm(latent, w("kv_a_layernorm.weight")))
    q_latent = bf16(np.einsum("nhd,hdr->nhr", q_plain, w("w_kc")))
    scores = q_latent @ latent.T + rotate(q_rot, pos, theta) @ rotate(k_rot[:, None, :], pos, theta)[:, 0].T
    mask = selection(x, low, lambda name: w("indexer." + name), cfg)
    prob = softmax(np.where(mask[:, None, :], scores / np.sqrt(cfg["qk_head_dim"]), -np.inf))
    context = bf16(bf16(prob) @ latent)
    out = bf16(np.einsum("nhr,hrd->nhd", context, w("w_vc")))
    gate = bf16(sigmoid(bf16(x @ w("g_proj.weight").T)))
    return bf16(bf16(out * gate[:, :, None]).reshape(n, -1) @ w("dense.weight").T)


def mlp(x, w, cfg, layer):
    def expert(rows, prefix, limit, packed=False):
        def project(a, name):
            base = prefix + name + "_proj."
            mat = w(base + "weight")
            if packed:
                codes = np.stack([mat & 15, mat >> 4], axis=-1).reshape(len(mat), -1)
                blocks = e4m3_decode(w(base + "weight_scale"))
                mat = E2M1_TABLE[codes] * blocks.repeat(16, axis=1) * w(base + "weight_scale_2")
            return bf16(a @ mat.T)

        gate, up = project(rows, "gate"), project(rows, "up")
        gate = bf16(gate * sigmoid(gate))
        if limit:
            gate = np.minimum(gate, limit)
            up = np.clip(up, -limit, limit)
        return project(bf16(gate * up), "down")

    if layer < cfg["first_k_dense_replace"]:
        return expert(x, "", 0)
    shared = expert(x, "shared_experts.", cfg["share_expert_swiglu_limit_list"][layer])
    probs = sigmoid(x @ w("gate.weight").T)
    scores = (probs + w("gate.expert_bias")).reshape(len(x), cfg["n_group"], -1)
    group_scores = np.sort(scores, axis=-1)[:, :, -2:].sum(-1)
    exclude = np.argsort(-group_scores, kind="stable")[:, cfg["topk_group"]:]
    scores[np.arange(len(x))[:, None], exclude] = -np.inf
    chosen = np.argsort(-scores.reshape(len(x), -1), kind="stable")[:, :cfg["num_experts_per_tok"]]
    weights = np.take_along_axis(probs, chosen, axis=-1)
    weights *= cfg["routed_scaling_factor"] / weights.sum(-1, keepdims=True)
    routed = np.zeros_like(x)
    for idx in np.unique(chosen):
        tokens, slots = np.where(chosen == idx)
        y = expert(x[tokens], f"experts.{idx}.", cfg["expert_swiglu_limit_list"][layer], True)
        routed[tokens] += y * weights[tokens, slots, None]
    return bf16(routed + shared)


def forward(directory, ids):
    entries = read_safetensors_index(directory)
    cfg = json.loads((directory / "config.json").read_text())["text_config"]
    x = load_np(entries, "model.word_embeddings.weight")[ids]
    layers = []
    for i, linear in enumerate(cfg["layer_group_size"]):
        def weight(name):
            return load_np(entries, f"model.layers.{i}." + name)

        h = bf16(norm(x, weight("input_layernorm.weight")))
        attention = kda if linear else csa
        x = bf16(x + attention(h, lambda name: weight("attention." + name), cfg))
        h = bf16(norm(x, weight("post_attention_layernorm.weight")))
        x = bf16(x + mlp(h, lambda name: weight("mlp." + name), cfg, i))
        layers.append(x)
    return layers, bf16(norm(x, load_np(entries, "model.norm.weight"))) @ load_np(entries, "lm_head.weight").T


def compare(name, measured, reference, limit):
    actual = np.array(measured).reshape(reference.shape)
    rel = np.linalg.norm(actual - reference, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-12)
    worst = np.max(rel)
    print(f"{name} worst row {np.argmax(rel)} relative L2 {worst:.6g}")
    if not np.isfinite(worst) or worst > limit:
        raise ValueError(f"{name} exceeds relative L2 limit {limit}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--binary", required=True)
    args = p.parse_args()
    dump = json.loads(subprocess.check_output([args.binary, "--dump", args.checkpoint_dir]))
    ids = dump["ids"]
    layers, logits = forward(args.checkpoint_dir, ids)
    # Fused BF16 kernels can round between different operations than
    # the NumPy recurrence. Bound each row, including the sparse tail.
    for i, (actual, ref) in enumerate(zip(dump["layers"], layers, strict=True)):
        compare(f"layer {i}", actual, ref, 0.02)
    compare("prefill logits", dump["logits"], logits, 0.02)
    token = int(np.argmax(logits[-1]))
    if token != int(np.argmax(np.array(dump["logits"]).reshape(logits.shape)[-1])):
        raise ValueError("first greedy token differs")
    _, extended = forward(args.checkpoint_dir, ids + [token])
    compare("decode logits", dump["decode"], extended[-1:], 0.02)


if __name__ == "__main__":
    main()
