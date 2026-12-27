#!/usr/bin/env python3
"""Offline GLM-5.4 DFlash2 greedy proposal study on short, uncached replays."""
import argparse
import struct
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from glm_loop_head import unpack


def records(path):
    with path.open("rb") as f:
        while header := f.read(4):
            n, = struct.unpack("<i", header)
            if not 8 <= n <= 2040:
                raise ValueError("need single short requests with warmup removed")
            ids = torch.frombuffer(bytearray(f.read(n * 8)), dtype=torch.long)
            taps = torch.frombuffer(bytearray(f.read(n * 61440)), dtype=torch.bfloat16)
            yield ids, taps.reshape(5, n, 6144)


def norm(x, w):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w).bfloat16()


def rope(x, pos, w):
    x = norm(x.unflatten(-1, (-1, 64)), w)
    angle = pos[..., None, None] * (8000000. ** (-torch.arange(32) / 32))
    c, s = angle.cos().bfloat16(), angle.sin().bfloat16()
    a, b = x.chunk(2, -1)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def conv(x, kernel):
    return (x.float() * kernel[:, :, 0] +
            F.pad(x[:, :-1].float(), (0, 0, 1, 0)) * kernel[:, :, 1]).bfloat16()


def block_fp8(weight):
    """Weight-only round trip with DGPP's 128 x 128 E4M3 scales."""
    rows, cols = weight.shape
    x = weight.float().reshape(rows // 128, 128, cols // 128, 128)
    peak = x.abs().amax((1, 3), keepdim=True)
    scale = torch.where(peak > 0, peak / 448, 1.)
    return ((x / scale).to(torch.float8_e4m3fn).float() * scale).reshape(rows, cols).bfloat16()


def simulate_fp8(w):
    for i in range(5):
        prefix = f"layers.{i}."
        for key in ("mlp.gate", "mlp.up", "mlp.down", "self_attn.o"):
            name = prefix + key + "_proj.weight"
            w[name] = block_fp8(w[name])
        # Keep context K/V BF16. Query-block K and V share a scale block
        # across the local 192-row boundary, just like the TP4 loader.
        names = [prefix + f"self_attn.{key}_proj.weight" for key in "qkv"]
        shards = [w[name].chunk(4) for name in names]
        local = [block_fp8(torch.cat(parts)).split((1536, 192, 192)) for parts in zip(*shards)]
        for name, chunks in zip(names, zip(*local)):
            w["block." + name] = torch.cat(chunks)


def draft(ids, taps, anchors, embed, w):
    # No context from the anchor onwards is visible to a query block.
    ctx = norm(F.linear(taps.transpose(0, 1).flatten(1), w["fc.weight"]), w["hidden_norm.weight"])
    pos = anchors[:, None] + torch.arange(8)
    tokens = torch.full_like(pos, 154856)
    tokens[:, 0] = ids[anchors]
    x = embed[tokens]
    past = torch.arange(len(ids))
    allowed = F.pad(past[None] < anchors[:, None], (0, 8), value=True)
    for layer in range(5):
        prefix = f"layers.{layer}."
        for attn in (True, False):
            name = prefix + ("attention_conv." if attn else "mlp_conv.")
            z = norm(x, w[prefix + ("input_layernorm.weight" if attn else "post_attention_layernorm.weight")])
            delta = F.linear(z, w[name + "kernel_projection.weight"]).reshape(len(x), 8, 2, 2, 384)
            kernel = delta.float().repeat_interleave(16, -1) + w[name + "base_kernel"]
            z = conv(z, kernel[:, :, 0])
            if attn:
                a = prefix + "self_attn."
                block = "block." + a if "block." + a + "q_proj.weight" in w else a
                q = rope(F.linear(z, w[block + "q_proj.weight"]), pos, w[a + "q_norm.weight"])
                k, v = [], []
                for src, positions, key in ((ctx, past, a), (z, pos, block)):
                    k.append(rope(F.linear(src, w[key + "k_proj.weight"]), positions, w[a + "k_norm.weight"]))
                    v.append(F.linear(src, w[key + "v_proj.weight"]).unflatten(-1, (12, 64)))

                def combine(pair):
                    return torch.cat([pair[0].expand(len(x), -1, -1, -1), pair[1]], 1).transpose(1, 2)

                y = F.scaled_dot_product_attention(q.transpose(1, 2), combine(k), combine(v),
                                                   allowed[:, None, None, :], enable_gqa=True)
                y = F.linear(y.transpose(1, 2).flatten(2), w[a + "o_proj.weight"])
            else:
                m = prefix + "mlp."
                y = F.silu(F.linear(z, w[m + "gate_proj.weight"])) * F.linear(z, w[m + "up_proj.weight"])
                y = F.linear(y, w[m + "down_proj.weight"])
            x = x + conv(y, kernel[:, :, 1])
    return norm(x[:, 1:], w["norm.weight"])


def select(scores, ids, hidden, anchor, w, *, confidence=False):
    selector = "candidate_selector."
    proj = F.linear(hidden.float(), w[selector + "hidden_projection.weight"].float())
    prev = anchor
    result = []
    masses = []
    for i in range(7):
        pred = w[selector + "predecessor_codebook"][prev]
        succ = w[selector + "successor_codebook"][ids[:, i]]
        edge = (succ * (pred * proj[:, i])[:, None]).sum(-1)
        logits = scores[:, i] + edge
        winner = logits.argmax(-1, keepdim=True)
        prev = ids[:, i].gather(1, winner).flatten()
        if confidence:
            masses.append(logits.softmax(-1).gather(1, winner).flatten())
        result.append(prev)
    tokens = torch.stack(result, 1)
    return (tokens, torch.stack(masses, 1)) if confidence else tokens


def depth_study(mass, matched, threshold):
    """Replay a fixed marginal cost on the template's four greedy graphs."""
    predicted = mass.cumprod(1)
    survived = matched.float().cumprod(1)
    gain = (predicted - threshold).cumsum(1)[:, ::2]
    depth = 1 + 2 * gain.argmax(1)
    committed = 1 + survived.cumsum(1).gather(1, depth[:, None] - 1).flatten()
    return depth, committed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "drafter", "features", "shortlist"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--simulate-fp8", action="store_true")
    ap.add_argument("--tail", type=int, default=80)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--screen", type=Path, help="glm_loop_screen_check executable")
    args = ap.parse_args()
    torch.set_num_threads(12)
    w = load_file(args.drafter)
    if args.simulate_fp8:
        simulate_fp8(w)
    slim = load_file(args.shortlist)
    blocks, reference = [], []
    with safe_open(args.snapshot / "top.safetensors", framework="pt") as top:
        embed = top.get_tensor("model.language_model.embed_tokens.weight")
        for ids, taps in records(args.features):
            if not 8 <= args.tail < len(ids):
                raise ValueError("tail must cover a block and exclude prompt")
            anchors = torch.arange(len(ids) - args.tail, len(ids) - 7, args.step)
            blocks.append(draft(ids, taps, anchors, embed, w))
            reference.append(ids[anchors[:, None] + torch.arange(8)])
        head = unpack(top, torch.arange(154880))
    h, ref = torch.cat(blocks), torch.cat(reference)
    if not torch.equal(head[slim["d2t"].long()], slim["draft_head"]):
        raise ValueError("proposal rows do not match target")
    if args.screen and not args.export:
        ap.error("--screen requires a private --export directory")
    if args.export:
        for name, data in (("head", head), ("hidden", h)):
            data.contiguous().view(torch.int16).numpy().tofile(args.export / name)
    del embed, slim["draft_head"]
    logits = torch.cat([F.linear(h.float(), part.float()) for part in head.split(8192)], -1)
    full = None
    best = logits.topk(16).indices
    for name, mapping in (("full", torch.arange(len(head))), ("short", slim["d2t"].long())):
        scores, idx = logits.index_select(-1, mapping).topk(16)
        ids = mapping[idx]
        proposal = select(scores, ids, h, ref[:, 0], w)
        if full is None:
            full = proposal
        correct = proposal.eq(ref[:, 1:]).cumprod(1).float().mean(0)
        print(name, len(ref), "blocks, agreement with full", proposal.eq(full).float().mean().item(),
              "survival", correct.tolist(), "mean length", 1 + correct.sum().item())


        if not args.screen:
            continue
        raw = args.export / "head"
        if name == "short":
            raw = args.export / "short"
            head[mapping].contiguous().view(torch.int16).numpy().tofile(raw)
        path = args.export / (name + ".candidates")
        subprocess.run([args.screen, raw, args.export / "hidden", path], check=True)
        cand = torch.from_file(str(path), size=path.stat().st_size // 4, dtype=torch.int32)
        cand = cand.view(4, len(h), 7, 64).long()
        local = len(mapping) // 4
        nb = (local + 127) // 128
        for cap in [4, 8, 16, 32, 64]:
            blocks = cand[..., :cap]
            mask = torch.zeros(4, len(h), 7, nb + 1, dtype=torch.bool)
            mask.scatter_(-1, blocks + 1, True)
            active = mask[..., 1:]
            union = active.any(2).sum(-1).float().mean()
            reads = active.sum(-1).float().mean() * 7
            keep = active.repeat_interleave(128, -1)[..., :local].permute(1, 2, 0, 3).flatten(2)
            sc, ix = logits.index_select(-1, mapping).masked_fill(~keep, -torch.inf).topk(16)
            candidates = mapping[ix]
            test, mass = select(sc, candidates, h, ref[:, 0], w, confidence=True)
            recall = (best.unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1).float().mean()
            length = 1 + test.eq(ref[:, 1:]).cumprod(1).sum(1).float().mean()
            print(f"{name} cap={cap} top16={recall:.4f} agreement={test.eq(full).float().mean():.4f}"
                  f" length={length:.4f} blocks/rank={reads:.1f} unique={union:.1f}"
                  f" MiB/rank<={local * 6144 / 4 / 2**20 + reads * 1.5:.1f}")
            if name == "full" and cap == 16:
                match = test.eq(ref[:, 1:])
                print("predicted survival", mass.cumprod(1).mean(0).tolist(),
                      "observed", match.float().cumprod(1).mean(0).tolist())
                for threshold in (.28, .35, .42, .49, .56, .63, .70):
                    depth, committed = depth_study(mass, match, threshold)
                    cost_ms = 67 + 14 * (1 + depth)
                    print(f"threshold={threshold:.2f} mean depth={depth.float().mean():.3f}"
                          f" committed={committed.mean():.3f}"
                          f" modeled ms/token={cost_ms.sum()/committed.sum():.3f}")


if __name__ == "__main__":
    main()
