"""Matched expert-only interventions. Never extrapolate one layer's KL to a full pack."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from allocation import allocate
from capture import WORK, rows
from codec import unpack, write_checked
from compare import compare
from fit import ExpertFit, hidden, quantize
from model import CFG, PREFIX, feed, glm, layer, read, routes
from stream import load


def score(mlp, train, probe, experts, seed):
    fit = ExpertFit(mlp, train, seed)
    _, weights, ids = mlp.gate(probe)
    test = routes(ids, weights)
    ex = mlp.experts
    path = WORK / f"trial-{seed}.json"
    results = {}
    if seed == 77 and path.exists():
        previous = json.loads(path.read_text())
        results = {
            int(e): {
                split: {int(k) if k.isdigit() else k: v for k, v in stats.items()}
                for split, stats in entry.items()
            }
            for e, entry in previous.items()
        }
        assert list(results) == experts[: len(results)]
    for start in range(len(results), len(experts), 8):
        group = experts[start : start + 8]
        start_time = time.monotonic()
        for bits in (3, 4, 5):
            ups, up_states = fit.up(group, bits)
            downs, down_states = fit.down(group, ups, bits)
            for j, (e, up, down) in enumerate(zip(group, ups, downs, strict=True)):
                entry = results.setdefault(e, {})
                u0, d0 = ex.gate_up_proj[e].T, ex.down_proj[e].T
                for split, x, pair in (
                    ("train", train, fit.pairs[e]),
                    ("dev", probe, test[e]),
                ):
                    idx, w = pair
                    z = x[idx]
                    base = (hidden(z, u0) @ d0).float()
                    decoded = (hidden(z, up) @ down).float()
                    entry.setdefault(
                        split,
                        {
                            "n": len(idx),
                            "energy": float((base * w[:, None]).square().sum()),
                        },
                    )
                    entry[split][bits] = float(
                        ((base - decoded) * w[:, None]).square().sum()
                    )
                if seed == 77:
                    folder = WORK / f"exl3-{bits}"
                    folder.mkdir(exist_ok=True)
                    write_checked(
                        folder / f"{e}.st",
                        bits,
                        (up_states[j], down_states[j]),
                        (up, down),
                    )
        print(
            seed, start, len(group), round(time.monotonic() - start_time, 2), flush=True
        )
        path.with_suffix(".tmp").write_text(json.dumps(results))
        path.with_suffix(".tmp").replace(path)
    return results


def schedule(results, low, count):
    if not count:
        return dict.fromkeys(results, low)
    gain = {e: r["train"][low] - r["train"][low + 1] for e, r in results.items()}
    order = sorted(gain, key=gain.get, reverse=True)
    return {e: low + int(i < count) for i, e in enumerate(order)}


@torch.inference_mode()
def main(i, number, assistant=False):
    cal, dev = rows()
    n = sum(len(t) for _, t in cal)
    steps = {3: [3], 26: [26, 54], 53: [53, 81], 77: [105]}[i]
    states = [load(WORK / f"step{s}.st") for s in steps]
    train = torch.cat([s["x"][:n] for s in states])
    probe = torch.cat([s["x"][n:] for s in states])
    block = layer(i)
    experts = torch.randperm(256, generator=torch.Generator().manual_seed(54 + i))[
        :number
    ].tolist()
    results = score(block.mlp, train, probe, experts, i)
    for bits in (3, 4, 5):
        energy = sum(r["dev"]["energy"] for r in results.values())
        print(
            i,
            bits,
            "relative routed output RMS",
            (sum(r["dev"][bits] for r in results.values()) / energy) ** 0.5,
        )
    if i != 77 or number != 256:
        return
    # Retain the BF16 batch geometry for the replay check and every candidate.
    residual = states[0]["h"]
    probe = states[0]["x"]
    _, w, ids = block.mlp.gate(probe)
    pairs = routes(ids, w)
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    name = PREFIX + "norm.weight"
    norm.weight = torch.nn.Parameter(read([name])[name], requires_grad=False)
    ref = norm(feed(block, residual, probe, pairs))[n:]
    assert torch.equal(ref, load(WORK / "final.st")["h"][n:])
    losses = {e: {k: r["train"][k] for k in (3, 4, 5)} for e, r in results.items()}
    plans = {
        f"{low}-{count}": schedule(results, low, count)
        for low, count in ((3, 0), (3, 140), (4, 0), (4, 96), (5, 0))
    }
    for budget in (908, 1024, 1120):
        plans[f"mixed-{budget}"] = allocate(losses, budget)
    (WORK / "plans.json").write_text(json.dumps(plans))
    if assistant:
        archive = torch.load("labeled.pt", weights_only=True)
        keep = torch.load("keep.pt", weights_only=True)["dev"]
        masks = []
        for kind, tokens in dev:
            idx = next(
                j
                for j in keep
                if archive["dev"][j][0] == kind
                and torch.equal(archive["dev"][j][1], tokens)
            )
            masks.append(archive["labels"]["dev"][idx] > 0)
    for label, plan in plans.items():
        for e, bits in plan.items():
            up, down = unpack(WORK / f"exl3-{bits}" / f"{e}.st")
            block.mlp.experts.gate_up_proj[e].copy_(up.T)
            block.mlp.experts.down_proj[e].copy_(down.T)
        candidate = norm(feed(block, residual, probe, pairs))[n:]
        print(
            "layer 77 only",
            label,
            sum(plan.values()) / 256,
            Counter(plan.values()),
            flush=True,
        )
        if assistant:
            compare(dev, ref, candidate, WORK / f"assistant-{label}.json", masks)
        else:
            compare(dev, ref, candidate, WORK / f"last-{label}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layer", type=int, choices=[3, 26, 53, 77])
    parser.add_argument("--experts", type=int, default=16)
    args = parser.parse_args()
    if Path("ahead12.so").exists():
        from fracq2 import FracQ2

        encoder = FracQ2("./ahead12.so", 296, (3, 4))
        encoder.install(quantize, verify_every=64)
    else:
        encoder = None
    main(args.layer, args.experts)
    if encoder is not None:
        stats = encoder.take_stats()
        print("encoder", stats, flush=True)
        assert stats["differing_tiles"] == 0 and (
            not stats["tiles"] or stats["checked_tiles"] > 0
        )
