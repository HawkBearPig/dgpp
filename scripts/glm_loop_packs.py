#!/usr/bin/env python3
"""Compare logical TP4 target payloads with fixed GLM-5.4 verifier routes.

Download the three files listed in SOURCES under one directory, preserving
exl3/ for the integer map. Pass that directory and a glm_loop_predict trace.
Counts codes/values only, excluding scales, signs, padding, KV history,
activations, draft and redundant reads. Optional decode sensitivity assumes unchanged acceptance and non-weight time.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from glm_loop_predict import new_experts, read

SOURCES = {
    "Xylolabs": ("Xylolabs/GLM-5.4-EXL3-3.0bpw", "075e74aaeb4d2eab1d406bf16f6f3e1b4dccbabc",
                 "quantization_config.json", "5e6b7f8c850a91cda832d95df24180b8332ad0c303eb5e942691786a4fba3cca"),
    "veau": ("veau/GLM-5.4-FITQ2-2.82bpw", "e83761f971d9bdc0ebd357847b8a8c38e8378bcb",
             "fitq_manifest.json", "485729f00e155ea484bad7e41ba436cc10ad4f4891d9181993f08078b54db685"),
    "thepiratelab": ("thepiratelab/GLM-5.4-EXL3-3.08bpw", "ac79cfcfe019fc9bb1b95e7b293f43d4aa0b7a75",
                     "exl3/dp2_tp4_3.08_map.json", "1ec57297b1086af4ebcebc29422511714efb8619d24c3eb1d91a9c2ac190184e"),
}
LAYERS = np.r_[3:54, 26:78]
# QKV-A/Q-B + FFN, O, head, indexer query. Keep DGPP KV-B expansion.
WIDTHS = {"v2": (8, 6, 16, 16), "Xylolabs": (6, 6, 8, 6),
          "veau": (16, 16, 16, 16), "thepiratelab": (8, 8, 16, 16)}


def fixed_bytes(name):
    dense, out, head, index = WIDTHS[name]
    h = 6144
    projections = 106 * (2624 * h // 4 + 4096 * 2048)
    mlp = (3 * 3072 + 103 * 512) * 3 * h
    return ((projections + mlp) * dense + 106 * h * 4096 * out
            + 154880 // 4 * h * head + 21 * 4096 * 2048 * index) // 8 + 2 * (
                103 * 256 * h + 106 * 16 * 448 * 512 + 21 * 160 * h)


def allocations(root, name):
    # Bits summed over three equal-sized projections.
    bits = np.full((78, 256), 12.0)
    if name == "v2":
        return bits
    repo, rev, path, digest = SOURCES[name]
    raw = (root / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"expected https://huggingface.co/{repo}/resolve/{rev}/{path}")
    data = json.loads(raw)
    if name == "thepiratelab":
        bits.fill(3 * data["default_bits"])
        for layer, ids in data["high_k_experts"].items():
            bits[int(layer), ids] = 3 * data["high_bits"]
        return bits
    rates = {"fq2": 2, "fq2p5": 2.5, "fq3": 3, "fq3p5": 3.5, "fq4": 4}
    for layer in range(3, 78):
        for expert in range(256):
            key = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            if name == "veau":
                tensors = data["tensors"]
                bits[layer, expert] = (2 * rates[tensors[key + "gate_up"]["code"]]
                                       + rates[tensors[key + "down"]["code"]])
            else:
                bits[layer, expert] = sum(data["tensor_storage"][key + p + "_proj"]["bits_per_weight"]
                                          for p in ("gate", "up", "down"))
    return bits


def histogram(passes):
    counts = np.zeros((78, 256), dtype=np.int64)
    n = 0
    for p in passes:
        mask = new_experts(p.ids)
        layers = np.broadcast_to(LAYERS[:, None, None], mask.shape)
        np.add.at(counts, (layers[mask], p.ids[mask]), 1)
        n += 1
    if not n:
        raise ValueError("empty trace")
    return n, counts


def sensitivity(total, base, tokens_per_pass, tps, bandwidth):
    """Decimal GB/pass, logical GB/s. Return rate, parity bandwidth, parity yield."""
    seconds = tokens_per_pass / tps
    overhead = seconds - base / bandwidth
    if overhead < 0:
        raise ValueError("baseline bandwidth too low to explain observed decode")
    predicted = overhead + total / bandwidth
    return tokens_per_pass / predicted, bandwidth * total / base, tps * predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--decode", nargs=3, type=float, metavar=("TOKENS", "TPS", "GBPS"),
                        help="actual decode tokens and rate for this trace, assumed weight bandwidth")
    args = parser.parse_args()
    if args.decode and not all(np.isfinite(x) and x > 0 for x in args.decode):
        parser.error("decode inputs must be finite and positive")
    n, counts = histogram(read(args.trace, args.begin, args.end))
    print(f"{n} passes, {counts.sum()/n:.2f} distinct expert reads/pass across visits")
    print("pack         stored_bpw loop_bpw active_bpw routed_GB fixed_GB total_GB")
    totals = {}
    for name in WIDTHS:
        bits = allocations(args.metadata, name)
        active = (bits * counts).sum()
        routed = active * (6144 * 512 // 8) / n / 1e9
        fixed = fixed_bytes(name) / 1e9
        totals[name] = routed + fixed
        print(f"{name:12} {bits[3:].mean()/3:10.3f} {bits[26:54].mean()/3:8.3f} "
              f"{active/counts.sum()/3:10.3f} {routed:9.3f} {fixed:8.3f} {fixed+routed:8.3f}")

    if args.decode:
        tokens, tps, bandwidth = args.decode
        print("Fixed routes and yield, equal effective bandwidth. Parity is against v2.")
        print("pack          GB/token   est_tok/s   parity_GB/s  parity_tok/pass")
        for name, total in totals.items():
            rate, bw, yield_needed = sensitivity(total, totals["v2"], tokens/n, tps, bandwidth)
            print(f"{name:12} {total*n/tokens:8.3f} {rate:11.2f} {bw:13.1f} {yield_needed:16.3f}")


if __name__ == "__main__":
    main()
