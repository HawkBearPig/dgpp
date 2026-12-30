"""Size Xylolabs-style routed widths under a specified four-way resident layout."""

import argparse
import json
import math
import struct
from collections import Counter
from pathlib import Path

GIB = 1 << 30
NODES = 4
CONTEXT = 1 << 20
# Per rank. Partition attention heads, dense/shared FFNs, vocab and vision.
# Replicate latent projections, indexer, routing, gates and normalization.
SHARDED = (
    "self_attn.o_proj.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.q_b_proj.weight",
    "model.visual.",
    "embed_tokens.weight",
    "lm_head.weight",
    "mlp.shared_experts.",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
RECIPES = {
    "xy": ((2.5, 3.5), (3, 3.5)),
    "plus-one": ((3.5, 4.5), (4, 4.5)),
    "balanced": ((3.5, 4), (4, 4.5)),
    "compact": ((3.5, 4), (4, 4)),
    "uniform": ((4, 4), (4, 4)),
}


def native_inventory(folder):
    totals = Counter()
    for filename in ["top", *(f"layer-{i:02}" for i in range(78))]:
        with (folder / f"{filename}.safetensors").open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for k, v in header.items():
            if k == "__metadata__" or ".experts." in k:
                continue
            a, b = v["data_offsets"]
            if k.startswith("loop_region_gate_"):
                # Original BF16 storage, resident FP32.
                assert v["dtype"] == "BF16"
                totals["gate"] += b - a
            elif any(part in k for part in SHARDED):
                totals["shard"] += b - a
            else:
                totals["replicate"] += b - a
    if sum(totals.values()) != 38514456068 or totals["gate"] != 24580:
        raise ValueError(
            "Expected the original native GLM tensors including vision and excluding MTP"
        )
    return dict(totals)


def widths(name, gains=None):
    """Use the calibration SSE reduction from a 4 to 5-bit down projection.

    Without calibration gains the interleaved pattern is a sizing control.
    Expert e resides on rank e modulo four.
    """
    outer, protected = RECIPES[name]
    result = {}
    for i in range(3, 78):
        g, d = protected if 26 <= i <= 53 or i >= 72 else outer
        if d == 4.5:
            values = gains[str(i)] if gains is not None else [0] * 256
            if len(values) != 256 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"Invalid calibration gains on layer {i}")
            pairs = [[g, 4] for _ in range(256)]
            for rank in range(NODES):
                order = sorted(
                    range(rank, 256, NODES),
                    key=lambda e: (-values[e], (e // NODES) % 2, e),
                )
                for e in order[:32]:
                    pairs[e][1] = 5
        else:
            pairs = [[g, d] for _ in range(256)]
        result[str(i)] = pairs
    return result


def estimate(native, name):
    recipe = widths(name)
    units = sum(2 * g + d for layer in recipe.values() for g, d in layer)
    expert = int(units * 6144 * 2048 / 8) + 19200 * 36872
    assert expert % NODES == 0 and native["shard"] % NODES == 0
    weights = (
        (expert + native["shard"]) // NODES + native["replicate"] + 2 * native["gate"]
    )
    # Tightly packed arrays, including sliding windows for four slots
    # sharded across ranks in the same way as the latent bank.
    cache = (
        CONTEXT * (78 * (512 + 16 + 128) + 21 * 256) + 4 * 28 * 128 * (512 + 16 + 128)
    ) // NODES
    slack = 108 * GIB - GIB // NODES - weights - cache
    return {
        "routed_bpw": units / 57600,
        "file_payload_gib": (expert + sum(native.values())) / GIB,
        "rank_weights_gib": weights / GIB,
        "rank_cache_gib": cache / GIB,
        "rank_gib": (weights + cache) / GIB,
        "rank_slack_gib": slack / GIB,
        "fits": slack >= 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("baseline4"))
    parser.add_argument("--widths", choices=RECIPES)
    parser.add_argument(
        "--gains", type=Path, help="JSON layer to 256 calibration SSE reductions"
    )
    args = parser.parse_args()
    if args.widths:
        print(
            json.dumps(
                widths(
                    args.widths,
                    json.loads(args.gains.read_text()) if args.gains else None,
                )
            )
        )
    else:
        native = native_inventory(args.baseline)
        print(
            json.dumps(
                {
                    "native": native,
                    "plans": {key: estimate(native, key) for key in RECIPES},
                },
                indent=2,
            )
        )
