"""Four-rank weight and cache traffic for candidate non-expert overlays."""

import argparse
import json
from pathlib import Path

from decode_target import threshold, traffic, weight_gb


# Latent and output widths are independent of the shared/dense FFN.
# Each numeric plan uses a scale per 128 input channels. Router stays BF16.
def plan(b, o, kv=16, index=16, shared=None, latent=None, split=True, head=8):
    return {
        "bits": b,
        "group": 128,
        "split": split,
        "overrides": {
            "output": o,
            "latent": latent or b,
            "shared": shared or b,
            "kv": kv,
            "index": index,
            "dense": 6,
            "head": head,
        },
    }


PLANS = {
    "base": {"bits": 16, "overrides": {}},
    "split6": plan(6, 5),
    "local5": plan(5, 5, 8, 8, split=False),
    "local4out": plan(5, 4, 16, 8, split=False),
    "six": plan(6, 6, 8),
    "rotated": plan(6, 6, 8),
    "index8": plan(6, 6, 8, 8),
    "shared5": plan(6, 6, 8, shared=5),
    "lean": plan(5, 5, 8, 8),
    "rotated7": plan(7, 6, 8, 8),
    "eight": {"bits": 8, "group": 128, "split": True, "overrides": {"kv": 8}},
}


def layout(name):
    p = PLANS[name]
    # Bias/norm totals from the original headers + 2 FP32 gates + one embedding row.
    weight = weight_gb(8, **p) * 1e9 + 3264000 + 49160 + 12288
    # Evenly sequence-sharded index bank, charge each rank all selected latent reads.
    index = 21 * 256 * 2**18
    selected = (106 * 2048 + 28 * 128) * 656
    saved = (traffic(16, 78) - traffic(visits=78, **p)) * 1e9 / 2**30
    return {
        "weight_GB": weight / 1e9,
        "weight_GiB": weight / 2**30,
        "model_cache_GiB": 109.51 - saved,
        "with_scan_GiB": (weight + index + selected) / 2**30,
        "with_scan_GB": (weight + index + selected) / 1e9,
    }


def kind(key):
    if ".experts." in key or not key.endswith(".weight"):
        return None
    if ".indexer." in key:
        return "index"
    if "mlp.shared_experts." in key:
        return "shared"
    if "mlp.gate." in key:
        return None
    if "mlp." in key:
        return "dense"
    for suffix, k in [
        ("o_proj", "output"),
        ("q_a_proj", "latent"),
        ("kv_a_proj_with_mqa", "latent"),
        ("kv_b_proj", "kv"),
        ("q_b_proj", "query"),
    ]:
        if key.endswith(suffix + ".weight"):
            return k
    return None


def width(name, k):
    p = PLANS[name]
    return p["overrides"].get(k, 16 if k in ("index", "kv") else p["bits"])


def distribution(name, shard_router=True, shard_index=True):
    """Partition router and index query output rows, gathering before selection."""
    b = width(name, "index")
    index = (
        21 * 2048 * 4096 * (2 if b == 16 else b / 8 + 2 / 128) * 3 / 4
        if shard_index
        else 0
    )
    router = 103 * 6144 * 256 * 2 * 3 / 4 if shard_router else 0
    saved = (index + router) / 2**30
    p = layout(name)
    return {
        "weight": p["weight_GiB"] - saved,
        "total": p["with_scan_GiB"] - saved,
        "resident": p["model_cache_GiB"] - (index + router * 75 / 103) / 2**30,
        "extra_gathers": 103 * shard_router
        + 21 * shard_index
        + 106 * PLANS[name].get("split", False),
    }


def lossless(name, inventory, shard_index=True):
    """Charge the measured full buffers including escape and pad entries."""
    d = distribution(name, False, shard_index)
    groups = ["router"]
    if width(name, "index") == 16:
        groups.append("split_index" if shard_index else "index")
    for group in groups:
        data = [inventory[f"{group}-{j}"] for j in range(4)]
        expected = {"router": 324009984, "index": 393609216, "split_index": 129368064}[
            group
        ]
        if any(r["raw"] != expected or not 0 < r["packed"] <= expected for r in data):
            raise ValueError("Unexpected BF12 inventory")
        saving = min(r["raw"] - r["packed"] for r in data) / 2**30
        for key in ("total", "weight"):
            d[key] -= saving
        d["resident"] -= min(r["resident_saving"] for r in data) / 2**30
    return d


def verify_six(
    name,
    fused,
    bandwidth=215,
    target_ms=10,
    draft_ms=3,
    gather_us=7900 / 162,
    inventory=None,
):
    """Illustrative six-row verification using observed expert overlap on true suffixes."""
    arm = (
        distribution(name, shard_router=False)
        if inventory is None
        else lossless(name, inventory)
    )
    weight = (
        arm["weight"] * 2**30
        + (weight_gb(31.073121, **PLANS[name]) - weight_gb(8, **PLANS[name])) * 1e9
    )
    cache = (1 if fused else 6) * 21 * 256 * 2**18 + 6 * (106 * 2048 + 28 * 128) * 656
    seconds = (
        (weight + cache) / 1e9 / bandwidth
        + (target_ms + 5 * draft_ms) / 1000
        + arm["extra_gathers"] * gather_us / 1e6
    )
    return {
        "target_GiB": (weight + cache) / 2**30,
        "ms": seconds * 1000,
        "needed": 30 * seconds,
        "accept": threshold(6, 30 * seconds),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bf12", type=Path)
    args = p.parse_args()
    for name in PLANS:
        if args.bf12:
            inventory = json.loads(args.bf12.read_text())
            print(
                name,
                "split index",
                lossless(name, inventory),
                "replicated",
                lossless(name, inventory, False),
            )
            print(
                "six rows",
                verify_six(name, True, inventory=inventory),
                verify_six(name, False, inventory=inventory),
            )
            continue
        print(name, layout(name), distribution(name, False), distribution(name))
        print("six rows", verify_six(name, True), verify_six(name, False))
