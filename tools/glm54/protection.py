"""Optimistic static BF16 expert coverage and cost of exact first-visit route coverage."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from spark_plan import GIB, estimate

ROOT = Path("audit")


def coverage(counts, plan, slack):
    # Optimistic balanced-plan bound: charge every promotion at the cost
    # of replacing the wider (4/5) format. Compact uses 4/4 in the loop.
    units = 13 if plan == "balanced" else 12
    incremental = (48 - units) * 6144 * 2048 // 8 - 36872
    per_rank = int(slack * GIB) // incremental
    total = counts.sum().item()
    hit = 0
    for rank in range(4):
        c = counts[:, :, rank::4].reshape(len(counts), -1).sum(0)
        hit += int(c.topk(min(per_rank, len(c))).values.sum())
    active = (counts > 0).sum((1, 2))
    return {
        "slots_per_rank": per_rank,
        "hits": hit,
        "routes": total,
        "fraction": hit / total,
        "min_active_one_prefix": int(active.min()),
        "max_active_one_prefix": int(active.max()),
        "active_across_prefixes": int((counts.sum(0) > 0).sum()),
        "min_increment_gib_one_prefix": float(active.min() * incremental / GIB),
        "min_peak_rank_gib_one_prefix": min(
            max(int((x[:, r::4] > 0).sum()) for r in range(4)) * incremental / GIB
            for x in counts
        ),
    }


def main():
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    native = json.loads(args.inventory.read_text())["native"]
    masks = []
    samples = torch.load(ROOT / "matched.pt", weights_only=True)
    lengths = [len(s["ids"]) for s in samples]
    for sample in samples:
        obs = sample["observation"]
        assert not obs[0] and obs.any()
        masks.append(
            {
                "obs": obs.roll(-1),
                "prefix": torch.arange(len(obs)) < int(obs.nonzero()[-1].item()),
            }
        )
    counts = {
        key: torch.zeros((len(samples), 28, 256), dtype=torch.int64)
        for key in ("obs", "prefix")
    }
    for i in range(26, 54):
        with safe_open(ROOT / "trace" / f"teacher{i}.st", framework="pt") as f:
            ids = f.get_tensor("ids")
            for j, (ix, mask) in enumerate(zip(ids.split(lengths), masks, strict=True)):
                for key, values in counts.items():
                    values[j, i - 26] = torch.bincount(
                        ix[mask[key]].flatten(), minlength=256
                    )
    assert counts["obs"].sum() == 12224 * 8 * 28
    result = {}
    for plan in ("balanced", "compact"):
        slack = estimate(native, plan)["rank_slack_gib"]
        result[plan] = {}
        for key, c in counts.items():
            for scope, layers in [("loop", c), ("53", c[:, -1:])]:
                result[plan][scope + "-" + key] = coverage(layers, plan, slack)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
