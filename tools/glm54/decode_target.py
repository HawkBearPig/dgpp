"""Single-request decode traffic scenarios, not benchmark measurements."""

import argparse
import json
from pathlib import Path


# GB read per GPU. 78 physical layers, 28 revisited. TP divides all experts.
def projections(visits=106):
    assert visits in (78, 106)
    return {
        "latent": visits * 6144 * (2048 + 576),
        "query": visits * 2048 * 16384 // 4,
        "output": visits * 6144 * 16384 // 4,
        "shared": (visits - 3) * 6144 * 2048 * 3 // 4,
        "dense": 3 * 6144 * 12288 * 3 // 4,
        "head": 154880 * 6144 // 4,
        "kv": visits * 512 * 28672 // 4,
        "router": (visits - 3) * 6144 * 256,
        "index": 21 * (2048 * 4096 + 6144 * 160),
    }


def traffic(bits, visits=106, *, split=False, group=64, overrides=None):
    widths = {"kv": 16, "router": 16, "index": 16, **(overrides or {})}
    counts = projections(visits)
    assert widths.keys() <= counts.keys()
    if split:
        counts["latent"] //= 4
    total = 0
    for k, n in counts.items():
        b = widths.get(k, bits)
        total += n * (2 if b == 16 else b / 8 + 2 / group)
    return total / 1e9


PLANS = {
    "split6": {
        "bits": 6,
        "group": 128,
        "split": True,
        "overrides": {"output": 5, "head": 8},
    },
    "local5": {
        "bits": 5,
        "group": 128,
        "overrides": {"dense": 6, "head": 8, "kv": 8, "index": 8},
    },
    "local4out": {
        "bits": 5,
        "group": 128,
        "overrides": {"output": 4, "dense": 6, "head": 8, "index": 8},
    },
}


def weight_gb(unique, **plan):
    return traffic(**plan) + 103 * unique * (6144 * 2048 * 3 / 2 + 36872) / 4 / 1e9


def rate(n, accept):
    return sum(accept**i for i in range(n))


def threshold(n, required):
    if required > n:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if rate(n, mid) < required:
            lo = mid
        else:
            hi = mid
    return hi


def scenario(n, unique, bits, bandwidth=215, extra=10, draft=3, target=30):
    gb = weight_gb(unique, bits=bits)
    ms = 1000 * gb / bandwidth + extra + (n - 1) * draft
    needed = target * ms / 1000
    return {
        "GB": gb,
        "ms": ms,
        "required_tokens": needed,
        "acceptance": threshold(n, needed),
        "tps_at_90": 1000 * rate(n, 0.9) / ms,
    }


def reuse(root):
    import numpy as np
    import torch
    from safetensors import safe_open

    rows = torch.load(root / "matched.pt", weights_only=True)
    assert not any(s["assistant"][0] for s in rows)
    m = torch.cat([s["assistant"].roll(-1) for s in rows]).numpy()
    assert m.sum() == 5633
    groups = [
        (
            n,
            np.flatnonzero(
                np.convolve(m.astype(int), np.ones(n, dtype=int), "valid") == n
            ),
        )
        for n in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
    ]
    tot = {n: np.zeros(2) for n, _ in groups}
    for step in range(3, 106):
        with safe_open(root / "trace" / f"teacher{step}.st", framework="pt") as f:
            ix = f.get_tensor("ids").numpy()
        for n, j in groups:
            z = np.sort(ix[j[:, None] + np.arange(n)].reshape(len(j), -1), axis=1)
            unique = np.ones_like(z, dtype=bool)
            unique[:, 1:] = z[:, 1:] != z[:, :-1]
            load = np.stack([(unique & (z % 4 == i)).sum(1) for i in range(4)], 1)
            tot[n] += [load.sum(1).mean(), load.max(1).mean()]
    return {n: [len(j), *(tot[n] / 103)] for n, j in groups}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    if args.audit:
        print(json.dumps(reuse(args.audit)))
    else:
        for b in [16, 8, 6]:
            print(b, "GiB saved", (traffic(16, 78) - traffic(b, 78)) * 1e9 / 2**30)
            for n, u in [
                (1, 8),
                (4, 22.990737),
                (5, 27.158455),
                (6, 31.073121),
                (8, 38.261628),
            ]:
                print(n, scenario(n, u, b))
        for key, plan in PLANS.items():
            print(
                key,
                "GB",
                weight_gb(8, **plan),
                "4-row GB",
                weight_gb(22.990737, **plan),
                "GiB saved",
                (traffic(16, 78) - traffic(visits=78, **plan)) * 1e9 / 2**30,
            )
