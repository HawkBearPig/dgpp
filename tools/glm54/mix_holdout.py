"""Freeze common and task-disjoint evaluation. Mask training spans before scoring."""

import hashlib
import json
import random
from pathlib import Path

import torch
from batch_layout import clean_panel
from build_mix import sha, shingles
from segments import role_masks
from thinking_coverage import modes

DEST = Path("mix7/eval")


def mask_overlap(t, seen):
    raw = t.int().numpy().tobytes()
    delta = [0] * (len(t) + 1)
    for i in range(len(t) - 47):
        if hash(raw[i * 4 : i * 4 + 192]) in seen:
            delta[i] += 1
            delta[i + 48] -= 1
    return torch.tensor(delta[:-1]).cumsum(0) > 0


def freeze():
    torch.set_num_threads(1)
    root = DEST.parent
    d = torch.load(root / "cal.pt", weights_only=True)
    seen = set()
    keys = set()
    for _, _, k, t in d["rows"]:
        keys.add(k)
        seen.update(shingles(t))
    old = torch.load("cal.pt", weights_only=True)
    for group in ["short", "long"]:
        for t in old[group]:
            seen.update(shingles(t))
    rows, labels = clean_panel("test")
    assert len(rows) == 103
    groups = ["common"] * len(rows)
    splits = [len(rows)]
    indices = [None] * len(rows)
    rng = random.Random(54)
    for src, n in [("agent", 48), ("swe", 48), ("terminal", 16), ("long", 10)]:
        path = root / (src + ".pt")
        if src != "long":
            assert sha(path) == d["metadata"]["pools"][src]
        pool = torch.load(path, weights_only=True)
        rng.shuffle(pool)
        for i, k, t in pool:
            if k in keys:
                continue
            keys.add(k)
            rows.append((src, t))
            groups.append(src)
            indices.append((i, k))
            labels.append(role_masks(t))
            n -= 1
            if not n:
                break
        assert n == 0
        splits.append(len(rows))
    eligible = []
    metadata = []
    for (kind, t), l, src, idx in zip(rows, labels, groups, indices, strict=True):
        visible = torch.tensor([m == "thinking" for m in modes(t.tolist())])
        active = visible & (l >= 1) & (l <= 3)
        active[0] = False
        used = mask_overlap(t, seen)
        if src == "common":
            assert not used.any()
        eligible.append(active & ~used)
        metadata.append(
            {
                "source": src,
                "kind": kind,
                "index": idx,
                "tokens": len(t),
                "sha256": hashlib.sha256(t.int().numpy().tobytes()).hexdigest(),
                "shared_targets": int((active & used).sum()),
                "targets": int(eligible[-1].sum()),
                "calls": int((eligible[-1] & (l == 3)).sum()),
            }
        )
    sizes = [
        sum(len(x) for _, x in rows[a:b])
        for a, b in zip([0] + splits[:-1], splits, strict=True)
    ]
    print("panel sizes", sizes, sum(sizes))
    for g in dict.fromkeys(groups):
        subset = [m for m in metadata if m["source"] == g]
        print(
            g,
            len(subset),
            sum(bool(m["targets"]) for m in subset),
            [sum(m[k] for m in subset) for k in ["targets", "calls", "shared_targets"]],
        )
    assert sum(sizes) < 1300000
    payload = {
        "rows": rows,
        "labels": labels,
        "eligible": eligible,
        "groups": groups,
        "sizes": sizes,
    }
    with (DEST / "hold.pt").open("xb") as f:
        torch.save(payload, f)
    (DEST / "hold.json").write_text(json.dumps(metadata))


if __name__ == "__main__":
    freeze()
