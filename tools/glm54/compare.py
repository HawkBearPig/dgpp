"""Score identical prefixes with full-vocabulary KL(BF16 || candidate)."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from model import read
from stream import load, run


def summarize(scores):
    sums = np.asarray([r["sums"] for r in scores], dtype=np.float64)

    def metrics(s):
        n, kl, agree, base, cand = s
        return [kl / n, agree / n, np.exp(base / n), np.exp(cand / n)]

    means = metrics(sums.sum(0))
    rng = np.random.default_rng(54)
    draws = rng.integers(len(scores), size=(2000, len(scores)))
    ci = np.quantile(metrics(sums[draws].sum(1).T), [0.025, 0.975], axis=1)
    return dict(
        tokens=int(sums[:, 0].sum()),
        **{
            name: [float(mean), *bounds.tolist()]
            for name, mean, bounds in zip(
                ("kl", "agreement", "ppl_bf16", "ppl"), means, ci.T
            )
        },
    )


@torch.inference_mode()
def compare(rows, base, candidate, output, masks=None, *, candidate_head=None):
    assert base.shape == candidate.shape == (sum(len(r) for _, r in rows), 6144)
    head = read(["lm_head.weight"])["lm_head.weight"]
    candidate_head = head if candidate_head is None else candidate_head
    assert candidate_head.shape == head.shape
    records = []
    offset = 0
    for row, (kind, tokens) in enumerate(rows):
        sums = torch.zeros(5, device=head.device, dtype=torch.float64)
        for j in range(0, len(tokens) - 1, 512):
            end = min(j + 512, len(tokens) - 1)
            sl = slice(offset + j, offset + end)
            target = tokens[j + 1 : end + 1, None].to(head.device)
            p, q = [
                F.log_softmax(F.linear(h[sl], w).float(), dim=-1)
                for h, w in ((base, head), (candidate, candidate_head))
            ]
            if masks is not None:
                keep = masks[row][j + 1 : end + 1].to(head.device)
                p, q, target = p[keep], q[keep], target[keep]
            kl = (p.exp() * (p - q)).sum(-1)
            sums[0] += len(kl)
            sums[1] += kl.double().sum()
            sums[2] += (p.argmax(1) == q.argmax(1)).sum()
            sums[3] -= p.gather(1, target).double().sum()
            sums[4] -= q.gather(1, target).double().sum()
        if sums[0].item():
            records.append({"kind": kind, "length": len(tokens), "sums": sums.tolist()})
        offset += len(tokens)
    report = {"all": summarize(records), "rows": records}
    for length in {r["length"] for r in records}:
        report[str(length)] = summarize([r for r in records if r["length"] == length])
    assert all(math.isfinite(x) for r in records for x in r["sums"])
    output.write_text(json.dumps(report, indent=2))
    print(report["all"], flush=True)


if __name__ == "__main__":
    rows = torch.load("panels.pt", weights_only=True)["dev"]
    work = Path("cache-dev")
    if not (work / "final.st").exists():
        run(rows + rows, work, fp8_from=len(rows))
    data = load(work / "final.st")
    assert torch.equal(data["ids"].cpu(), torch.cat([t for _, t in rows] * 2))
    keep = torch.load("keep.pt", weights_only=True)["dev"]

    def subset(h):
        split = h.split([len(t) for _, t in rows])
        return torch.cat([split[i] for i in keep])

    compare(
        [rows[i] for i in keep],
        *[subset(h) for h in data["h"].chunk(2)],
        work / "clean.json",
    )
