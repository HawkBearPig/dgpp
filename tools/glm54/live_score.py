"""Full-vocabulary BF16 comparison on newly generated and length-matched controls."""

import json
import math
from collections import defaultdict

import torch
from batch_layout import validate_batch
from live_replay import ROOT, panel
from model import read
from stream import load
from xy_reader import Xylolabs


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, bounds, states = panel()

    def get(arm):
        s = load(ROOT / arm / "final.st")
        validate_batch(s, rows)
        return s["h"]

    base = get("teacher")
    ours = get("ours")
    peer = get("xy")
    head = read(["lm_head.weight"])["lm_head.weight"]
    other = Xylolabs().head()
    # Reconstruct decode logits at exactly the original batch dimensions.
    live_votes = torch.stack([(h.cuda() @ head.T).argmax(1).cpu() for h in states])
    votes = {}
    results = defaultdict(lambda: defaultdict(list))
    output = {}
    offset = 0
    for i, ((name, t), (start, n)) in enumerate(zip(rows, bounds, strict=True)):
        family = (
            "short"
            if i < 8
            else "structured"
            if i < 12
            else "greedy"
            if i < 20
            else "sample"
            if i < 28
            else "original-greedy"
            if i < 36
            else "original-sample"
        )
        sl = slice(offset + start - 1, offset + start + n - 1)
        if i < 20:
            answer = t[start:]
            assert torch.equal(live_votes[: len(answer), i], answer)
        if i < 12:
            full = slice(offset + start - 1, offset + len(t) - 1)
            votes[name] = {"generated": answer.tolist()}
            for tag, mat, w in [
                ("bf16", base, head),
                ("ours", ours, head),
                ("xy", peer, other),
            ]:
                probs = (mat[full] @ w.T).float().softmax(1)
                best = probs.argmax(1)
                mismatches = (best.cpu() != answer).nonzero().flatten().tolist()
                votes[name][tag] = {
                    "first_diff": mismatches[0] if mismatches else None,
                    "best": best.tolist(),
                    "prob": probs.max(1).values.tolist(),
                    "emitted_prob": probs.gather(1, answer.cuda()[:, None])
                    .flatten()
                    .tolist(),
                }
        offset += len(t)
        if not n:
            continue
        truth = t[start : start + n, None].cuda()
        p = (base[sl] @ head.T).float().log_softmax(-1)
        pred = p.argmax(1)
        pnll = -p.gather(1, truth).flatten()
        models = {"ours": (ours[sl], head), "xy": (peer[sl], other)}
        if i < 28:
            models["live"] = (states[:n, i].contiguous().cuda(), head)
        for k, (h, w) in models.items():
            q = (h @ w.T).float().log_softmax(-1)
            vote = q.argmax(1)

            kl = (p.exp() * (p - q)).sum(1)
            data = (
                torch.stack(
                    [
                        kl,
                        (vote == pred).float(),
                        pnll,
                        -q.gather(1, truth).flatten(),
                        (pred == truth[:, 0]).float(),
                        (vote == truth[:, 0]).float(),
                    ],
                    1,
                )
                .double()
                .cpu()
            )
            assert torch.isfinite(data).all()
            for key, a, b in [
                ("all", 0, n),
                ("first64", 0, 64),
                ("65-128", 64, 128),
                ("129+", 128, n),
            ]:
                x = data[a:b]
                if len(x):
                    results[family + "/" + key][k].append((name, x))
    for key, arms in results.items():
        output[key] = {}
        for k, parts in arms.items():
            d = torch.cat([x for _, x in parts])
            kl, top, pnl, qnl, bgold, cgold = d.mean(0).tolist()
            output[key][k] = {
                "tokens": len(d),
                "kl": kl,
                "top1": top,
                "bf16_ppl": math.exp(pnl),
                "ppl": math.exp(qnl),
                "teacher_hit": bgold,
                "candidate_hit": cgold,
                "examples": {
                    name: [len(x), float(x[:, 0].mean())] for name, x in parts
                },
            }
    (ROOT / "votes.json").write_text(json.dumps(votes, allow_nan=False))
    (ROOT / "report.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print("complete")


if __name__ == "__main__":
    main()
