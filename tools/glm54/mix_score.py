"""Full-vocabulary teacher-forced comparison on eligible GLM targets."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from batch_layout import clean_panel, validate_batch
from build_mix import shingles

ROOT = Path("mix7/eval")
from mix_holdout import mask_overlap
from thinking_coverage import modes


def dev():
    from projection_replay import panels
    from stream import load

    base, reason = panels("dev"), panels("reason")
    rows = base[0] + reason[0]
    _, labels = clean_panel("dev")
    samples = torch.load("audit/matched.pt", weights_only=True)
    seen = set()
    for _, _, _, t in torch.load("mix7/cal.pt", weights_only=True)["rows"]:
        seen.update(shingles(t))
    masks = []
    for j, (_, ids) in enumerate(rows):
        live = torch.tensor([m == "thinking" for m in modes(ids.tolist())])
        a = {}
        if j < len(samples):
            a["post_tool"] = samples[j]["assistant"]
        elif j < 69:
            l = labels[j - len(samples)]
            a["assistant"] = l <= 3
            a["calls"] = l == 3
        else:
            pos = torch.arange(len(ids))
            b = ids.tolist().index(154842)
            a["reasoning"] = (pos > ids.tolist().index(154841)) & (pos < b)
            a["answer"] = pos > b
        used = mask_overlap(ids, seen)
        for v in a.values():
            v[0] = False
            if (v & ~live).any():
                v.zero_()
            v[used] = False
        masks.append(a)
    y = load(ROOT / "dev/final.st")
    validate_batch(y, rows)
    return rows, masks, [torch.cat([base[k], reason[k]]) for k in [2, 3]] + [y["h"]]


def hold():
    from stream import load

    panel = torch.load(ROOT / "hold.pt", weights_only=True)
    rows = panel["rows"]
    states = []
    for name in ("bf16", "original", "v2"):
        data = load(ROOT / name / "final.st")
        validate_batch(data, rows)
        states.append(data["h"])
    masks = []
    for (_, ids), l, live, g in zip(
        rows, panel["labels"], panel["eligible"], panel["groups"], strict=True
    ):
        pos = torch.arange(len(ids))
        a = {g: live}
        if g in ("swe", "agent", "terminal"):
            a["sessions"] = live
            a["sessions_reasoning"] = live & (l == 2)
            a["sessions_answer"] = live & (l == 1)
            a["sessions_calls"] = live & (l == 3)
        if g in ("swe", "agent", "common"):
            a[g + "_calls"] = live & (l == 3)
        if g in ("agent", "swe"):
            after = torch.zeros_like(live)
            post = False
            for j, z in enumerate(ids.tolist()):
                if z in [154826, 154827, 154829]:
                    post = z == 154829
                after[j] = post
            a["after_tool"] = live & after
            a["arguments"] = (
                live
                & (l == 3)
                & ((ids == 154849).int().cumsum(0) > (ids == 154850).int().cumsum(0))
                & (ids != 154849)
            )
        if g == "long":
            for left, right in [(0, 2048), (2048, 8192), (8192, 16384)]:
                a[f"long_{left}"] = live & (pos >= left) & (pos < right)
        masks.append(a)
    return rows, masks, states


def scores(ids, states, heads, keep):
    result = []
    for pos in keep.nonzero().flatten().cuda().split(512):
        assert int(pos.min()) > 0
        truth = ids.cuda()[pos, None]
        p, q, r = [
            (h[pos - 1] @ w.T).float().log_softmax(-1)
            for h, w in zip(states, heads, strict=True)
        ]
        teacher = p.argmax(1)
        prob = p.exp()
        values = [-p.gather(1, truth).flatten(), p.max(1).values >= math.log(0.9)]
        for a in [q, r]:
            values.extend(
                [
                    (prob * (p - a)).sum(1),
                    teacher == a.argmax(1),
                    -a.gather(1, truth).flatten(),
                ]
            )
        result.append(torch.stack(values, 1).cpu().double())
        del p, q, r, prob, values
    z = torch.cat(result)
    assert torch.isfinite(z).all()
    return z


def calls(ids, mask, agree):
    start = None
    out = []
    for j, t in enumerate(ids.tolist()):
        if t == 154843:
            start = j
        if t == 154844 and start is not None:
            if j > start + 1 and mask[start : j + 1].all():
                z = agree[start : j + 1]
                out.append(
                    [1, *z[1:-1].all(0).int().tolist(), *z.all(0).int().tolist()]
                )
            start = None
    return out


def paired(rows, f):
    a = np.array(rows, dtype=np.float64)
    ix = np.random.default_rng(54).integers(len(a), size=(5000, len(a)))
    return np.quantile(f(a[ix].sum(1).T), [0.025, 0.975]).tolist()


def summarize(items):
    matrices = [x.numpy() for x in items]
    z = np.concatenate(matrices)
    sums = [[len(a), a[:, 2].sum(), a[:, 5].sum()] for a in matrices]
    out = {
        "rows": len(items),
        "tokens": len(z),
        "teacher_ppl": math.exp(z[:, 0].mean()),
    }
    for tag, k in [("original", 2), ("v2", 5)]:
        kl = z[:, k]
        n = math.ceil(len(kl) / 100)
        miss = z[:, k + 1] == 0
        out[tag] = {
            "kl": kl.mean(),
            "top1": 1 - miss.mean(),
            "ppl": math.exp(z[:, k + 2].mean()),
            "median": np.median(kl),
            "p99": np.quantile(kl, 0.99),
            "tail": np.partition(kl, -n)[-n:].mean(),
            "miss": int(miss.sum()),
            "confident": int((miss & (z[:, 1] > 0)).sum()),
        }
    out["change"] = 100 * (out["v2"]["kl"] / out["original"]["kl"] - 1)
    out["ci"] = paired(sums, lambda v: 100 * (v[2] / v[1] - 1))
    out["improved"] = sum(int(b < a) for _, a, b in sums)
    return out


def depth():
    from mix_forward import DEPTH
    from stream import load

    out = {}
    for step in DEPTH:
        teacher, base, new = [
            load(ROOT / name / f"depth{step}.st") for name in ("bf16", "original", "v2")
        ]
        t = teacher["h"].float()
        out[step] = []
        for m in (base, new):
            assert torch.equal(m["pos"], teacher["pos"])
            out[step].append(
                ((m["h"].float() - t).norm(dim=1) / t.norm(dim=1)).quantile(0.5).item()
            )
    return out


@torch.inference_mode()
def main(mode):
    from mix_eval import check
    from model import read

    torch.set_num_threads(1)
    pack = check()
    rows, masks, states = dev() if mode == "dev" else hold()
    head = read(["lm_head.weight"])["lm_head.weight"]
    heads = [head, head, pack.head()]
    offset = 0
    groups = defaultdict(list)
    matches = defaultdict(list)
    for i, ((_, ids), selections) in enumerate(zip(rows, masks, strict=True)):
        sl = slice(offset, offset + len(ids))
        offset += len(ids)
        keep = torch.stack(list(selections.values())).any(0)
        if not keep.any():
            continue
        z = scores(ids, [h[sl] for h in states], heads, keep)
        agree = torch.zeros(len(ids), 2, dtype=torch.bool)
        agree[keep] = z[:, [3, 6]].bool()
        for k, m in selections.items():
            if not m.any():
                continue
            groups[k].append(z[m[keep]])
            if k.endswith("calls"):
                c = calls(ids, m, agree)
                if c:
                    matches[k].append(np.sum(c, axis=0).tolist())
        if i % 10 == 0:
            print(i, len(rows), flush=True)
    assert all(len(h) == offset for h in states)
    summary = {k: summarize(v) for k, v in groups.items()}
    for k, v in matches.items():
        summary[k]["whole"] = np.sum(v, axis=0).tolist()
        summary[k]["whole_ci"] = paired(v, lambda x: 100 * (x[4] - x[3]) / x[0])
    report = {"metrics": summary, "depth": depth() if mode == "hold" else {}}
    (ROOT / (mode + "-results.json")).write_text(
        json.dumps(report, allow_nan=False, indent=2)
    )
    for k, v in summary.items():
        print(k, v["tokens"], v["original"]["kl"], v["v2"]["kl"], v["change"], v["ci"])
    print("complete", mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dev", "hold"])
    main(p.parse_args().mode)
