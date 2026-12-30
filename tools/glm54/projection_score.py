"""Disjoint by window, overlapping by role. Score the same target IDs for every arm."""

import math
from collections import defaultdict

import torch
from batch_layout import clean_panel
from live_replay import panel


def selections(mode, rows):
    if mode == "screen":
        live, bounds, _ = panel()
    if mode == "dev":
        samples = torch.load("audit/matched.pt", weights_only=True)
        _, labels = clean_panel("dev")
    for i, (kind, ids) in enumerate(rows):
        pos = torch.arange(len(ids))
        if mode == "screen":
            if i < len(live):
                start, count = bounds[i]
                if i < 12 or i >= 28:
                    yield {}
                    continue
                yield {"fresh": (pos >= start) & (pos < start + count)}
            elif i < len(live) + 80:
                yield {"wiki": pos > 0}
            else:
                yield {"reply": pos >= 512}
        elif mode == "reason":
            a = ids.tolist().index(154841)
            b = ids.tolist().index(154842)
            yield {"reasoning": (pos > a) & (pos < b), "answer": pos > b}
        elif i < len(samples):
            s = samples[i]
            yield {
                "intact-answer": s["assistant"],
                "intact-observation": s["observation"],
            }
        else:
            label = labels[i - len(samples)]
            d = {
                "assistant": label <= 3,
                "calls": label == 3,
                "observation": label == 7,
            }
            if kind == "swe":
                d["swe"] = label <= 3
            yield d


def score(mode, rows, teacher, y, head, candidate):
    groups = defaultdict(list)
    offset = 0
    for i, ((kind, t), masks) in enumerate(
        zip(rows, selections(mode, rows), strict=True)
    ):
        if masks:
            parts = []
            for j in range(0, len(t) - 1, 512):
                end = min(j + 512, len(t) - 1)
                sl = slice(offset + j, offset + end)
                target = t[j + 1 : end + 1, None].cuda()
                p = (teacher[sl] @ head.T).float().log_softmax(-1)
                q = (y[sl] @ candidate.T).float().log_softmax(-1)
                parts.append(
                    torch.stack(
                        [
                            (p.exp() * (p - q)).sum(1),
                            (p.argmax(1) == q.argmax(1)).float(),
                            -p.gather(1, target).flatten(),
                            -q.gather(1, target).flatten(),
                        ],
                        1,
                    )
                )
            vals = torch.cat(parts).double().cpu()
            for k, m in masks.items():
                v = vals[m[1:]]
                if len(v):
                    groups[k].append([i, len(v), *v.sum(0).tolist()])
        offset += len(t)
    result = {}
    for k, data in groups.items():
        _, n, kl, agree, b, c = torch.tensor(data, dtype=torch.float64).sum(0).tolist()
        result[k] = {
            "tokens": int(n),
            "kl": kl / n,
            "top1": agree / n,
            "teacher_ppl": math.exp(b / n),
            "ppl": math.exp(c / n),
            "rows": data,
        }
    return result
