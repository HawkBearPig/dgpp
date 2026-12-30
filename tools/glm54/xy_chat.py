"""Role and position breakdown for the matched empty and restored reasoning chat panels."""

import argparse
import json
from collections import defaultdict

import torch
from batch_layout import validate_batch
from model import read
from stream import load
from xy_reader import Xylolabs
from xy_reverse import ROOT
from xy_thought import matched


def groups(ids):
    markers = (ids >= 154820).nonzero().flatten()
    assert ids[markers].tolist() == [
        154822,
        154824,
        154826,
        154826,
        154827,
        154828,
        154841,
        154842,
    ]
    _, _, sys1, _, user, assistant, op, close = markers.tolist()
    pos = torch.arange(len(ids))
    regular = ids < 154820
    dist = pos - close
    assert dist[-1] >= 64
    masks = {
        "system": regular & (pos > sys1) & (pos < user),
        "user": regular & (pos > user) & (pos < assistant),
        "format": (~regular) & (pos > 0) & (pos < op),
        "think-tags": (pos == op) | (pos == close),
        "reasoning": (pos > op) & (pos < close),
        "answer": dist > 0,
    }
    assert torch.equal(sum(v.int() for v in masks.values()), (pos > 0).int())
    masks["all"] = pos > 0
    masks["open"] = pos == op
    masks["close"] = pos == close
    for n in [1, 16, 32, 64]:
        masks[f"first{n}"] = (dist > 0) & (dist <= n)
    for a, b in [(2, 16), (17, 32), (33, 64), (65, 128), (129, len(ids))]:
        masks[f"{a}-{b if a != 129 else 'end'}"] = (dist >= a) & (dist <= b)
    masks["after64"] = dist > 64
    return masks


@torch.inference_mode()
def main(mode):
    torch.backends.cuda.matmul.allow_tf32 = False
    text = torch.load(ROOT / "text.pt", weights_only=True)

    def get(name, expected):
        state = load(ROOT / name / "final.st")
        validate_batch(state, expected)
        return state["h"]

    if mode == "empty":
        rev = torch.load(ROOT / "reverse.pt", weights_only=True)
        cut = sum(len(t) for _, t in rev)
        base = get("text-teacher", text)
        ours = get("ours-reverse", rev + text)[cut:]
        xy = get("xy-reverse", rev + text)[cut:]
        rows = text[:40]
    else:
        rows = matched()
        base, ours, xy = [
            get("thought-" + arm, rows) for arm in ("teacher", "ours", "xy")
        ]
    head = read(["lm_head.weight"])["lm_head.weight"]
    peer = Xylolabs().head()
    out = defaultdict(list)
    start = 0
    for _, ids in rows:
        parts = []
        for a in range(0, len(ids) - 1, 512):
            b = min(len(ids) - 1, a + 512)
            sl = slice(start + a, start + b)
            truth = ids[a + 1 : b + 1, None].cuda()
            p = (base[sl] @ head.T).float().log_softmax(-1)
            token = p.argmax(1)
            fields = [-p.gather(1, truth).flatten()]
            for h, w in [(ours, head), (xy, peer)]:
                q = (h[sl] @ w.T).float().log_softmax(-1)
                kl = (p.exp() * (p - q)).sum(1)
                fields.extend(
                    [kl, (q.argmax(1) == token).float(), -q.gather(1, truth).flatten()]
                )
            parts.append(torch.stack(fields, dim=1))
        start += len(ids)
        values = torch.cat(parts).double().cpu()
        for k, mask in groups(ids).items():
            x = values[mask[1:]]
            out[k].append([len(x), *x.sum(0).tolist()])
    report = {}
    denom = torch.tensor(out["all"], dtype=torch.float64).sum(0)
    for key, records in out.items():
        arr = torch.tensor(records, dtype=torch.float64)
        n = arr[:, 0].sum()
        if not n:
            continue
        mean = arr.sum(0) / n
        report[key] = {
            "n": int(n),
            "ppl": mean[[1, 4, 7]].exp().tolist(),
            "kl": mean[[2, 5]].tolist(),
            "top1": mean[[3, 6]].tolist(),
            "share": (arr.sum(0)[[2, 5]] / denom[[2, 5]]).tolist(),
            "rows": records,
        }
    if mode == "empty":
        for arm, idx in [("ours", [0, 2, 3, 1, 4]), ("xy", [0, 5, 6, 1, 7])]:
            prior = json.loads((ROOT / (arm + "-reverse") / "chat.json").read_text())
            torch.testing.assert_close(
                torch.tensor(out["all"], dtype=torch.float64)[:, idx],
                torch.tensor([r["sums"] for r in prior["rows"]], dtype=torch.float64),
                rtol=1e-7,
                atol=1e-8,
            )
    (ROOT / f"chat-{mode}.json").write_text(json.dumps(report, allow_nan=False))
    print("verified", mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["empty", "restored"])
    main(p.parse_args().mode)
