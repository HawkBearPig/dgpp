"""Locate divergence inside supplied output and at the transition to generation."""

import json

import torch
from batch_layout import clean_panel, validate_batch
from model import read
from stream import load
from xy_reader import Xylolabs
from xy_replay import AUDIT, ROOT, legacy


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = torch.load(AUDIT / "matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples] + clean_panel("dev")[0]
    base = legacy("broad/source", rows)
    ours = legacy("streamed3", rows)
    peer = load(ROOT / "xy-dev/final.st")
    validate_batch(peer, rows)
    head = read(["lm_head.weight"])["lm_head.weight"]
    other = Xylolabs().head()
    data = {}
    start = 0
    for sample in samples:
        ids = sample["ids"]
        boundary = int((ids == 154828).nonzero().flatten()[-1])
        assert ids[boundary - 1] == 154846
        pos = torch.arange(len(ids))
        for name, mask in {
            "supplied": sample["observation"] & (ids < 154820),
            "role": pos == boundary,
            "next16": (pos > boundary) & (pos <= boundary + 16),
            "later": pos > boundary + 16,
            "scored": sample["assistant"],
        }.items():
            for ix in mask.nonzero().flatten().split(512):
                if not len(ix):
                    continue
                sel = ix.cuda() + start - 1
                y = ids[ix].cuda()
                p = (base[sel] @ head.T).float().log_softmax(-1)
                top, token = p.max(1)
                truth = p.gather(1, y[:, None]).flatten()
                fields = [
                    -truth,
                    -(p.exp() * p).sum(1),
                    top.exp(),
                    (token == y).float(),
                    (token >= 154820).float(),
                    ((top.exp() > 0.5) & (truth.exp() < 0.001)).float(),
                ]
                for h, w in [(ours, head), (peer["h"], other)]:
                    q = (h[sel] @ w.T).float().log_softmax(-1)
                    fields.extend(
                        [
                            (p.exp() * (p - q)).sum(1),
                            (q.argmax(1) == token).float(),
                            -q.gather(1, y[:, None]).flatten(),
                        ]
                    )
                data.setdefault(name, []).append(torch.stack(fields, dim=1))
        start += len(ids)
    keys = [
        "nll",
        "entropy",
        "confidence",
        "accuracy",
        "special",
        "surprised",
        "ours_kl",
        "ours_agreement",
        "ours_nll",
        "xy_kl",
        "xy_agreement",
        "xy_nll",
    ]
    report = {}
    for name, parts in data.items():
        x = torch.cat(parts).double()
        report[name] = {"n": len(x), **dict(zip(keys, x.mean(0).tolist(), strict=True))}
    print(report, flush=True)
    (ROOT / "positions.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
