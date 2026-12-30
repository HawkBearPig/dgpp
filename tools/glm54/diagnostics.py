"""Break down held-out agreement by role, depth and complete tool call."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from batch_layout import clean_panel, validate_batch
from model import read
from stream import load


def summarize(values):
    if not values.numel():
        return {"tokens": 0}
    kl, agree, confidence, teacher_hit, candidate_hit = values.unbind(1)
    return {
        "tokens": len(kl),
        "disagreements": int((agree == 0).sum()),
        "confident_misses": int(((agree == 0) & (confidence >= 0.90)).sum()),
        "bf16_hits": int(teacher_hit.sum()),
        "pack_hits": int(candidate_hit.sum()),
        "worst_one_percent": kl.topk(math.ceil(len(kl) / 100))
        .values.double()
        .mean()
        .item(),
        "kl": kl.double().mean().item(),
        "agreement": agree.double().mean().item(),
        "kl_quantiles": {
            str(q): torch.quantile(kl, q).item() for q in (0.5, 0.9, 0.99, 0.999)
        },
    }


def calls(tokens, labels, matches):
    start = None
    for j, (token, label) in enumerate(
        zip(tokens[1:].tolist(), labels[1:].tolist(), strict=True)
    ):
        if label != 3:
            start = None
        elif token == 154843:
            start = j
        elif token == 154844 and start is not None:
            yield (
                j + 1 - start,
                bool(matches[start : j + 1].all()),
                bool(matches[start + 1 : j].all()),
            )
            start = None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows, labels = clean_panel("test")
    states = [load(f / "final.st") for f in (Path("reference-v2-test"), args.folder)]
    for state in states:
        validate_batch(state, rows)
    head = read(["lm_head.weight"])["lm_head.weight"]
    records = []
    complete = []
    samples = []
    off = 0
    for (kind, tokens), label in zip(rows, labels, strict=True):
        batch = []
        for j in range(0, len(tokens) - 1, 512):
            sl = slice(off + j, off + min(j + 512, len(tokens) - 1))
            p, q = [
                F.log_softmax(F.linear(s["h"][sl], head).float(), dim=-1)
                for s in states
            ]
            top_p, teacher = p.max(1)
            candidate = q.argmax(1)
            target = tokens[j + 1 : j + 1 + len(teacher)].to(head.device)
            batch.append(
                torch.stack(
                    [
                        (p.exp() * (p - q)).sum(-1),
                        (teacher == candidate).float(),
                        top_p.exp(),
                        (teacher == target).float(),
                        (candidate == target).float(),
                    ],
                    dim=1,
                )
            )
        values = torch.cat(batch).cpu()
        complete.extend(calls(tokens, label, values[:, 1]))
        samples.append(
            {
                "kind": kind,
                "length": len(tokens),
                "ids_sha256": hashlib.sha256(
                    tokens.numpy().astype("<i4").tobytes()
                ).hexdigest(),
                "assistant": summarize(values[label[1:] <= 3]),
                "observation": summarize(values[label[1:] == 7]),
                "all": summarize(values),
            }
        )
        records.append(values)
        off += len(tokens)
    values = torch.cat(records)
    role = torch.cat([x[1:] for x in labels])
    depth = torch.cat([torch.arange(1, len(x)) for x in labels])
    report = {
        name: summarize(values[mask])
        for name, mask in [
            ("all", role >= 0),
            ("assistant", role <= 3),
            ("response", role == 1),
            ("reasoning", role == 2),
            ("call_tokens", role == 3),
            ("preamble", role == 4),
            ("system", role == 5),
            ("user", role == 6),
            ("observation", role == 7),
            ("boundary", role == 8),
            ("assistant_first_2048", (role <= 3) & (depth < 2048)),
            ("assistant_later", (role <= 3) & (depth >= 2048)),
        ]
    }
    report["windows"] = samples
    report["complete_calls"] = {
        "count": len(complete),
        "body_matches": sum(b for _, _, b in complete),
        "matches": sum(a for _, a, _ in complete),
        "tokens": sum(n for n, _, _ in complete),
    }
    for key, filename in [
        ("all", "metrics"),
        ("assistant", "assistant"),
        ("observation", "observation"),
    ]:
        ref = json.loads((args.folder / (filename + ".json")).read_text())["all"]
        assert ref["tokens"] == report[key]["tokens"]
        for name in ("kl", "agreement"):
            assert abs(ref[name][0] - report[key][name]) < 1e-6
    (args.folder / "details.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(args.folder, report["complete_calls"], flush=True)


if __name__ == "__main__":
    main()
