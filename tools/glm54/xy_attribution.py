"""Partition KL by BF16 surprise on exactly the positions scored in the comparison."""

import argparse
import json
import math

import torch
from batch_layout import validate_batch
from model import read
from stream import load
from xy_reader import Xylolabs
from xy_replay import AUDIT, ROOT, legacy


def stats(x):
    kl, top, actual = x.T
    # Publisher GGUF diagnostic uses a confident but wrong teacher on supplied text.
    rare = (top > math.log(0.5)) & (actual < math.log(0.001))
    return {
        "n": len(x),
        "mean": float(kl.mean()),
        "median": float(kl.median()),
        "over_one": float((kl > 1).double().mean()),
        "surprise_rate": float(rare.double().mean()),
        "surprise_kl_share": float(kl[rare].sum() / kl.sum()),
        "other_mean": float(kl[~rare].mean()),
    }


@torch.inference_mode()
def main(task):
    torch.backends.cuda.matmul.allow_tf32 = False
    if task == "dev":
        from batch_layout import clean_panel

        samples = torch.load(AUDIT / "matched.pt", weights_only=True)
        c, _ = clean_panel("dev")
        rows = [(s["kind"], s["ids"]) for s in samples] + c
        base = legacy("broad/source", rows)
        ours = legacy("streamed3", rows)
        groups = {
            f"matched-{role}": [s[role] for s in samples]
            for role in ("observation", "assistant")
        }
    else:
        rows = torch.load(ROOT / "reverse.pt", weights_only=True) + torch.load(
            ROOT / "text.pt", weights_only=True
        )
        base = torch.cat(
            [load(ROOT / f / "final.st")["h"] for f in ("teacher", "text-teacher")]
        )
        orig = load(ROOT / "ours-reverse/final.st")
        validate_batch(orig, rows)
        ours = orig["h"]
        groups = {}
    peer = load(ROOT / f"xy-{task}/final.st")
    validate_batch(peer, rows)
    original = read(["lm_head.weight"])["lm_head.weight"]
    head = Xylolabs().head()
    values = {"ours": {}, "xy": {}}
    start = 0
    for j, (_, ids) in enumerate(rows):
        if task == "dev":
            if j >= len(samples):
                break
            masks = {k: m[j] for k, m in groups.items()}
        else:
            key = (
                "wiki"
                if j < 80
                else "reply"
                if j < 123
                else "chat"
                if j < 163
                else "korean-code"
            )
            masks = {key: torch.arange(len(ids)) >= (512 if key == "reply" else 1)}
        for a in range(0, len(ids) - 1, 512):
            b = min(a + 512, len(ids) - 1)
            sl = slice(start + a, start + b)
            target = ids[a + 1 : b + 1, None].cuda()
            p = (base[sl] @ original.T).float().log_softmax(-1)
            top = p.max(1).values
            true = p.gather(1, target).flatten()
            for name, h, w in [("ours", ours, original), ("xy", peer["h"], head)]:
                q = (h[sl] @ w.T).float().log_softmax(-1)
                kl = (p.exp() * (p - q)).sum(1)
                rec = torch.stack([kl, top, true], dim=1)
                for key, m in masks.items():
                    values[name].setdefault(key, []).append(
                        rec[m[a + 1 : b + 1].cuda()]
                    )
        start += len(ids)
    for name, d in values.items():
        for key, parts in d.items():
            result = stats(torch.cat(parts).double())
            ref = json.loads((ROOT / f"{name}-{task}" / (key + ".json")).read_text())[
                "all"
            ]
            assert result["n"] == ref["tokens"] and math.isclose(
                result["mean"], ref["kl"][0], rel_tol=1e-6
            )
            d[key] = result
    (ROOT / f"surprise-{task}.json").write_text(
        json.dumps(values, indent=2, allow_nan=False)
    )
    print("verified", task, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["dev", "reverse"])
    main(p.parse_args().task)
