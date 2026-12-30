"""Independently score shifted targets in saved original-prefix development runs."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

DIR = Path("audit/context-comparison")


@torch.inference_mode()
def main():
    samples = torch.load("audit/matched.pt", weights_only=True)
    runs = [
        load_file(DIR / k / "final.st", device="cuda:0") for k in ["bf16", "candidate"]
    ]
    keys = json.loads(Path("bf16/model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(Path("bf16") / keys["lm_head.weight"], framework="pt") as f:
        head = f.get_tensor("lm_head.weight").cuda()
    with safe_open("baseline4/top.safetensors", framework="pt") as f:
        assert torch.equal(head, f.get_tensor("lm_head.weight").cuda())
    groups = {}
    off = 0
    for s in samples:
        ids = s["ids"]
        n = len(ids)
        for run in runs:
            assert torch.equal(ids, run["ids"][off : off + n].cpu())
        assert not (s["assistant"] & s["observation"]).any()
        marker = int((ids == 154828).nonzero()[-1])
        start = int((ids == 154829).nonzero()[-1])
        assert start < marker
        assert (ids[start + 1] == 154845) and (ids[marker - 1] == 154846)
        selected = (s["assistant"] | s["observation"]).nonzero().flatten()
        assert all(int(i) > start and int(i) != marker for i in selected)
        assert torch.equal(s["assistant"][selected], selected > marker)
        for idx in selected.split(128):
            # The hidden row ending at t-1 is scored against token t.
            label = ids[idx].cuda()
            a, b = [
                F.linear(run["h"][off + idx.cuda() - 1], head).double() for run in runs
            ]
            lp, lq = a.log_softmax(-1), b.log_softmax(-1)
            kl = F.kl_div(lq, lp, log_target=True, reduction="none").sum(-1)
            agree = a.argmax(1) == b.argmax(1)
            v = torch.stack(
                (
                    kl,
                    agree.double(),
                    F.cross_entropy(a, label, reduction="none"),
                    F.cross_entropy(b, label, reduction="none"),
                    a.std(1),
                    b.std(1),
                ),
                dim=1,
            ).cpu()
            for k, mask in [
                ("assistant", idx > marker),
                ("observation", idx < marker),
                ("content_only", (idx < marker) & (ids[idx] < 154820)),
                ("first16", (idx > marker) & (idx <= marker + 16)),
                ("later", idx > marker + 16),
            ]:
                groups.setdefault(k, []).append(v[mask])
        off += n
    result = {}
    for k, values in groups.items():
        data = torch.cat(values)
        kl, agree, p, q, a, b = data.mean(0).tolist()
        result[k] = {
            "tokens": len(data),
            "kl": kl,
            "agreement": agree,
            "nll": p,
            "pack_nll": q,
            "logit_std": a,
            "pack_logit_std": b,
        }
        if k in ["assistant", "observation"]:
            saved = json.loads((DIR / f"full-{k}.json").read_text())["all"]
            assert saved["tokens"] == len(data)
            assert (
                abs(saved["kl"][0] - kl) < 1e-5
                and abs(saved["agreement"][0] - agree) < 1e-8
            )
    print(result)
    (DIR / "recheck.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
