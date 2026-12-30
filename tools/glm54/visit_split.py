"""Separate observation KL at direct layer-53 routes and all other target positions."""

import json

import torch
from compare import compare
from model import DEVICE
from visit_causality import ROOT, read


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = torch.load("audit/matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    lengths = [len(t) for _, t in rows]
    experts = torch.tensor(json.loads((ROOT / "fit.json").read_text())["experts"])
    ref = read(ROOT / "out-BB.st", "h").to(DEVICE)
    report = {}
    for arm, step in [("SB", 53), ("BS", 81)]:
        hits = torch.isin(read(f"audit/trace/teacher{step}.st", "ids"), experts).any(-1)
        masks = [
            s["observation"] & ix.roll(1)
            for ix, s in zip(hits.split(lengths), samples, strict=True)
        ]
        assert all(not m[0] for m in masks)
        path = ROOT / f"{arm}-direct.json"
        compare(rows, ref, read(ROOT / f"out-{arm}.st", "h").to(DEVICE), path, masks)

        def sums(path):
            return torch.tensor(
                [r["sums"] for r in json.loads(path.read_text())["rows"]],
                dtype=torch.float64,
            ).sum(0)

        direct = sums(path)
        total = sums(ROOT / f"{arm}-native-observation.json")
        assert (
            direct[0]
            == (hits & torch.cat([s["observation"].roll(-1) for s in samples])).sum()
        )
        report[arm] = {}
        for key, stats in [("direct", direct), ("indirect", total - direct)]:
            n, kl, agree, _, _ = stats.tolist()
            report[arm][key] = {
                "targets": int(n),
                "kl": kl / n,
                "agreement": agree / n,
                "kl_mass": kl / float(total[1]),
            }
    (ROOT / "split.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
