"""Check for changes before the first possible expert effect within each session."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path("audit/visit53")


def read(path, key):
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def affected_after(hit, lengths):
    return torch.cat([group.cumsum(0) > 0 for group in hit.split(lengths)])


def main():
    torch.set_num_threads(3)
    samples = torch.load("audit/matched.pt", weights_only=True)
    lengths = [len(s["ids"]) for s in samples]
    ids = torch.cat([s["ids"] for s in samples])
    masks = {
        k: torch.cat([s[k].roll(-1) for s in samples])
        for k in ("observation", "assistant")
    }
    masks["all"] = torch.ones_like(ids, dtype=torch.bool)
    experts = torch.tensor(json.loads((ROOT / "fit.json").read_text())["experts"])
    affected = {
        i: torch.isin(read(f"audit/trace/teacher{i}.st", "ids"), experts).any(-1)
        for i in (53, 81)
    }
    base = read(ROOT / "out-BB.st", "h")
    report = {}
    for arm in ("SB", "BS", "SS", "UU", "RR", "AA", "XX"):
        first = (
            affected[53] if arm[0] != "B" else torch.zeros_like(ids, dtype=torch.bool)
        )
        second = (
            affected[81] if arm[1] != "B" else torch.zeros_like(ids, dtype=torch.bool)
        )
        direct = first | second
        after = affected_after(direct, lengths)
        file = ROOT / f"out-{arm}.st"
        assert torch.equal(read(file, "ids"), ids)
        assert read(file, "lengths").tolist() == lengths
        y = read(file, "h")
        changed = torch.cat(
            [
                (p != q).any(-1)
                for p, q in zip(base.split(4096), y.split(4096), strict=True)
            ]
        )
        stats = {}
        for role, mask in masks.items():
            stats[role] = {
                "targets": int(mask.sum()),
                "before": int((mask & ~after).sum()),
                "changed_before": int((mask & ~after & changed).sum()),
                "teacher_hit": int((mask & direct).sum()),
                "changed": int((mask & changed).sum()),
                "changed_without_teacher_hit": int((mask & changed & ~direct).sum()),
            }
        report[arm] = stats
        print(arm, stats, flush=True)
        assert not (changed & ~after).any()
    (ROOT / "causality.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
