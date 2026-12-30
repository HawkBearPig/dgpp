"""Optimistic expert coverage under fixed storage limits on development traces."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    torch.set_num_threads(2)
    root = Path("audit")
    samples = torch.load(root / "matched.pt", weights_only=True)
    obs = torch.cat([s["observation"].roll(-1) for s in samples])
    prefix = torch.cat(
        [
            torch.arange(len(s["ids"])) < s["observation"].nonzero()[-1].item()
            for s in samples
        ]
    )
    inventory = json.loads(Path("baseline4-inventory.json").read_text())["total"]
    native = inventory["native_bytes"]
    params = inventory["routed_elements"] // 19200
    aux = inventory["aux_bytes"] // 19200
    bf16 = params * 2
    results = {}
    for label, mask in [("observations", obs), ("prefix", prefix)]:
        counts = torch.zeros(75, 256, dtype=torch.long)
        mass = torch.zeros(75, 256, dtype=torch.float64)
        for step in range(3, 106):
            physical = step if step < 54 else step - 28
            with safe_open(root / "trace" / f"teacher{step}.st", framework="pt") as f:
                ids = f.get_tensor("ids")[mask].flatten()
                w = f.get_tensor("w")[mask].flatten()
                counts[physical - 3] += torch.bincount(ids, minlength=256)
                mass[physical - 3] += torch.bincount(
                    ids, weights=w.double(), minlength=256
                )
        active = int((counts > 0).sum())
        total = int(counts.sum())
        assert total == int(mask.sum()) * 103 * 8
        result = {
            "active": active,
            "min_per_layer": int((counts > 0).sum(1).min()),
            "routes": total,
            "positions": int(mask.sum()),
            "active_bf16_gib": (native + bf16 * active) / 2**30,
            "plans": [],
        }
        for cap in [337.98, 375.77, 431]:
            for bits in [2, 3, 4]:
                small = params * bits // 8 + aux
                n = int((cap * 2**30 - native - small * 19200) // (bf16 - small))
                if n < 0:
                    continue
                result["plans"].append(
                    {
                        "cap": cap,
                        "other_bits": bits,
                        "protected": n,
                        "max_route_fraction": float(
                            counts.flatten().topk(n).values.sum()
                        )
                        / total,
                        "max_weight_fraction": float(
                            mass.flatten().topk(n).values.sum() / mass.sum()
                        ),
                    }
                )
        results[label] = result
        print(label, result, flush=True)
    (root / "coverage.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
