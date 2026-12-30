"""Optimistic static expert residency for sequential, batch-one playback."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    root = Path("audit")
    torch.set_num_threads(2)
    samples = torch.load(root / "matched.pt", weights_only=True)
    sizes = json.loads(Path("baseline4-inventory.json").read_text())["total"]
    size = sizes["routed_elements"] // 19200 * 2
    quant_layer = (sizes["aux_bytes"] + sizes["trellis_bytes"]) // 75
    masks = {
        k: torch.cat([s[k].roll(-1) for s in samples])
        for k in ("observation", "assistant")
    }
    masks["all"] = torch.ones_like(masks["assistant"])
    counts = {k: torch.zeros(75, 256, dtype=torch.long) for k in masks}
    for step in range(3, 106):
        i = step if step < 54 else step - 28
        with safe_open(root / "trace" / f"teacher{step}.st", framework="pt") as f:
            ids = f.get_tensor("ids")
            for key, mask in masks.items():
                counts[key][i - 3] += torch.bincount(ids[mask].flatten(), minlength=256)
    result = []
    for start in (62, 66, 70, 74):
        for cap in (337.98, 375.77, 431):
            fixed = sizes["native_bytes"] + (78 - start) * quant_layer
            slots = int((cap * 2**30 - fixed) // size)
            for key, c in counts.items():
                x = c[: start - 3].flatten()
                total = int(x.sum())
                assert total == int(masks[key].sum()) * 8 * (start - 3 + 28)
                hits = int(x.topk(slots).values.sum())
                d = {
                    "start": start,
                    "cap": cap,
                    "group": key,
                    "slots": slots,
                    "hit_rate": hits / total,
                    "gib_per_token": (total - hits)
                    * size
                    / 2**30
                    / int(masks[key].sum()),
                }
                result.append(d)
                if start == 70:
                    print(d)
    (root / "offload.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
