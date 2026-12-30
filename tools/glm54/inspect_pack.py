"""Check original native tensors, encoded matrix shapes and total storage."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def inspect(source, folder):
    recipe = json.loads((folder / "recipe.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = "model.language_model.layers."
    overview = {}
    counted = set()
    all_widths = Counter()
    total = Counter()
    for i in [-1, *range(78)]:
        path = folder / ("top.safetensors" if i == -1 else f"layer-{i:02d}.safetensors")
        sources = defaultdict(list)
        for key, shard in index.items():
            if (
                not key.startswith(prefix)
                if i == -1
                else key.startswith(prefix + str(i) + ".")
            ):
                if ".experts." in key:
                    counted.add(key)
                else:
                    sources[shard].append(key)
        totals = Counter()
        widths = Counter()
        with safe_open(path, framework="pt", device="cpu") as pack:
            expected = set()
            for shard, keys in sources.items():
                with safe_open(source / shard, framework="pt", device="cpu") as old:
                    for k in keys:
                        a, b = pack.get_tensor(k), old.get_tensor(k)
                        if a.dtype != b.dtype or not torch.equal(
                            a.reshape(-1).view(torch.uint8),
                            b.reshape(-1).view(torch.uint8),
                        ):
                            raise ValueError(k)
                        totals["native_tensors"] += 1
                        totals["native_bytes"] += a.nbytes
                        totals["native_elements"] += a.numel()
                        expected.add(k)
                        counted.add(k)
            if i >= 3:
                pairs = recipe["widths"][str(i)]
                assert len(pairs) == 256
                for e, (a, b) in enumerate(pairs):
                    assert all(v in (2.5, 3, 3.5, 4, 5) for v in (a, b))
                    widths[str(a) if a == b else f"{a}/{b}"] += 1
                    for side, k, n, bits in [
                        ("gate_up", 6144, 4096, a),
                        ("down", 2048, 6144, b),
                    ]:
                        base = f"mlp.experts.{e}.{side}."
                        for tag, dtype, shape in (
                            ("trellis", torch.int16, (k // 16, n // 16, 16 * bits)),
                            ("suh", torch.float16, (k,)),
                            ("svh", torch.float16, (n,)),
                            ("mul1", torch.int32, ()),
                        ):
                            name = base + tag
                            v = pack.get_tensor(name)
                            if v.dtype != dtype or tuple(v.shape) != shape:
                                raise ValueError(name)
                            if tag in ("suh", "svh"):
                                assert torch.isfinite(v).all()
                            expected.add(name)
                            totals[
                                "trellis_bytes" if tag == "trellis" else "aux_bytes"
                            ] += v.nbytes
                        totals["routed_elements"] += k * n
            assert set(pack.keys()) == expected
        totals["file_bytes"] = path.stat().st_size
        all_widths.update(widths)
        total.update(totals)
        overview[path.name] = {"sizes": dict(totals), "experts": dict(widths)}
        print(path.name, path.stat().st_size, flush=True)
    assert counted == {k for k in index if not k.startswith(prefix + "78.")}
    assert total["routed_elements"] == 724775731200
    assert sum(all_widths.values()) == 19200
    assert total["trellis_bytes"] == sum(
        (2 * a + b) * 6144 * 2048 / 8
        for pairs in recipe["widths"].values()
        for a, b in pairs
    )
    if recipe.get("selector") == "4bit-route-weighted-sse-3.55":
        assert all_widths == Counter({"3": 8640, "4": 10560})
    return {
        "files": overview,
        "total": dict(total),
        "experts": dict(all_widths),
        "weight_file_bits_per_element": 8
        * total["file_bytes"]
        / (total["routed_elements"] + total["native_elements"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, default=Path("bf16"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = inspect(args.source, args.folder)
    args.folder.with_name(args.folder.name + "-inventory.json").write_text(
        json.dumps(result, indent=2)
    )
