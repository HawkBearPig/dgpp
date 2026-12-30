"""Four-way GLM capacity estimates, excluding the optional MTP layer."""

import collections
import json
import struct
from pathlib import Path


def inventory(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    sizes = collections.Counter()
    names = set()
    for shard in sorted(root.glob("model-*.safetensors")):
        with shard.open("rb") as file:
            header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
        for key, value in header.items():
            if key == "__metadata__":
                continue
            assert key not in names and index["weight_map"][key] == shard.name
            names.add(key)
            start, end = value["data_offsets"]
            if ".layers.78." in key:
                group = "mtp"
            elif ".experts." in key:
                group = "experts"
                assert value["dtype"] == "BF16"
            elif key.startswith("model.visual."):
                group = "vision"
            else:
                group = "other"
            sizes[group] += end - start
    assert names == set(index["weight_map"])
    assert sum(sizes.values()) == index["metadata"]["total_size"]
    return sizes


def table(sizes):
    gib = 2**30
    # Per fused gate/up plus down, verified with the mul1 encoder.
    overhead = (9457668 + 4734980) - 3 * 6144 * 2048 * 3 // 8
    fixed = (sizes["other"] + sizes["vision"] + overhead * 75 * 256) / gib
    per_bit = sizes["experts"] / 16 / gib
    print("fixed", fixed, "GiB, routed GiB/bit", per_bit)
    for k in (1024, 768, 512, 256, 128, 64):
        for precision, latent in (("BF16", 1024), ("E4M3", 512 + 4 * 4)):
            cache = (
                (
                    k * 1024 * (78 * (latent + 128) + 21 * 256)
                    + 4 * 28 * 128 * (latent + 128)
                )
                / 4
                / gib
            )
            cap = 4 * (108 - cache) - 1
            print(
                k,
                precision,
                round(cache, 3),
                round(cap, 3),
                round((cap - fixed) / per_bit, 4),
            )


if __name__ == "__main__":
    sizes = inventory(Path("bf16"))
    print(sizes)
    table(sizes)
