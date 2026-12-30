"""Audit GLM EXL3 published tensor metadata without loading model weights."""

import argparse
import json
from collections import Counter
from pathlib import Path


def inspect(root, author):
    def read(name):
        return json.loads((root / f"{author}-{name}.json").read_text())

    index = read("model.safetensors.index")
    files = index["weight_map"]
    config = read("quantization_config")
    storage = config["tensor_storage"]
    widths = {}
    for layer in range(3, 78):
        counts = Counter()
        for expert in range(256):
            bits = []
            for projection in ("gate", "up", "down"):
                key = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}_proj"
                spec = storage[key]
                tensors = spec["stored_tensors"]
                trellis = tensors[key + ".trellis"]
                width = trellis["n_bytes"] * 8 / (6144 * 2048)
                if (
                    width != spec["bits_per_weight"]
                    or not files.keys() >= tensors.keys()
                ):
                    raise ValueError(f"Inconsistent index or width for {key}")
                bits.append(width)
            counts[tuple(bits)] += 1
        widths[layer] = counts
    runs = []
    for layer, counts in widths.items():
        distribution = {"/".join(map(str, k)): v for k, v in counts.items()}
        if runs and runs[-1]["widths"] == distribution:
            runs[-1]["last"] = layer
        else:
            runs.append({"first": layer, "last": layer, "widths": distribution})
    return {
        "index_gib": index["metadata"]["total_size"] / 2**30,
        "vision_keys": sum("model.visual." in k for k in files),
        "mtp_keys": sum(".layers.78." in k for k in files),
        "head": storage["lm_head"]["bits_per_weight"],
        "calibration": config["calibration"],
        "routed_bpw": sum(
            sum(k) * v for counts in widths.values() for k, v in counts.items()
        )
        / (19200 * 3),
        "regions": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                name: inspect(args.root, name)
                for name in ("Xylolabs", "0xSero", "cfkydev")
            },
            indent=2,
        )
    )
