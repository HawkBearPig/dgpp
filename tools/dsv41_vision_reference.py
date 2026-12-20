#!/usr/bin/env python3
"""Compare dsv41_vision_check's BF16 rows with the trusted local 1214 reference.

Pass the original DeepSeek snapshot for the reference even when testing
an EXL3 pack. The input raster matches apps/dsv41_vision_check.cpp.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from safetensors import safe_open
import torch


def load_weights(root):
    files = defaultdict(list)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    for name, shard in index["weight_map"].items():
        if name.startswith(("vision.", "aligner.", "image_")):
            files[shard].append(name)
    weights = {}
    for shard, names in files.items():
        with safe_open(root / shard, framework="pt", device="cpu") as tensors:
            for name in names:
                weights[name] = tensors.get_tensor(name).cuda()
    return weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="trusted DeepSeek checkpoint containing inference/vision.py")
    parser.add_argument("width", type=int)
    parser.add_argument("height", type=int)
    parser.add_argument("rows", type=Path, help="BF16 output file from dsv41_vision_check")
    parser.add_argument("--solid-colors", action="store_true", help="check red, green and blue spans in order")
    args = parser.parse_args()
    sys.path.insert(0, str(args.snapshot / "inference"))
    from vision import Aligner, ViT

    config = json.loads((args.snapshot / "config.json").read_text())
    v = config["vision_config"]
    p, r = v["patch_size"], v["downsample_ratio"]
    if min(args.width, args.height) < p or args.width % p or args.height % p:
        parser.error(f"expected a processed grid with dimensions divisible by {p}")
    h, w = args.height // p, args.width // p
    rows, cols = (h + r - 1) // r, (w + r - 1) // r
    count = rows * (cols + 1) + 2
    dim = config["text_config"]["hidden_size"]
    inputs = ("red", "green", "blue") if args.solid_colors else ("ramp",)
    total = len(inputs) * count * dim
    if count > v["max_image_tokens"] or args.rows.stat().st_size != 2 * total:
        parser.error(f"expected a supported grid and {total} BF16 values")
    cfg = SimpleNamespace(vision_n_layers=v["num_hidden_layers"], vision_dim=v["hidden_size"],
                          vision_n_heads=v["num_attention_heads"], vision_inter_dim=v["intermediate_size"],
                          vision_patch_size=p, vision_rope_theta=v["rope_theta"], vision_downsample_ratio=r, dim=dim)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    tower, aligner = ViT(cfg), Aligner(cfg)
    weights = load_weights(args.snapshot)
    for module, prefix in ((tower, "vision."), (aligner, "aligner.")):
        module.load_state_dict({k[len(prefix):]: t for k, t in weights.items() if k.startswith(prefix)})

    spans = torch.from_file(str(args.rows), size=total, dtype=torch.bfloat16, device="cpu").view(-1, count, dim)
    for channel, label in enumerate(inputs):
        if args.solid_colors:
            patches = torch.full((h * w, 3, p, p), -1.)
            patches[:, channel] = 1.
        else:
            # image_processor.load_image normalizes CPU pixels before the
            # CUDA transfer. CUDA division by a scalar rounds byte 127
            # differently, including the gray border on padded images.
            rgb = (torch.arange(3 * h * w * p * p, device="cpu") * 73 + 11) % 251
            x = ((rgb.float() / 255 - 0.5) / 0.5).bfloat16().reshape(h, p, w, p, 3)
            patches = x.permute(0, 2, 4, 1, 3).reshape(-1, 3, p, p).cuda()
        expected = aligner(tower(patches, h, w), h, w)
        span = spans[channel].cuda()
        grid = span[1:-1].reshape(rows, cols + 1, dim)
        for name, actual in (("image_start", span[0]), ("image_end", span[-1]), ("image_newline", grid[:, -1])):
            if not torch.equal(actual.view(torch.int16), weights[name].expand_as(actual).view(torch.int16)):
                raise SystemExit(f"{name} differs from the checkpoint")
        actual = grid[:, :-1].reshape(-1, dim)
        different = (actual.view(torch.int16) != expected.view(torch.int16)).sum().item()
        if different:
            relative = (actual.float() - expected.float()).norm() / expected.float().norm()
            raise SystemExit(f"{label} {different}/{actual.numel()} BF16 projections differ, relative L2 {relative:.8g}")
        print(f"{label} {count} rows, projections and delimiters bitwise equal")


if __name__ == "__main__":
    main()
