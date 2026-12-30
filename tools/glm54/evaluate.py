"""Evaluate one finished pack against the BF16 teacher on the same prefixes."""

import argparse
import json
from pathlib import Path

import torch
from batch_layout import check_observation, clean_panel, validate_batch
from compare import compare
from model import PREFIX, read
from pack import Pack, digest
from stream import load, run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--loop-math", choices=("native", "fp32", "fp32-row"))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = args.folder / "SHA256SUMS"
    entries = {
        name: sha
        for sha, name in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    assert set(entries) == {
        p.name for p in args.folder.iterdir() if p.name != "SHA256SUMS"
    }
    for name, checksum in entries.items():
        if digest(args.folder / name) != checksum:
            raise ValueError(f"Corrupt payload {name}")
    recipe = json.loads((args.folder / "recipe.json").read_text())
    assert recipe["format"] == "glm54-exl3-1"
    # The common reference driver uses the original top tensors for both
    # streams. Require bit-exact equality for every text tensor it uses.
    top = load(args.folder / "top.safetensors")
    keys = [PREFIX + "embed_tokens.weight", PREFIX + "norm.weight", "lm_head.weight"]
    keys.extend(
        f"loop_region_gate_1_{i}.{name}"
        for i in range(2)
        for name in ("weight", "bias")
    )
    for k, v in read(keys).items():
        assert top[k].dtype == v.dtype and torch.equal(top[k], v)
    del top
    rows, labels = clean_panel(args.split)
    reference = Path("reference-v2-" + args.split)
    if not (reference / "final.st").exists():
        run(rows, reference)
    saved = load(reference / "final.st")
    validate_batch(saved, rows)
    mode = args.loop_math or recipe.get("loop_math", "native")
    out = args.folder.with_name(
        args.folder.name
        + "-v2-"
        + mode
        + "-"
        + args.split
        + ("-fp8" if args.fp8 else "-bf16")
    )
    actual = run(
        rows,
        out,
        packed=Pack(args.folder),
        loop_math=mode,
        fp8_from=0 if args.fp8 else None,
    )
    compare(rows, saved["h"], actual, out / "metrics.json")
    masks = [label <= 3 for label in labels]
    compare(rows, saved["h"], actual, out / "assistant.json", masks)
    path = out / "observation.json"
    compare(rows, saved["h"], actual, path, [label == 7 for label in labels])
    check_observation(json.loads(path.read_text()))


if __name__ == "__main__":
    main()
