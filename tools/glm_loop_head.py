#!/usr/bin/env python3
"""Build the GLM-5.4 English/code proposal head with global token IDs."""
import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def byte_decoder():
    # Invert ByteLevel's printable Unicode alphabet for bytes 0..255.
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    escaped = sorted(set(range(256)) - set(plain))
    return {**{b: b for b in plain}, **{256 + i: b for i, b in enumerate(escaped)}}


def shortlist(tok, size):
    model = tok["model"]
    if model["type"] != "BPE" or tok["decoder"]["type"] != "ByteLevel":
        raise ValueError("expected GLM byte-level BPE")
    vocab = model["vocab"]
    merged = ["".join(m if isinstance(m, list) else m.split(" ", 1)) for m in model["merges"]]
    required = {a["id"] for a in tok["added_tokens"]}
    required.update(vocab[t] for t in vocab.keys() - set(merged))
    # Digits, code delimiters, whitespace and Unicode punctuation/math
    # are often late merges. Preserve whole runs, including Markdown.
    decoder = byte_decoder()
    for token, idx in vocab.items():
        try:
            text = bytes(decoder[ord(c)] for c in token).decode()
        except (KeyError, UnicodeDecodeError):
            continue
        if all(c.isspace() or c.isascii() and c.isdigit() or
               unicodedata.category(c)[0] == "P" or unicodedata.category(c) in {"Sm", "Sc", "Sk"} or
               c in "|~^" for c in text):
            required.add(idx)
    if size < len(required) or size % 512:
        raise ValueError("need space for special IDs and alphabet, aligned to 128 rows x TP4")
    # Printable ASCII, whitespace and byte-level control escapes. Preserve
    # merge rank inside this group. All individual bytes remain available.
    ascii_bytes = set(map(chr, range(33, 127))) | set(map(chr, range(256, 289)))
    chosen = set(required)
    for t in merged:
        if len(chosen) == size:
            break
        if t in vocab and ascii_bytes.issuperset(t):
            chosen.add(vocab[t])
    if len(chosen) != size:
        raise ValueError(f"only {len(chosen)} English/code IDs available")
    return torch.tensor(sorted(chosen), dtype=torch.int32)


def unpack(top, ids):
    planes = top.get_slice("lm_head.weight.planes")
    scales = top.get_tensor("lm_head.weight.scale")
    if planes.get_shape() != [154880, 48, 8, 16] or scales.shape != (154880, 48):
        raise ValueError("unexpected head shape")
    result = torch.empty((len(ids), 6144), dtype=torch.bfloat16)
    # Match the unrotated signed 8-bit loader. Decode in bounded chunks.
    source = top.get_tensor("lm_head.weight.planes").numpy()
    for i in range(0, len(ids), 1024):
        idx = ids[i:i + 1024].long()
        p = source[idx.numpy()]
        codes = np.zeros((*p.shape[:2], 128), dtype=np.uint8)
        for bit in range(8):
            codes |= np.unpackbits(p[:, :, bit], axis=-1, bitorder="little") << bit
        w = (torch.from_numpy(codes).float() - 127) * scales[idx].float().unsqueeze(-1)
        result[i:i + len(idx)] = w.flatten(1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=65536)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ids = shortlist(json.loads((args.snapshot / "tokenizer.json").read_text()), args.size)
    with safe_open(args.snapshot / "top.safetensors", framework="pt") as top:
        head = unpack(top, ids)
    save_file({"draft_head": head, "d2t": ids}, args.output)
    print(f"{len(ids)} rows, {head.nbytes / 2**20:.1f} MiB BF16, global IDs in d2t")
