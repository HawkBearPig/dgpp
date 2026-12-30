"""Validate every calibration row against the native Transformers tokenizer."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import torch
from calibration import source_rows
from native_calibration import parse
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    short, long, src = source_rows(args.archive)
    data = torch.load(args.candidate, weights_only=True)
    assert data["random_short"] == list(range(664, 720))
    rng = torch.Generator().manual_seed(0)
    for key, panel in [("short", short), ("long", long["ids"])]:
        counts = Counter()
        sha = hashlib.sha256()
        texts = src.decode_batch(panel.tolist(), skip_special_tokens=False)
        for i, (text, row) in enumerate(zip(texts, data[key], strict=True)):
            if key == "short" and 664 <= i < 720:
                ids = torch.randint(len(tok), (2048,), generator=rng).tolist()
                counts["random_rows"] += 1
            elif text.startswith("System<ctrl0>"):
                messages, tools, tail = parse(text, counts)
                ids = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    add_generation_prompt=False,
                    return_dict=False,
                )
                if tail:
                    assert ids[-1] == tok.convert_tokens_to_ids(tail)
                    ids = ids[:-1]
                counts["chat_rows"] += 1
                assert ids[:3] == [154822, 154824, 154826]
            else:
                body = (
                    text.replace("<ctrl100>", "")
                    .replace("<bos>", "[gMASK]<sop>")
                    .replace("<eos>", "<|endoftext|>")
                )
                ids = tok.encode(body, add_special_tokens=False)
                counts["plain_rows"] += 1
            if ids != row.tolist():
                raise ValueError(f"Token mismatch in {key} row {i}")
            counts["tokens"] += len(ids)
            sha.update(len(ids).to_bytes(4, "little"))
            sha.update(row.numpy().astype("<i4").tobytes())
        print(key, counts, sha.hexdigest(), flush=True)


if __name__ == "__main__":
    main()
