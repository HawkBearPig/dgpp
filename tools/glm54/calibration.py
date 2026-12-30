"""Retokenize the archived Ergo v2 training windows without importing any held-out rows."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer


def digest(ids):
    return hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()


def tool(m):
    try:
        call = json.loads(m[1])
        args = call["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        result = "<tool_call>" + call["name"]
        for key, value in args.items():
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            result += f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
        return result + "</tool_call>"
    except (ValueError, TypeError, AttributeError, KeyError):
        return "<tool_call>" + m[1] + "</tool_call>"


def translate(text):
    text = re.sub(r"<ctrl3>(.*?)<ctrl4>", tool, text, flags=re.DOTALL)
    for role, tag in [
        ("System", "system"),
        ("User", "user"),
        ("Assistant", "assistant"),
        ("CodeExecutor", "observation"),
    ]:
        text = text.replace(role + "<ctrl0>", "<|" + tag + "|>")
    for tag, replacement in [
        ("<ctrl100>\n", ""),
        ("<ctrl100>", ""),
        ("<bos>", "[gMASK]<sop>"),
        ("<ctrl1>", "<think>"),
        ("<ctrl2>", "</think>"),
        ("<ctrl3>", "<tool_call>"),
        ("<ctrl4>", "</tool_call>"),
    ]:
        text = text.replace(tag, replacement)
    if text.startswith("<|system|>"):
        text = "[gMASK]<sop><|system|>Reasoning Effort: Max" + text
    return text


def source_rows(archive):
    prev = archive / "review_20261211"
    study = archive / "v3_20261212"

    def read(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    short = torch.cat(
        [
            read(prev / "pod_archive/workspace/wide/cal_ids.pt")["ids"][:720].long(),
            read(prev / "extra_clean.pt")["cal"].long(),
        ]
    )
    long = read(study / "longcal.pt")
    assert (
        digest(short)
        == "7524e2cf7b1946c5a7c055f427e2b1de39f8b34fdb563a43a8c6857be985f9ff"
    )
    assert (
        digest(long["ids"])
        == "912c4bb308ca2a44e786556f4b06ea5eed28ef42d84b7ccc05e619d1ed1282b5"
    )
    assert (
        digest(torch.cat((short.flatten(), long["ids"].flatten())))
        == "6841e22889036f599f213f3b8ef78377976d03e814aa672638ca7632cca635a4"
    )
    src = Tokenizer.from_file(str(study / "Ergo-EXL3-3.08bpw-v2/tokenizer.json"))
    return short, long, src


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    short, long, src = source_rows(args.archive)
    dst = Tokenizer.from_file(args.tokenizer)
    panels = []
    for ids in (short, long["ids"]):
        text = src.decode_batch(ids.tolist(), skip_special_tokens=False)
        encoded = dst.encode_batch(
            [translate(s) for s in text], add_special_tokens=False
        )
        # Preserve the start of each original row. Fill short tails from the next
        # calibration row, never from development or reserve.
        rows = []
        for i, row in enumerate(encoded):
            tokens = row.ids
            j = i
            while len(tokens) < ids.size(1):
                j = (j + 1) % len(encoded)
                tokens.extend(encoded[j].ids)
            rows.append(tokens[: ids.size(1)])
        out = torch.tensor(rows)
        print(
            out.shape,
            digest(out),
            sum(len(r.ids) < ids.size(1) for r in encoded),
            "filled",
            flush=True,
        )
        panels.append(out)
    torch.save(
        {"short": panels[0], "long": panels[1], "kinds": long["kinds"]}, args.output
    )


if __name__ == "__main__":
    main()
