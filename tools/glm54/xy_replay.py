"""Evaluate both complete text packs against a common BF16 reference, by target role."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from batch_layout import clean_panel, validate_batch
from compare import compare
from pack import Pack, digest
from stream import load, run
from xy_reader import Xylolabs
from xy_reverse import ROOT

AUDIT = Path("audit")
OURS = Path("baseline4")


def check_original(name, path):
    prev = json.loads((AUDIT / "streamed3" / f"{name}.json").read_text())
    cur = json.loads(path.read_text())
    for old, new in zip(prev["rows"], cur["rows"], strict=True):
        assert (old["kind"], old["length"]) == (new["kind"], new["length"])
        np.testing.assert_allclose(old["sums"], new["sums"], rtol=1e-7, atol=1e-8)


def legacy(directory, rows):
    # These original captures predate lengths in final.st. Check ordered IDs,
    # plus all five original per-window score sums in check_original.
    state = load(AUDIT / directory / "final.st")
    assert torch.equal(state["ids"].cpu(), torch.cat([t for _, t in rows]))
    return state["h"]


@torch.inference_mode()
def main(name, task, rescore):
    torch.manual_seed(54)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = ROOT / f"{name}-{task}"
    folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads((AUDIT / "context-comparison/inputs.json").read_text())
    assert digest(OURS / "SHA256SUMS") == meta["pack_manifest"]
    assert digest(AUDIT / "matched.pt") == meta["samples"]
    peer = name == "xy"
    pack = Xylolabs() if peer else Pack(OURS)
    opts = {"read_top": pack.top} if peer else {}
    if task == "dev":
        samples = torch.load(AUDIT / "matched.pt", weights_only=True)
        matched = [(s["kind"], s["ids"]) for s in samples]
        common, labels = clean_panel("dev")
        rows = matched + common
        assert (
            len(matched) == 13
            and len(common) == 56
            and sum(len(t) for _, t in rows) == 311417
        )
    else:
        rows = torch.load(ROOT / "reverse.pt", weights_only=True)
        extra = torch.load(ROOT / "text.pt", weights_only=True)
        assert len(rows) == 123 and len(extra) == 80
        opts["panel_sizes"] = [sum(len(t) for _, t in group) for group in (rows, extra)]
        rows += extra
    if not peer and task == "dev":
        y = legacy("streamed3", rows)
    elif rescore:
        saved = load(folder / "final.st")
        validate_batch(saved, rows)
        y = saved["h"]
    else:
        y = run(rows, folder, packed=pack, resident=True, **opts)
    assert torch.isfinite(y).all()
    head = pack.head() if peer else None
    if task == "dev":
        base = legacy("broad/source", rows)
    else:
        if not all(
            (ROOT / d / "final.st").exists() for d in ("teacher", "text-teacher")
        ):
            print(
                "candidate ready, use --rescore when both references finish", flush=True
            )
            return
        ref = load(ROOT / "teacher/final.st")
        more = load(ROOT / "text-teacher/final.st")
        validate_batch(ref, rows[:123])
        validate_batch(more, rows[123:])
        base = torch.cat([ref["h"], more["h"]])

    def score(key, group, offset, select=None):
        sl = slice(offset, offset + sum(len(t) for _, t in group))
        path = folder / (key + ".json")
        print(key, flush=True)
        compare(group, base[sl], y[sl], path, select, candidate_head=head)
        if task == "dev" and not peer and key != "common-calls":
            check_original(key, path)

    if task == "dev":
        for role in ("observation", "assistant"):
            score("matched-" + role, matched, 0, [s[role] for s in samples])
        n = sum(len(t) for _, t in matched)
        score("common-observation", common, n, [label == 7 for label in labels])
        score("common-assistant", common, n, [label <= 3 for label in labels])
        score("common-all", common, n)
        score("common-calls", common, n, [label == 3 for label in labels])
    else:
        score("wiki", rows[:80], 0)
        score(
            "reply",
            rows[80:123],
            80 * 512,
            [torch.arange(1024) >= 512 for _ in rows[80:123]],
        )
        score("chat", rows[123:163], opts["panel_sizes"][0])
        score("korean-code", rows[163:], opts["panel_sizes"][0] + 40 * 512)
    print("verified", name, task, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["xy", "ours"])
    p.add_argument("task", choices=["dev", "reverse"])
    p.add_argument("--rescore", action="store_true")
    args = p.parse_args()
    main(args.name, args.task, args.rescore)
