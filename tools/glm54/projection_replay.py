"""Full-depth G128 screening with one read of the original expert pack."""

import argparse
import json
import time
from pathlib import Path

import torch
from batch_layout import validate_batch
from live_replay import panel
from model import layer, read
from pack import Pack
from projection_codec import quant
from projection_plans import PLANS, kind, layout, width
from stream import load, stages
from xy_thought import matched

ROOT = Path("audit/projection")
XY = Path("audit/xytest")


def panels(mode):
    def get(root, rows):
        saved = load(root / "final.st")
        validate_batch(saved, rows)
        return saved["h"]

    if mode == "screen":
        rows, _, _ = panel()
        extra = torch.load(XY / "reverse.pt", weights_only=True)
        text = torch.load(XY / "text.pt", weights_only=True)
        base = get(XY / "ours-reverse", extra + text)
        sources = [
            (
                rows,
                get(Path("audit/live/teacher"), rows),
                get(Path("audit/live/ours"), rows),
            ),
            (extra, get(XY / "teacher", extra), base[: sum(len(t) for _, t in extra)]),
        ]
    elif mode == "reason":
        rows = matched()
        sources = [
            (rows, get(XY / "thought-teacher", rows), get(XY / "thought-ours", rows))
        ]
    else:
        from batch_layout import clean_panel

        samples = torch.load("audit/matched.pt", weights_only=True)
        rows = [(s["kind"], s["ids"]) for s in samples] + clean_panel("dev")[0]
        from xy_replay import legacy

        sources = [(rows, legacy("broad/source", rows), legacy("streamed3", rows))]
    return (
        [x for group, _, _ in sources for x in group],
        [len(h) for _, h, _ in sources],
        torch.cat([h for _, h, _ in sources]),
        torch.cat([z for _, _, z in sources]),
    )


@torch.inference_mode()
def main(mode, names):
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = ROOT / mode
    dest.mkdir(exist_ok=True, parents=True)
    if (
        "base" not in names
        or len(set(names)) != len(names)
        or set(names) - PLANS.keys()
    ):
        raise ValueError("Specify distinct known plans including base")
    if mode == "confirm":
        dev, reason = panels("dev"), panels("reason")
        rows, sizes = dev[0] + reason[0], dev[1] + reason[1]
        assert sizes == [311417, 124404] and len(dev[0]) == 69
        teacher, original = (torch.cat([dev[k], reason[k]]) for k in (2, 3))
        del dev, reason
    else:
        rows, sizes, teacher, original = panels(mode)
    jobs = {
        k: stages(rows, dest, panel_sizes=sizes, resident=True, save_final=False)
        for k in names
    }
    if mode == "confirm" and "rotated7" in jobs:
        supplementary, spans, reference, _ = panels("screen")
        del _
        jobs["rotated7-screen"] = stages(
            supplementary, dest, panel_sizes=spans, resident=True, save_final=False
        )
    requests = {k: next(job) for k, job in jobs.items()}
    pack = Pack(Path("baseline4"))
    outputs = {}
    for step, i in enumerate([*range(54), *range(26, 78)]):
        t = time.monotonic()
        block = layer(i, pack)
        params = {
            key: p for key, p in block.named_parameters() if p.ndim == 2 and kind(key)
        }
        assert len(params) >= 8
        ref = {key: p.clone() for key, p in params.items()}
        cache = {}
        for name, job in jobs.items():
            assert requests[name][0] == i
            for key, p in params.items():
                bits = width(name.removesuffix("-screen"), kind(key))
                label = (key, bits, name.startswith("rotated"))
                if label not in cache:
                    cache[label] = quant(ref[key], bits, label[2])
                p.copy_(cache[label])
            try:
                requests[name] = job.send(block)
            except StopIteration as end:
                assert step == 105
                outputs[name] = end.value
        del block, params, ref, cache
        print(
            "step",
            step,
            i,
            round(time.monotonic() - t, 1),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
    assert torch.equal(outputs["base"], original)
    print("exact baseline", flush=True)
    from projection_score import score

    head = read(["lm_head.weight"])["lm_head.weight"]
    heads = {16: head, 8: quant(head, 8)}
    for name, y in outputs.items():
        assert torch.isfinite(y).all()
        if name == "rotated7-screen":
            report = score("screen", supplementary, reference, y, head, heads[8])
            report["budget"] = layout("rotated7")
            (ROOT / "screen").mkdir(exist_ok=True)
            (ROOT / "screen/rotated7.json").write_text(
                json.dumps(report, allow_nan=False)
            )
            continue
        candidate = heads[width(name, "head")]
        if mode == "confirm":
            n = sizes[0]
            report = score("dev", rows[:69], teacher[:n], y[:n], head, candidate)
            report.update(
                score("reason", rows[69:], teacher[n:], y[n:], head, candidate)
            )
        else:
            report = score(mode, rows, teacher, y, head, candidate)
        report["budget"] = layout(name)
        (dest / f"{name}.json").write_text(json.dumps(report, allow_nan=False))
        print("scored", name, flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["screen", "reason", "dev", "confirm"])
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    main(args.mode, args.names or list(PLANS))
