"""Verify the whole development reference and sweep every final 1–8 layer suffix."""

from pathlib import Path

import torch
from batch_layout import clean_panel, validate_batch
from compare import compare
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import Pack
from stream import batches, load, run, save

ROOT = Path("audit")
WORK = ROOT / "broad"


def replay(block, h, x):
    _, w, ids = block.mlp.gate(x)
    return feed(block, h, x, routes(ids, w))


def capture(step, i, block, h, x):
    y = replay(block, h, x)
    if i >= 69:
        save(WORK / f"gold{i}.st", y=y)
    return y


@torch.inference_mode()
def main():
    samples = torch.load(ROOT / "matched.pt", weights_only=True)
    common_rows, labels = clean_panel("dev")
    rows = [(s["kind"], s["ids"]) for s in samples] + common_rows
    lens = [len(t) for _, t in rows]
    cut = sum(lens[: len(samples)])
    previous = load(ROOT / "context-comparison/bf16/final.st")
    if not (WORK / "source/final.st").exists():
        run(rows, WORK / "source", probe=capture)
    original = load(WORK / "source/final.st")
    validate_batch(original, rows)
    assert torch.equal(previous["ids"][:cut], original["ids"][:cut])
    assert torch.equal(previous["h"][:cut], original["h"][:cut])
    # Always use the reference computed on the identical ordered batch.
    gold = original["h"]
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    key = PREFIX + "norm.weight"
    norm.weight = torch.nn.Parameter(read([key])[key], requires_grad=False)
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for n in set(lens):
        x = gold[:n][None]
        contexts[n] = (masks(x)[0], rot(x, torch.arange(n, device="cuda")[None]))
    states = {}
    shared = None
    assert CFG.indexer_types[70] == "full"
    pack = Pack(Path("baseline4"))
    for i in range(70, 78):
        q = layer(i, pack)
        anchor = CFG.indexer_types[i] == "full"
        states[i] = (load(WORK / f"gold{i - 1}.st")["y"], None if anchor else shared)
        for start, (h, idx) in states.items():
            if anchor:
                idx = torch.empty((len(h), 2048), device="cuda", dtype=torch.int32)
            for sl, n in batches(rows):
                mask, pe = contexts[n]
                att, _, ix, kv = q.self_attn(
                    q.input_layernorm(h[sl][None]),
                    position_embeddings=pe,
                    attention_mask=mask,
                    prev_topk_indices=None if anchor else idx[sl][None],
                )
                h[sl].add_(att[0])
                if anchor:
                    idx[sl].copy_(ix[0])
                del att, ix, kv
            if anchor and i == start:
                shared = idx
            states[start] = replay(q, h, q.post_attention_layernorm(h)), idx
        print("sweep", i, flush=True)
        del q
    for start, (h, _) in states.items():
        y = norm(h)
        if start == 70:
            candidate = load(ROOT / "streamed70/final.st")
            validate_batch(candidate, rows)
            assert torch.equal(y, candidate["h"])
            print("reproduced full hybrid", flush=True)
        for role in ["observation", "assistant"]:
            select = [m == 7 if role == "observation" else m <= 3 for m in labels]
            for group, subset, mask, reference, output in [
                (
                    "matched",
                    rows[: len(samples)],
                    [s[role] for s in samples],
                    gold[:cut],
                    y[:cut],
                ),
                ("common", rows[len(samples) :], select, gold[cut:], y[cut:]),
            ]:
                print(start, group, role, flush=True)
                compare(
                    subset,
                    reference,
                    output,
                    WORK / f"{start}-{group}-{role}.json",
                    mask,
                )


if __name__ == "__main__":
    main()
