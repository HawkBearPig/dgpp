"""Replay mixed physical suffixes from exact BF16 prefixes, including both loop visits."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from compare import compare
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import Pack, digest
from stream import batches, load
from suffix import PRIOR, ROOT, TRACE


def mlp(block, h):
    x = block.post_attention_layernorm(h)
    _, w, ids = block.mlp.gate(x)
    return feed(block, h, x, routes(ids, w))


@torch.inference_mode()
def main():
    samples = torch.load(ROOT / "matched.pt", weights_only=True)
    meta = json.loads((PRIOR / "inputs.json").read_text())
    pack = Pack(Path("baseline4"))
    assert digest(pack.folder / "SHA256SUMS") == meta["pack_manifest"]
    assert digest(ROOT / "matched.pt") == meta["samples"]
    rows = [(s["kind"], s["ids"]) for s in samples]
    tokens = torch.cat([t for _, t in rows]).cuda()
    original = load(PRIOR / "bf16" / "final.st")
    assert torch.equal(original["ids"][: len(tokens)], tokens)
    ref = original["h"][: len(tokens)]
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    key = PREFIX + "norm.weight"
    top = read(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, n in batches(rows):
        x = ref[:n][None]
        contexts[n] = (*masks(x), rot(x, torch.arange(n, device="cuda")[None]))
    h0 = load(TRACE / "teacher25.st")["y"]

    def gate(h, c):
        return F.linear(
            F.rms_norm(h, (6144,)),
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
        ).sigmoid()

    first = gate(h0, 0)
    states = {}
    bank = {}
    starts = [26, 34, 42, 50]
    sizes = len(tokens)
    for step in range(26, 106):
        second = 54 <= step < 82
        i = step if step < 54 else step - 28
        anchor = CFG.indexer_types[i] == "full"
        quant = layer(i, pack)
        raw = layer(i) if second and i < max(starts) else None
        if step in starts:
            assert anchor
            states[i] = load(TRACE / f"teacher{i - 1}.st")["y"]
        if step == 54:
            # Negative control for first-cycle quantization: exact first pass.
            states[54] = load(TRACE / "teacher53.st")["y"]
            states[54] = h0 + first * (states[54] - h0)
            second_start = {k: h.clone() for k, h in states.items()}
            second_beta = {k: gate(h, 1) for k, h in states.items()}
        if anchor:
            idxbank = {}
            if second:
                original_idx = load(TRACE / "source" / f"index{i}.st")["ids"][
                    :sizes
                ].int()
        if second:
            original_kv = load(TRACE / "source" / f"kv{i}.st")["kv"][:sizes]
        for start, h in states.items():
            if second:
                kv = bank.pop((start, i, "kv")) if i >= start else original_kv
                if anchor:
                    idxbank[start] = (
                        bank.pop((start, i, "idx")) if i >= start else original_idx
                    )
            else:
                if anchor:
                    idxbank[start] = torch.empty(
                        (sizes, 2048), device="cuda", dtype=torch.int32
                    )
                if step < 54:
                    kv = h.new_empty((sizes, 576))
            for sl, n in batches(rows):
                mask, window, pe = contexts[n]
                kwargs = {}
                if second or not anchor:
                    kwargs["prev_topk_indices"] = idxbank[start][sl][None]
                if second:
                    kwargs.update(
                        loop_prefix_key_values=kv[sl][None, None].split(
                            [512, 64], dim=-1
                        ),
                        loop_window_mask=window,
                    )
                a, _, idx, cache = quant.self_attn(
                    quant.input_layernorm(h[sl][None]),
                    position_embeddings=pe,
                    attention_mask=mask,
                    **kwargs,
                )
                h[sl].add_(a[0])
                if not second and anchor:
                    idxbank[start][sl].copy_(idx[0])
                if step < 54:
                    kv[sl].copy_(torch.cat(cache, -1)[0, 0])
                del a, idx, cache
            if step < 54:
                bank[start, i, "kv"] = kv
                if anchor:
                    bank[start, i, "idx"] = idxbank[start]
            if step == start or (start == 54 and second):
                assert torch.equal(h, load(TRACE / f"teacher{step}.st")["h"]), (
                    step,
                    start,
                )
            block = raw if i < start and start != 54 else quant
            if start == 54 and second:
                # Use recorded BF16 outputs solely for the exact-prefix control.
                y = load(TRACE / f"teacher{step}.st")["y"]
            else:
                y = mlp(block, h)
            if step == 53:
                y = h0 + first * (y - h0)
            if step == 81:
                y = second_start[start] + second_beta[start] * (y - second_start[start])
            states[start] = y
        del raw, quant, block
        print(
            step,
            i,
            "GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
    assert not bank
    for start, h in states.items():
        out = norm(h)
        for role in ("observation", "assistant"):
            print(start, role, flush=True)
            path = ROOT / f"loop-{start}-{role}.json"
            compare(rows, ref, out, path, [s[role] for s in samples])
            if start == 54:
                gold = json.loads((ROOT / "suffix.json").read_text())["54"][role]
                result = json.loads(path.read_text())["rows"]
                for orig, calc in zip(gold, result, strict=True):
                    assert orig[0] == calc["sums"][0] and orig[2] == calc["sums"][2]
                    assert abs(orig[1] - calc["sums"][1]) < 1e-5 * orig[0]


if __name__ == "__main__":
    main()
