"""Layer-major BF16 replay. Only the first cycle's latent KV and anchor indices persist."""

import argparse
import time
from functools import lru_cache
from pathlib import Path

import torch
from loop_math import blend
from loop_math import gate as loop_gate
from model import CFG, DEVICE, PREFIX, feed, glm, layer, masks, read, routes
from safetensors.torch import load_file, save_file


def save(path, **values):
    tmp = path.with_suffix(".tmp")
    save_file({k: v.contiguous() for k, v in values.items()}, tmp)
    tmp.replace(path)


def load(path):
    return load_file(path, device=str(DEVICE))


def fp8_cache(module, inputs, latent):
    """E4M3 per 128 latent values, FP32 scales, untouched BF16 RoPE and index keys."""
    blocks = latent.float().unflatten(-1, (4, 128))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448
    codes = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * scale).flatten(-2).to(latent.dtype)


def batches(rows):
    offset = 0
    for _, ids in rows:
        yield slice(offset, offset + len(ids)), len(ids)
        offset += len(ids)


@torch.inference_mode()
def run(rows, work, fit=None, packed=None, *args, **kwargs):
    steps = stages(rows, work, fit, packed, *args, **kwargs)
    try:
        request = next(steps)
        while True:
            block = layer(*request)
            request = steps.send(block)
            del block
    except StopIteration as end:
        return end.value


def stages(
    rows,
    work,
    fit=None,
    packed=None,
    limit=106,
    fp8_from=None,
    capture=False,
    snapshot=None,
    large=False,
    probe=None,
    loop_math="native",
    resident=False,
    read_top=read,
    panel_sizes=None,
    save_final=True,
    first_reader=None,
    after_block=None,
):
    work.mkdir(exist_ok=True, parents=True)
    ids = torch.cat([t for _, t in rows]).to(DEVICE)
    key = PREFIX + "embed_tokens.weight"
    if panel_sizes is None:
        panel_sizes = [len(ids)]
    elif (
        sum(panel_sizes) != len(ids)
        or min(panel_sizes) <= 0
        or large
        or fit
        or probe
        or capture
        or snapshot
    ):
        raise ValueError(
            "Independent panels require evaluation mode and exact token counts"
        )

    def slices(chunk):
        offset = 0
        for n in panel_sizes:
            for j in range(0, n, chunk):
                yield slice(offset + j, offset + min(n, j + chunk))
            offset += n

    bank = {}

    def recall(path, key):
        return bank.pop(path) if resident else load(path)[key]

    def remember(path, **values):
        if resident:
            bank[path] = next(iter(values.values()))
        else:
            save(path, **values)

    top = read_top(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    h = top.pop(key)[ids]
    rotary = glm.GlmLoopRotaryEmbedding(CFG).to(DEVICE)

    # Native calibration has many distinct sequence lengths. Never retain
    # quadratic masks for every length in the corpus.
    @lru_cache(maxsize=4)
    def context(n):
        sample = h[:n][None]
        return (*masks(sample), rotary(sample, torch.arange(n, device=DEVICE)[None]))

    prev = None
    anchor = None
    sequence = [*range(54), *range(26, 78)]
    for step, i in enumerate(sequence[:limit]):
        t0 = time.monotonic()
        second = 54 <= step < 82
        loop = 26 <= i < 54
        if i == 26:
            start = h.cpu() if large else h.clone()
            gate = f"loop_region_gate_1_{int(second)}."
            beta = torch.cat(
                [
                    loop_gate(z, top[gate + "weight"], top[gate + "bias"], loop_math)
                    for z in h.split(32768 if large else panel_sizes)
                ]
            )
        block = yield (i, packed if second or fit is None else first_reader)
        if CFG.indexer_types[i] == "full":
            anchor = i
            if second:
                prev = recall(work / f"index{i}.st", "ids")
            else:
                prev = torch.zeros(len(ids), 2048, dtype=torch.int16, device=DEVICE)
        if loop:
            kv_path = work / f"kv{i}.st"
            kv = recall(kv_path, "kv") if second else h.new_empty((len(ids), 576))
        hook = None
        for row, (sl, n) in enumerate(batches(rows)):
            if row == fp8_from:
                hook = block.self_attn.kv_a_layernorm.register_forward_hook(fp8_cache)
            mask, window, pe = context(n)
            k = min(n, 2048)
            extra = {}
            if second:
                extra.update(
                    loop_prefix_key_values=kv[sl][None, None].split([512, 64], dim=-1),
                    loop_window_mask=window,
                )
            if second or anchor != i:
                extra["prev_topk_indices"] = prev[sl, :k][None].int()
            a, _, indices, cache = block.self_attn(
                block.input_layernorm(h[sl][None]),
                position_embeddings=pe,
                attention_mask=mask,
                **extra,
            )
            h[sl].add_(a[0])
            if not second and anchor == i:
                prev[sl, :k].copy_(indices[0])
            if loop and not second:
                kv[sl].copy_(torch.cat(cache, -1)[0, 0])
            del extra, cache, a, indices
        if hook is not None:
            hook.remove()
        if loop:
            if not second:
                remember(kv_path, kv=kv)
                if anchor == i:
                    remember(work / f"index{i}.st", ids=prev)
            del kv
        x = torch.empty_like(h)
        for sl in slices(32768):
            x[sl] = block.post_attention_layernorm(h[sl])
        if snapshot is not None and i >= 3:
            snapshot(step, i, h, x)
        if i >= 3:
            if second and capture:
                save(work / f"second{i}.st", x=x)
            if fit is not None and not second:
                if large:
                    h = h.cpu()
                fit(i, block, x)
                if large:
                    h = h.to(DEVICE)
        if probe is not None and i >= 3:
            if large or fit is not None:
                raise ValueError("Diagnostic probe requires evaluation mode")
            h = probe(step, i, block, h, x)
        else:
            chunk = 32768 if large or i < 3 else len(h)
            for sl in slices(chunk):
                pairs = None
                if i >= 3:
                    _, w, idx = block.mlp.gate(x[sl])
                    pairs = routes(idx, w)
                    del _, w, idx
                h[sl] = feed(block, h[sl], x[sl], pairs)
                del pairs
        del x, block
        if i == 53:
            for sl in slices(32768):
                original = start[sl].to(DEVICE)
                h[sl] = blend(original, h[sl], beta[sl], loop_math)
            del start, beta
        if after_block is not None:
            after_block(step, h)
        assert torch.isfinite(h[:1024]).all()
        print(
            step,
            i,
            round(time.monotonic() - t0, 2),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
    if limit >= 106:
        key = PREFIX + "norm.weight"
        norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
        norm.weight = torch.nn.Parameter(read_top([key])[key], requires_grad=False)
        for sl in slices(32768):
            h[sl] = norm(h[sl])
        if not save_final:
            return h
        save(
            work / "final.st",
            h=h,
            ids=ids,
            lengths=torch.tensor([len(t) for _, t in rows]),
        )
    return h


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    panels = torch.load("panels.pt", weights_only=True)
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    rows = [panels["dev"][i] for i in keep]
    if args.pilot:
        run([rows[0], rows[3]], Path("pilot"), limit=4)
    else:
        run(rows, Path("teacher"))
