"""One Triton program per GLM loop gate. Keep FP32 reduction geometry fixed."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_gate(X, W, B, Out, EPS: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, 8192)
    active = k < 6144
    x = tl.load(X + row.to(tl.int64) * 6144 + k, mask=active, other=0.0).to(tl.float32)
    w = tl.load(W + k, mask=active, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / 6144.0 + EPS)
    logit = tl.sum((x * inv) * w, axis=0) + tl.load(B).to(tl.float32)
    tl.store(Out + row, tl.sigmoid(logit))


def row_gate(h, weight, bias):
    if h.shape[-1] != 6144 or weight.shape != (1, 6144) or bias.shape != (1,):
        raise ValueError("Invalid GLM scalar gate")
    if not all(
        t.is_cuda and t.device == h.device and t.is_contiguous()
        for t in (h, weight, bias)
    ):
        raise ValueError("Expected contiguous tensors on one CUDA device")
    out = torch.empty((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
    _row_gate[(out.numel(),)](
        h, weight, bias, out, torch.finfo(torch.float32).eps, num_warps=8
    )
    return out
