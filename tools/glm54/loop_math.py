"""Gate and blend arithmetic for GLM repeated layers."""

import torch
import torch.nn.functional as F

MODES = ("native", "fp32", "fp32-fixed-eps", "projection")


def gate(h, weight, bias, mode):
    if mode == "fp32-row":
        from row_gate import row_gate

        return row_gate(h, weight, bias)
    if mode not in (*MODES, "fp32-reduce"):
        raise ValueError(mode)
    if mode == "native":
        return F.linear(F.rms_norm(h, (h.shape[-1],)), weight, bias).sigmoid()
    if mode == "projection":
        x = F.rms_norm(h, (h.shape[-1],)).float()
        return F.linear(x, weight.float(), bias.float()).to(h.dtype).sigmoid()
    eps = torch.finfo(h.dtype if mode == "fp32-fixed-eps" else torch.float32).eps
    x = F.rms_norm(h.float(), (h.shape[-1],), eps=eps)
    if mode == "fp32-reduce":
        # Reduce along the fixed hidden dimension only. The GLM gate has
        # exactly one output, so it does not require a general GEMM.
        if weight.shape != (1, h.shape[-1]):
            raise ValueError("Expected a scalar loop gate")
        return ((x * weight.float()).sum(-1, keepdim=True) + bias.float()).sigmoid()
    return F.linear(x, weight.float(), bias.float()).sigmoid()


def blend(start, end, beta, mode):
    if mode in ("native", "projection"):
        return start + beta * (end - start)
    x = start.float()
    return (x + beta * (end.float() - x)).to(start.dtype)
