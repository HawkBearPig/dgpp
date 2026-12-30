"""GLM projection groups with 128 values and one FP16 scale per group."""

import torch


def hadamard(x, inverse):
    h = torch.ones(1, 1, device=x.device, dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    signs = 1 - 2 * torch.randint(
        2, (128,), generator=torch.Generator().manual_seed(54)
    ).to(x.device)
    h = h * signs[:, None] / 128**0.5
    return x @ (h.T if inverse else h)


def quant(t, b, rotate=False, capture=None):
    if b == 16:
        return t
    bound = 2 ** (b - 1) - 1
    out = torch.empty_like(t)
    assert t.shape[-1] % 128 == 0
    for dst, part in zip(out.split(2048), t.split(2048), strict=True):
        x = part.float().view(-1, 128)
        if rotate:
            x = hadamard(x, False)
        s = (x.abs().amax(1, keepdim=True) / bound).clamp_min(2**-24)
        codes = (x / s).round().clamp_(-bound, bound)
        s = (
            (
                (x * codes).sum(1, keepdim=True)
                / codes.square().sum(1, keepdim=True).clamp_min(1)
            )
            .clamp_min(2**-24)
            .half()
            .float()
        )
        codes = (x / s).round().clamp_(-bound, bound)
        if capture is not None:
            capture.append((pack_planes(codes.to(torch.int16) + bound, b), s.half()))
        y = codes * s
        if rotate:
            y = hadamard(y, True)
        dst.copy_(y.view_as(part))
    return out


def pack_planes(codes, b):
    # Group-major, least significant plane first. Each byte spans eight columns.
    a = codes.view(-1, 16, 8).int()
    shifts = torch.arange(8, device=a.device, dtype=torch.int32)
    return torch.stack(
        [(((a >> i) & 1) << shifts).sum(2, dtype=torch.int32).byte() for i in range(b)],
        1,
    )


def decode_planes(packed, scales, rotate):
    rows, groups, b, _ = packed.shape
    assert b in (6, 7, 8) and scales.shape == (rows, groups)
    out = torch.empty(rows, groups * 128, dtype=torch.bfloat16, device=packed.device)
    shifts = torch.arange(8, device=out.device, dtype=torch.int32)
    for dst, p, s in zip(
        out.split(2048), packed.split(2048), scales.split(2048), strict=True
    ):
        x = torch.zeros(
            p.shape[0] * groups, 16, 8, device=out.device, dtype=torch.int32
        )
        for i, plane in enumerate(p.view(-1, b, 16).unbind(1)):
            x.add_(((plane.int().unsqueeze(-1) >> shifts) & 1) << i)
        z = (x.view(-1, 128).float() - (2 ** (b - 1) - 1)) * s.float().view(-1, 1)
        dst.copy_((hadamard(z, True) if rotate else z).view_as(dst))
    return out


def compress(t, b, rotate):
    assert t.dtype == torch.bfloat16 and t.ndim == 2
    parts = []
    ref = quant(t, b, rotate, parts)
    p, s = zip(*parts, strict=True)
    p = torch.cat(p).view(t.shape[0], -1, b, 16)
    s = torch.cat(s).view(t.shape[0], -1)
    assert torch.isfinite(ref).all() and torch.equal(ref, decode_planes(p, s, rotate))
    return p, s
