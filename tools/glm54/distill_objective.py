"""Bounded expert adapters and local BF16 teacher losses."""

import torch
import torch.nn.functional as F

# Scale-only arms compare objectives. Other arms add a shared rank-eight residual.
ARMS = ("route", "attn", "joint", "adapter", "first", "rollout", "clean")
VALIDATION = (1, 10, 20, 30, 41, 45)


def adjust(z, output, params):
    gain = params["gain"]
    delta = output.float() * (0.1 * gain.float().tanh())
    if "left" in params:
        a, b = params["left"], params["right"]
        unit = F.rms_norm(z.float(), (z.shape[-1],), eps=1e-12)
        level = output.float().square().mean(dim=1, keepdim=True).sqrt()
        delta = delta + 0.05 * level * ((unit @ a.float()) @ b.float())
    return (output.float() + delta).to(output.dtype)


def losses(a, r, teacher_a, teacher_r):
    # r is the full vector of sigmoid router scores plus selection bias.
    # Penalize displacement near the BF16 top-eight boundary; a discrete
    # top-k count is also measured independently of this surrogate.
    values, ids = teacher_r.topk(9, dim=-1)
    margin = values[:, 7] - values[:, 8]
    center = (values[:, 7] + values[:, 8]) / 2
    nearby = (1 + ((teacher_r - center[:, None]) / 0.02).square()).reciprocal()
    error = (r - teacher_r).square()
    movement = (error * nearby).sum(1) / nearby.sum(1)
    gold = ids[:, :8]
    weakest = r.gather(1, gold).min(1).values
    strongest = r.scatter(1, gold, -torch.inf).max(1).values
    hinge = (strongest - weakest + 0.5 * margin).clamp_min(0).square()
    route = (movement + hinge).mean()
    attn = (
        (a.float() - teacher_a.float()).square().mean(1)
        / teacher_a.float().square().mean(1).clamp_min(1e-12)
    ).mean()
    chosen = r.detach().topk(8, dim=1).indices
    misses = (~(chosen[:, :, None] == gold[:, None, :]).any(2)).sum()
    return route, attn, misses
