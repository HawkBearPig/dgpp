"""Choose exactly 10,560 upgrades by measuring routed 4-bit output error."""

import math

import torch


def quota(i):
    if not 3 <= i <= 77:
        raise ValueError(i)
    # Spread the fractional 140.8 upgrades evenly over 75 physical layers.
    return 140 + int((i - 3) % 5 != 0)


def assign(i, losses):
    if len(losses) != 256 or not all(math.isfinite(x) and x >= 0 for x in losses):
        raise ValueError("Expected 256 finite nonnegative calibration losses")
    chosen = set(sorted(range(256), key=lambda e: (-losses[e], e))[: quota(i)])
    return [[4, 4] if e in chosen else [3, 3] for e in range(256)]


def rank(i, fitter, raw, decode_pair):
    from fit import hidden

    losses = []
    for e, (idx, weights) in enumerate(fitter.pairs):
        q_up, q_down = decode_pair(raw, e)
        base_up = fitter.ex.gate_up_proj[e].T
        base_down = fitter.ex.down_proj[e].T
        sse = torch.zeros((), device=weights.device, dtype=torch.float64)
        for rows, w in zip(idx.split(16384), weights.split(16384), strict=True):
            if not len(rows):
                continue
            x = fitter.x[rows]
            exact = hidden(x, base_up) @ base_down
            decoded = hidden(x, q_up) @ q_down
            sse.add_(((exact.float() - decoded.float()) * w[:, None]).square().sum())
        losses.append(float(sse))
    return assign(i, losses), losses
