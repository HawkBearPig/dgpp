"""Exact fixed-byte allocation over equal-size GLM experts."""

import math


def allocate(errors, budget):
    """Minimize calibration SSE for an exact sum of bit widths.

    Each expert contributes one choice from its measured alternatives. The
    recurrence permits non-convex gains, including a poor intermediate fit.
    """
    costs = {0: 0.0}
    trace = []
    for e, choices in sorted(errors.items()):
        next_cost = {}
        width = {}
        for bits, loss in sorted(choices.items()):
            if not math.isfinite(loss) or loss < 0:
                raise ValueError(f"Bad calibration loss for expert {e}")
            for spent, total in costs.items():
                size = spent + bits
                if size <= budget and total + loss < next_cost.get(size, math.inf):
                    next_cost[size] = total + loss
                    width[size] = bits
        trace.append((e, width))
        costs = next_cost
    if budget not in costs:
        raise ValueError("Infeasible width budget")
    plan = {}
    for e, width in reversed(trace):
        plan[e] = width[budget]
        budget -= plan[e]
    return plan
