"""Construct matched routed-weight budgets from calibration-only expert rankings."""

import argparse
import json
import math
from pathlib import Path

LAYERS = range(3, 78)
LOOP = range(26, 54)


def distribute(total, layers):
    n = len(layers)
    return {i: total * (j + 1) // n - total * j // n for j, i in enumerate(layers)}


def plan(scores, target, down, loop):
    if target not in (355, 400):
        raise ValueError("Expected 355 or 400 hundredths of a bit")
    if set(scores) != set(LAYERS):
        raise ValueError("Need all 75 calibration score vectors")
    # Each pair denotes fused gate/up and separate down. Cost is 2*g+d.
    if down:
        d = 4 if target == 355 else 5
        low, high = (3, d), (4, d)
    elif target == 355:
        low, high = (3, 3), (4, 4)
    elif not loop:
        return {str(i): [[4, 4] for _ in range(256)] for i in LAYERS}
    else:
        # Paired exchanges promote half the loop and demote an equal count outside.
        low, high = (3, 3), (5, 5)

    def cost(pair):
        return 2 * pair[0] + pair[1]

    budget = 19200 * 3 * target // 100
    upgrades, rem = divmod(budget - 19200 * cost(low), cost(high) - cost(low))
    assert rem == 0
    outer = [i for i in LAYERS if i not in LOOP]
    if loop and not down and target == 400:
        quota = distribute(3584, LOOP) | distribute(len(outer) * 256 - 3584, outer)
    elif loop:
        protected = min(upgrades, 256 * len(LOOP))
        quota = distribute(protected, LOOP) | distribute(upgrades - protected, outer)
    else:
        quota = distribute(upgrades, LAYERS)
    result = {}
    for i in LAYERS:
        losses = scores[i]
        if len(losses) != 256 or not all(math.isfinite(x) and x >= 0 for x in losses):
            raise ValueError(f"Invalid calibration scores for layer {i}")
        order = sorted(range(256), key=lambda e: (-losses[e], e))
        pairs = [list(low) for _ in range(256)]
        for j, e in enumerate(order):
            if loop and not down and target == 400:
                width = 4 + int(j < quota[i]) if i in LOOP else 3 + int(j < quota[i])
                pairs[e] = [width, width]
            elif j < quota[i]:
                pairs[e] = list(high)
        result[str(i)] = pairs
    assert sum(cost(p) for pairs in result.values() for p in pairs) == budget
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scores", type=Path, help="Complete calibration scores, 03.json to 77.json"
    )
    parser.add_argument("target", type=int, choices=[355, 400])
    parser.add_argument("--down", action="store_true")
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    scores = {i: json.loads((args.scores / f"{i:02}.json").read_text()) for i in LAYERS}
    print(json.dumps(plan(scores, args.target, args.down, args.loop)))
