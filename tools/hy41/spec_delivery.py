"""Validate the recorded delivery experiment and charge any delay to the next exchange."""

from collections import defaultdict
from statistics import mean

from spec_staged import ARMS, ORDER

MESSAGES = ("Latent", "OutGather", "LowGather", "AttnSum", "InGather")
MODES = (("Native", "Wait", "One", "All"), ("Native", "Wait", "Rotated", "All"))
RESIDUAL = ("Native", "Wait", "AttnSum", "OutGather")
EXPERIMENTS = (*MODES, RESIDUAL)
WORDS = 18896


def direction(lines, rank):
    markers = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("ISSUE_CROSS ")]
    if not markers:
        return 0
    sign = markers[0][-1]
    if sign not in (-1, 1) or sorted(markers) != [(rank, g, sign) for g in range(4)]:
        raise ValueError("incomplete step rotation")
    return sign


def step_arm(b, k, sign):
    if not sign or b < 2:
        return ARMS[b]
    return ORDER[((b-2)//4+k//4) % 4][(b-2+sign*k) % 4]


def regroup(ranks, n, sign):
    """Pair equal positions within each four-reply sweep. Never time across steps."""
    def slot(i):
        b, k = divmod(i, n)
        if b < 2:
            return i
        sweep = (b-2)//4
        return (2+4*sweep+ORDER[sweep].index(step_arm(b, k, sign)))*n+k

    index = [slot(i) for i in range(len(ARMS)*n)]
    if sorted(index) != list(range(len(index))):
        raise ValueError("unbalanced crossover")
    return [{j: steps[i] for i, j in enumerate(index)} for steps in ranks]


def baseline_spread(ranks, n):
    """Compare the fastest and slowest native replies in the same process."""
    pairs = []
    for b in range(2, len(ARMS)):
        if ARMS[b]:
            continue
        clocks = [steps[i][1] for steps in ranks for i in range(b*n, (b+1)*n)]
        graph = mean(t[-1]-t[0] for t in clocks)
        bus = mean(sum(t[2:-1:2])-sum(t[1:-1:2]) for t in clocks)
        pairs.append((graph/1e6, bus/1e6))
    first, last = min(pairs), max(pairs)
    print("Native min/max ms per graph and time inside exchanges",
          *(f"{v:.3f}" for v in (*first, *last)),
          f"spread {last[0]-first[0]:.3f}, inside exchanges {last[1]-first[1]:.3f}")


def validate(lines, rank, steps, widths, gates, residual=False):
    """Return timestamps on the same local clock as the live exchanges."""
    clocks = {}
    for line in lines:
        if not line.startswith("ISSUE_MATCH "):
            continue
        r, i, a, count, wrong, *stamps = map(int, line.split()[1:])
        if r != rank or i not in steps or i in clocks or wrong:
            raise ValueError("incomplete or incorrect live delivery")
        (g, arm, _, _), ts = steps[i]
        if (not a or a != arm or count != (9984 if residual else WORDS)*len(gates)*widths[g]
                or len(stamps) != (0 if residual else len(gates)*5)):
            raise ValueError("wrong number of checked deliveries or unexpected arm")
        if residual:
            clocks[i] = []
            continue
        times = [ts[0]+x for x in stamps]
        if any(x >= y for x, y in zip(times, times[1:])):
            raise ValueError("nonmonotonic preparation times")
        for site, m in enumerate(gates):
            for j in range(5):
                if not ts[0] < times[5*site+j] <= ts[2*(m+j)+1]:
                    raise ValueError("preparation outside graph or after real exchange")
        clocks[i] = times
    if set(clocks) != {i for i, (meta, _) in steps.items() if meta[1]}:
        raise ValueError("missing live comparison")
    return clocks


def residual_effects(ranks, n, gates, paired):
    print("Recorded residual inputs. Times exclude copying and verification. No serving rates.")
    for arm, j in ((2, 3), (3, 1)):
        values = defaultdict(dict)
        for b in range(2, len(ARMS)):
            samples = []
            graphs = []
            for steps in ranks:
                for i in range(b*n, (b+1)*n):
                    ts = steps[i][1]
                    graphs.append((ts[-1]-ts[0])/1e6)
                    for m in gates:
                        # Anchor at the previous delivery. Starting at the
                        # modified exchange could miss an advanced sibling.
                        a, c, d = ts[2*(m+j)], ts[2*(m+j+1)+1], ts[2*(m+5)+1]
                        # The low gather through attention ends just
                        # before the sum. Keep its delay in the total.
                        e, f = ts[2*m+7], ts[2*m+10]
                        middle = e-c if j == 1 else 0
                        samples.append(((c-a)/1000, middle/1000, (f-c-middle)/1000,
                                        (d-f)/1000, (d-a)/1000))
            for key, seq in zip(("through successor", "low gather and attention",
                                 "until input delivery", "next expert", "through next expert"),
                                zip(*samples), strict=True):
                values[key][b] = mean(seq)
            values["whole graph"][b] = mean(graphs)
        for key, points in values.items():
            if key == "low gather and attention" and j == 3:
                continue
            deltas = paired(points, 1, arm)
            print(RESIDUAL[arm], "minus Wait", key, f"{mean(deltas):+.3f}",
                  "ms" if key == "whole graph" else "us", "by sweep",
                  *(f"{d:+.3f}" for d in deltas))
        # No window crosses the start of the next one. Subtracting these
        # ranges from each graph gives the actual remainder on that graph.
        outside = {b: v-values["through next expert"][b]*len(gates)/1000
                   for b, v in values["whole graph"].items()}
        deltas = paired(outside, 1, arm)
        print(RESIDUAL[arm], "minus Wait outside measured windows",
              f"{mean(deltas):+.3f} ms by sweep", *(f"{d:+.3f}" for d in deltas))
        if arm == 2:
            control = paired(values["whole graph"], 0, 1)
            print("Wait minus Native graph", f"{mean(control):+.3f} ms by sweep",
                  *(f"{d:+.3f}" for d in control))


def show(logs, ranks, n, gates, names, paired):
    # Use identical sites, ranks and step indices in each difference.
    # Starting at the physical exchange would miss any work advanced past it.
    offset = MODES.index(names)*2
    local, outer, graph = defaultdict(dict), defaultdict(dict), {}
    for r, (lines, steps) in enumerate(zip(logs, ranks, strict=True)):
        widths = {int(s.split()[2]): int(s.split()[4]) for s in lines
                  if s.startswith("SPEC_SHAPE ")}
        starts = validate(lines, r, steps, widths, gates)
        for b in range(2, len(ARMS)):
            for i in range(b*n, (b+1)*n):
                ts = steps[i][1]
                graph.setdefault(b, []).append((ts[-1]-ts[0])/1e6)
                if not ARMS[b]:
                    continue
                for site, m in enumerate(gates):
                    j = (site + offset) % 5
                    c = starts[i][5*site:5*site+5]+[ts[2*(m+5)+1]]
                    local[j].setdefault(b, []).append((c[j+1]-c[j])/1000)
                    for k in (j, 5):
                        outer[k].setdefault(b, []).append((c[-1]-c[0])/1000)

    def delta(values, a, b, unit):
        by_reply = {i: mean(v) for i, v in values.items()}
        diffs = paired(by_reply, a, b)
        assert len(diffs) == len(ORDER)
        return (f"{mean(diffs):+.3f} {unit} by sweep " +
                " ".join(f"{v:+.3f}" for v in diffs))

    print("Recorded deliveries. No serving rates. Negative means faster.")
    print("One release minus Wait, from preparation to next preparation or next expert exit")
    for j, tag in enumerate(MESSAGES):
        print(tag, "local", delta(local[j], 1, 2, "us"))
        print(tag, "through next expert", delta(outer[j], 1, 2, "us"))
    for a, b in ((0, 1), (1, 2), (1, 3)):
        if a:
            print(names[b], "minus", names[a], "through next expert", delta(outer[5], a, b, "us"))
        print(names[b], "minus", names[a], "whole graph", delta(graph, a, b, "ms"))
