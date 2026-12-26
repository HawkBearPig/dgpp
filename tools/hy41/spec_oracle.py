"""Validate and time the prefetch of two known expert IDs in the scalar Hy4.1 graph."""

from collections import Counter, defaultdict

PAIR_BYTES = 2 * 384 * 1536 * 3
# Parent codes from issue_oracle.cuh in order of graph arm.
STANDARD = (0, 0, 1, 2)
SHARING = (0, 3, 1, 4)


def plan(lines, rank, widths, sites, *, sharing=False):
    """Check payload, pointer change and actual incoming edge on every cloned reader."""
    found = {}
    native = {}
    layers = {}
    for line in lines:
        if not line.startswith("ISSUE_ORACLE "):
            continue
        r, g, m, a, site, layer, rows, staged, parent, edge, port, size = map(int, line.split()[1:])
        key = (g, m, a)
        if (r != rank or key in found or g not in widths or rows != widths[g] or
                not 0 <= site < len(sites) or sites[site] != m or not 1 <= layer < 41 or
                layers.setdefault(m, layer) != layer or staged != int(a != 0) or
                a not in range(4) or parent != (SHARING if sharing else STANDARD)[a]
                or size != PAIR_BYTES):
            raise ValueError("different recorded reader, layer or release")
        if parent == 0:
            if sharing and (edge, port) != (1, 1):
                raise ValueError("different live table edge")
            if (edge, port) not in ((0, 0), (1, 1)) or native.setdefault((g, m), (edge, port)) != (edge, port):
                raise ValueError("recorded IDs changed the control dependency")
        elif (edge, port) != (0, 0):
            raise ValueError("advance requires a completion edge")
        found[key] = True
    if set(found) != {(g, m, a) for g in widths for m in sites for a in range(4)}:
        raise ValueError("incomplete expert reader schedule")
    return layers


def direct_plan(lines, rank, widths, sites):
    """Verify the same live-ID kernel, resources and edges in all replacement arms."""
    seen = set()
    layers, resources = {}, {}
    for line in lines:
        if not line.startswith("ISSUE_DIRECT "):
            continue
        (r, g, m, a, site, layer, rows, source, parent, edge, port, size,
         registers, spill, resident) = map(int, line.split()[1:])
        key = (g, m, a)
        resource = (registers, spill, resident)
        if (r != rank or key in seen or g not in widths or rows != widths[g] or
                not 0 <= site < len(sites) or sites[site] != m or not 1 <= layer < 41 or
                layers.setdefault(m, layer) != layer or a not in range(4) or
                source != min(a, 2) or parent != int(a == 3) or (edge, port) != (1, 1)
                or size != PAIR_BYTES or registers <= 0 or spill < 0 or resident <= 0
                or resources.setdefault(bool(a), resource) != resource):
            raise ValueError("different live reader, resources or release")
        seen.add(key)
    if seen != {(g, m, a) for g in widths for m in sites for a in range(4)}:
        raise ValueError("incomplete live reader schedule")
    return layers


def direct_checks(lines, rank, steps, entries, sites, layers, audit):
    """Require all 16 reader blocks at each site in each replacement audit step."""
    for _, _, positions, _ in entries:
        if any(positions[layers[m]] != m+5 for m in sites):
            raise ValueError("live reader uses a different layer")
    checks = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_DIRECT_CHECK ")]
    expected = [(rank, i, arm, 16*len(sites))
                for i, ((_, arm, _, _), _) in steps.items() if i >= 2*len(entries) and arm] if audit else []
    if sorted(checks) != sorted(expected):
        raise ValueError("incomplete live reader checks or observers in timing")


def verify(lines, rank, steps, entries, sites, audit, *, sharing=False):
    """Match the two conditioning replies and every audit copy to independent route lists."""
    n = len(entries)
    widths = {meta[0]: entries[i % n][0][0] for i, (meta, _) in steps.items()}
    # The single-row graph may be captured but never selected during speculation.
    for line in lines:
        if line.startswith("SPEC_SHAPE "):
            r, g, slots, rows = map(int, line.split()[1:5])
            if r == rank and g < 4 and slots == 1 and widths.setdefault(g, rows) != rows:
                raise ValueError("recording changed speculative width")
    layers = plan(lines, rank, widths, sites, sharing=sharing)
    seen = set()
    for line in lines:
        if not line.startswith("ISSUE_ORACLE_STEP "):
            continue
        r, g, i, arm, rows, *actual = map(int, line.split()[1:])
        if r != rank or i not in steps or i in seen:
            raise ValueError("duplicate or unknown recorded step")
        seen.add(i)
        (graph, case, _, _), _ = steps[i]
        shape, _, positions, routes = entries[i % n]
        if (g != graph or arm != (4 if i < 2*n else case) or rows != shape[0]
                or any(positions[layers[m]] != m+5 for m in sites)):
            raise ValueError("wrong graph, layer or arm for recorded expert IDs")
        want = [v for m in sites for ids in (routes[layers[m]],) for v in (len(ids), *ids[:2])]
        if actual != want:
            raise ValueError(f"expert reader differs from live routes at rank {rank} step {i}")
    if seen != set(range(len(steps) if audit else 2*n)):
        raise ValueError("incomplete recording or validation inside timing")


def seed_nodes(lines, rank, graphs, sites):
    """Only the two conditioning replies may execute the recording kernels."""
    nodes = {}
    for line in lines:
        if not line.startswith("ISSUE_ORACLE_NODE "):
            continue
        r, g, m, arm, node = map(int, line.split()[1:])
        if r != rank or arm != 4 or (g, m) in nodes or node <= 0:
            raise ValueError("unexpected recording node")
        nodes[g, m] = node
    if (set(nodes) != {(g, m) for g in graphs for m in sites} or
            len(set(nodes.values())) != len(nodes)):
        raise ValueError("incomplete expert recording nodes")
    per_graph = defaultdict(set)
    for (g, _), node in nodes.items():
        per_graph[g].add(node)
    return per_graph


def milestones(times, pairs, expert, arm, *, sharing=False, select=None):
    """Use the same origin before all three releases. Preserve signed launch gaps."""
    _, value, output = pairs["Output"]
    _, mixer, product = pairs["Input"]
    gather, _, table, reader, gate, _, _, latent = expert
    origin = times[value][1]
    if select is not None:
        release = times[select if arm == 3 else table][1]
    else:
        parent = (SHARING if sharing else STANDARD)[arm]
        release = times[(table, mixer, output, product, gather)[parent]][1]
    start, end = times[reader]
    first, last = times[gate]
    points = (times[output][1], times[mixer][1], times[table][1], start, end,
              times[gather][1], first, last, times[latent][0])
    return (*((x-origin)/1000 for x in points), (start-release)/1000,
            (first-start)/1000, (first-end)/1000, 100*(end <= first))


def live_release(times, pairs, route, expert):
    """Use only local CUPTI times to test whether selecting IDs advances the reader."""
    _, mixer, product = pairs["Input"]
    _, select, table, reader, _ = route
    gather = expert[0]
    origin = times[mixer][1]
    points = (times[product][1], times[select][1], *times[table], *times[reader], *times[gather])
    return (*((t-origin)/1000 for t in points), 100*(times[reader][0] < times[table][1]))


def overlap(times, pairs, route, expert):
    """Reader intersections are descriptive. Only the ordered cuts sum to elapsed time."""
    _, mixer, product = pairs["Input"]
    router, _, _, reader, gate = route
    gather, _, _, _, _, _, _, latent = expert
    begin, end = times[reader]

    def intersection(node):
        first, last = times[node]
        return max(0, min(end, last)-max(begin, first))

    # The projection can launch before the mixer finishes. Preserve that
    # overlap and the signed gaps between every pair of kernels.
    cuts = (times[mixer][1], times[product][1], *times[gather], *times[gate], times[latent][0])
    return (*(intersection(k)/1000 for k in (product, router, gather, gate)),
            (end-begin)/1000, (times[product][1]-times[product][0])/1000,
            (times[router][1]-times[router][0])/1000,
            *((b-a)/1000 for a, b in zip(cuts, cuts[1:])), (cuts[-1]-cuts[0])/1000)


def history(entries, sites, depth):
    """Predict two experts from earlier positions only, once per site and position."""
    if depth < 1:
        raise ValueError("positive history length required")
    for m in sites:
        previous = []
        for shape, _, positions, routes in entries:
            layer, = (k for k, pos in positions.items() if pos == m+5)
            live = routes[layer]
            if len(live) < 2 or len(set(live)) != len(live):
                raise ValueError("invalid distinct expert list")
            if previous:
                # Ties go to the most recently observed expert and then
                # to the earlier tile in that step. Never use the current IDs.
                recent = previous[-depth:][::-1]
                votes = Counter(x for group in recent for x in group)
                frequent = tuple(x for x, count in votes.most_common(2))
                for name, ids in (("Previous", previous[-1][:2]), ("Frequent", frequent)):
                    pair = len(set(ids).intersection(live[:2]))
                    any_tile = len(set(ids).intersection(live))
                    yield name, shape[0], pair, any_tile
            previous.append(live)


def history_report(entries, sites, depth=8):
    """Score a causal alternative separately from the perfect-ID timing runs."""
    groups = defaultdict(list)
    for name, rows, pair, any_tile in history(entries, sites, depth):
        for width in (0, rows):
            groups[name, width].append((pair, any_tile))
    print("History by predictor, width (0 pooled), positions, distinct IDs in the first two,"
          " positions with both there, IDs anywhere in the table, positions with both there")
    for (name, width), values in sorted(groups.items()):
        pair, all_ids = zip(*values)
        print("History", name, width, len(values), sum(pair), pair.count(2),
              sum(all_ids), all_ids.count(2))
