"""Validate and compare live Hy4.1 attention reduction and residual schedules."""

from collections import defaultdict
from statistics import mean

from spec_staged import ARMS as SEQUENCE

ARMS = ("Native", "Row", "Fused", "Stream")
SPLIT = ("Native", "Late", "Early", "TwoDots")
PUBLISH = ("Native", "Serial", "Done", "Both")
PREPARED = ("Native", "Early", "Gains", "Streams")
FEED = ("Native", "Streams", "Advance", "Combined")
OPENING = ("Native", "Gathered", "HeadStart", "Together")
ENDPOINTS = ("Native", "Closing", "HeadStart", "Both")
FORK = ("Native", "Serial", "AfterOne", "Parallel")
DRAIN = ("Parallel", "Same", "Down", "Drain")
ROUTER = ("Parallel", "Late", "Early", "Launch")
ADMISSION = ("Parallel", "Hold", "Read", "Ready")
ROUTER_STUDIES = ROUTER, ADMISSION
RELAY = ("Drain", "Low", "Input", "Both")
COMPACT = ("Drain", "WideLow", "ShortInput", "Joint")
BALANCE = ("Drain", "ShortInput", "RouterRead", "Combined")
SUPPLEMENT = ("Drain", "ShortInput", "AfterOutput", "AfterValue")
ORACLE = ("Drain", "AtTable", "AtMixer", "AtOutput")
ORACLE_INPUT = ("ShortInput", "AtTable", "AtMixer", "AtOutput")
SHARING = ("Drain", "AfterInput", "AtMixer", "AfterGather")
ORACLES = ORACLE, ORACLE_INPUT, SHARING
DIRECT = ("Drain", "TableCopy", "FromIDs", "AtSelect")
PAIR_STUDIES = *ORACLES, DIRECT
INDEXED = ("Drain", "AtAccum", "AtDown", "InDown")
INDEXED_SITES = (23, 43, 65, 85, 127, 147, 169, 189, 209)
INDEXED_WORDS = len(INDEXED_SITES)*(2*(1536+3072) + 5*(768+432+768))
PROJECTION_STUDIES = RELAY, COMPACT, BALANCE, SUPPLEMENT, *PAIR_STUDIES, INDEXED
PARALLEL_STUDIES = DRAIN, *ROUTER_STUDIES, *PROJECTION_STUDIES
OPENING_STUDIES = OPENING, ENDPOINTS, FORK, *PARALLEL_STUDIES
EXPERIMENTS = ARMS, SPLIT, PUBLISH, PREPARED, FEED, *OPENING_STUDIES
# Four residual streams, one normalized input and twelve FP32 gates.
EXTRA = 5*3072 + 2*(8+4)


def extra_words(names):
    if names in (*ROUTER_STUDIES, BALANCE, SUPPLEMENT, *PAIR_STUDIES, INDEXED):
        return 2*EXTRA + 2*512*2
    if names in (ENDPOINTS, FORK, *PARALLEL_STUDIES):
        return 2*EXTRA
    return EXTRA if names in EXPERIMENTS else 0


def indexed_plan(lines, rank, widths):
    """Require an intact six-reader inventory and the intended fork on all nine sites."""
    markers = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_INDEXED_WORDS ")]
    if sorted(markers) != sorted((rank, g, INDEXED_WORDS) for g in widths):
        raise ValueError("incomplete indexed audit plan")
    rows = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_INDEXED ")]
    inventory = (1769472, 1769472, 1179648, 663552, 147456, 9437184)
    # The native graph uses the programmatic dependency port on both
    # inputs. Only InDown uses the launch-completion port.
    expected = set()
    for arm, edge in enumerate(((1, 1), (0, 0), (0, 0), (1, 2))):
        for g, width in widths.items():
            for m in INDEXED_SITES:
                expected.add((rank, g, m, arm, width, *inventory, int(arm > 0), int(arm >= 2),
                              *edge, *edge, 1+int(arm > 0)))
    if len(rows) != len(expected) or set(rows) != expected:
        raise ValueError("different indexed readers, releases or joins")


def router_plan(lines, rank, widths, sites, names):
    """Require the same router grid and edges at every measured site."""
    grids = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_ROUTER_GRID ")]
    expected = {(rank, g, a, width) for g, width in widths.items() for a in range(4)}
    if (len(grids) != len(expected) or {v[:4] for v in grids} != expected or
            any(len(x) != 7 or x[4] <= 0 or x[5] < 0 or x[6] <= 0 for x in grids)):
        raise ValueError("incomplete router resource report")
    if names == ADMISSION:
        for g in widths:
            if len({v[4:] for v in grids if v[1] == g and v[2]}) != 1:
                raise ValueError("different resource limits in controlled router")
    plans = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_ROUTER ")]
    control = {}
    for r, g, site, arm, changed, early, kind, port in plans:
        if arm == 0:
            if (kind, port) != (1, 1):
                raise ValueError("unexpected original router edge")
            control[g, site] = kind, port
    want = set()
    for r, g, a, width in expected:
        for m in sites:
            if (g, m) not in control:
                raise ValueError("missing router control")
            replace = a > 0 and width > 1
            edge = control[g, m]
            if replace and a == 3:
                edge = (0, 0) if names == ADMISSION else (1, 2)
            want.add((r, g, m, a, int(replace), int(replace and a >= 2), *edge))
    if len(plans) != len(want) or set(plans) != want:
        raise ValueError("unexpected router rewrite")
    return sorted(x[1:] for x in grids)


def projection_plan(lines, rank, widths, sites, names):
    """Check both consumer grids and their single incoming edge in every clone."""
    entries = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_RELAY ")]
    transfers = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_BALANCE ")]
    changes = {(rank, g, m, a, rows, 1769472 if rows > 1 and a >= 2 else 0)
               for g, rows in widths.items() for m in sites for a in range(4)} if names == BALANCE else set()
    if len(transfers) != len(changes) or set(transfers) != changes:
        raise ValueError("different router read budget")
    auxiliary = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_AUX ")]
    added = set()
    if names == SUPPLEMENT:
        for g, rows in widths.items():
            for m in sites:
                for a in range(4):
                    placement = a-1 if a >= 2 and rows > 1 else 0
                    added.add((rank, g, m, a, rows, placement, 1769472 if placement else 0))
    if len(auxiliary) != len(added) or set(auxiliary) != added:
        raise ValueError("different supplemental router read or placement")
    expected = set()
    for g in widths:
        for m in sites:
            for a in range(4):
                for side in range(2):
                    selected = bool(a & (1 << side))
                    replace = int(selected) * (2 + side if names == COMPACT else 1)
                    if names == BALANCE:
                        replace = 3 if side and a & 1 else 0
                    if names == SUPPLEMENT:
                        replace = 3 if side and a else 0
                    if names in (*PAIR_STUDIES, INDEXED):
                        replace = 3 if side and names == ORACLE_INPUT else 0
                    shape = ((50, 96), (72, 192)) if replace else ((13, 128), (48, 96))
                    expected.add((rank, g, m, a, side, replace, 1, 1, *shape[side]))
    if len(entries) != len(expected) or {v[:10] for v in entries} != expected:
        raise ValueError("different residual consumer schedule")
    resources = {}
    for row in entries:
        key = row[4:6]
        if (len(row) != 13 or row[10] <= 0 or row[11] < 0 or row[12] <= 0 or
                resources.setdefault(key, row[10:]) != row[10:]):
            raise ValueError("inconsistent projection resources")


def grids(lines):
    return [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("FOLD_GRID ")]


def resources(lines, rank, graphs, clock):
    rows = grids(lines)
    expected = {(rank, g, a, graphs[g][1], int(clock)) for g in range(4) for a in range(1, 4)}
    if (len(rows) != len(expected) or {row[:5] for row in rows} != expected or
            any(len(row) != 9 or row[5] <= 0 or row[6] <= 0 or row[7] < 0
                or row[8] <= 0 for row in rows)):
        raise ValueError("missing or inconsistent fused grids")
    if not clock and any(s.startswith("FOLD_ROW ") for s in lines):
        raise ValueError("unexpected fused clocks")


def match(audit, timing, names):
    first = projections = None
    for r, (old, new) in enumerate(zip(audit, timing, strict=True)):
        if names in PROJECTION_STUDIES:
            def plan(lines):
                prefixes = ("ISSUE_RELAY ", "ISSUE_BALANCE ", "ISSUE_AUX ", "ISSUE_ORACLE ",
                            "ISSUE_DIRECT ", "ISSUE_INDEXED")
                return sorted(s.split()[2:] for s in lines if s.startswith(prefixes))
            current = plan(new)
            if current != plan(old) or (projections is not None and current != projections):
                raise ValueError("different projection plans across ranks or boots")
            projections = current
        if names in ROUTER_STUDIES:
            for label in ("ISSUE_ROUTER_GRID ", "ISSUE_ROUTER "):
                if sorted(s for s in old if s.startswith(label)) != sorted(s for s in new if s.startswith(label)):
                    raise ValueError("different router plan in numerical and timing boots")
        if sorted(grids(old)) != sorted(grids(new)):
            raise ValueError("audited and timed kernels differ")
        settings = sorted(row[1:] for row in grids(new))
        if first is not None and settings != first:
            raise ValueError("different resource use across ranks")
        first = settings
        if r == 0:
            print("Fused grid resources, registers / shared bytes / local bytes / active blocks per SM")
            for _, g, arm, _, _, *values in sorted(grids(new)):
                if not g:
                    print(names[arm], *values)
            if names in PROJECTION_STUDIES:
                print("Projection resources by consumer and variant, blocks / threads / registers"
                      " / local bytes / active blocks per SM")
                shapes = {tuple(map(int, s.split()[5:7] + s.split()[9:]))
                          for s in new if s.startswith("ISSUE_RELAY ")}
                for side, variant, *shape in sorted(shapes):
                    print("Projection", ("Low", "Input")[side], variant, *shape)


def times(ts, m):
    # End points fixed to unmodified exchanges. Delivery can overlap
    # normalization inside a fused grid, but these ranges still partition.
    a, b, c, d, e, f = (ts[2*m+i] for i in (6, 7, 8, 9, 10, 11))
    return (b-a, c-b, d-c, e-d, f-e, d-a, f-a)


def opening_times(ts, m):
    """Partition latent entry through the next latent entry, with no repeated sites."""
    start = 2*m+1
    ticks = ts[start:start+11]
    if len(ticks) != 11 or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("unordered opening exchanges")
    return tuple(b-a for a, b in zip(ticks, ticks[1:])) + (
        ticks[4]-ticks[0], ticks[6]-ticks[0], ticks[10]-ticks[0])


def drain_times(ts, m):
    """Charge work moved into down, ending at input delivery before the next expert."""
    ticks = ts[2*m:2*m+11]
    if len(ticks) != 11 or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("unordered expert window")
    return tuple(b-a for a, b in zip(ticks, ticks[1:])) + (
        ticks[5]-ticks[0], ticks[7]-ticks[0], ticks[10]-ticks[0])


def indexed_times(ts, m):
    """The nine indexed transitions are isolated, so charge both adjacent experts."""
    preceding = ts[2*m+1] - ts[2*m]
    if preceding <= 0:
        raise ValueError("unordered preceding expert")
    parts = opening_times(ts, m)
    return (preceding, *parts[:10], *(x+preceding for x in parts[10:]))


def opening_sites(clocks, gates, *, drain=False, indexed=False):
    """Keep site variation visible. Each value still averages the same sweep positions."""
    start, end = int(not (drain or indexed)), 10 if drain else 11
    return {m: (mean(t[2*m+7]-t[2*m+start] for t in clocks)/1000,
                mean(t[2*m+end]-t[2*m+start] for t in clocks)/1000) for m in gates}


def traffic(names, replies, misses, paired):
    """Sample the bytes separately. Only the unsampled engine supplies time."""
    from spec_report import summary
    mb = {b: v[0]/1e6 for b, v in misses.items()}
    if set(mb) != set(range(2, len(SEQUENCE))):
        raise ValueError("incomplete counter sweeps")
    print("C1 whole replies, decode tokens/s, cold prefill s, engine ms/step,"
          " L2 read misses MB/step per GPU, estimated GB/s")
    for a, name in enumerate(names):
        keys = [b for b in mb if SEQUENCE[b] == a]
        speed, cold, ms, *_ = summary([replies[b] for b in keys])
        size = mean(mb[b] for b in keys)
        print(name, f"{speed:.3f} {cold:.5f} {ms:.4f} {size:.2f} {size/ms:.3f}")
        if a:
            print(f"Read misses vs {names[0].lower()} MB/step by sweep",
                  *(f"{v:+.2f}" for v in paired(mb, 0, a)))


def with_gaps(ranks, n):
    """Save inter-graph time before regrouping. Never include a reply boundary."""
    result = []
    for rank in ranks:
        records = {}
        for i, (_, t) in rank.items():
            gap = 0 if (i+1) % n == 0 else rank[i+1][1][0]-t[-1]
            if gap < 0:
                raise ValueError("overlapping decode graphs")
            records[i] = gap
        result.append(records)
    return result


def reader_delta(values, count, paired, a, z):
    """Keep the changed interval and everything else on the same paired sweep."""
    end, start = values["through next expert"], values["to attention sum"]
    local = {b: (elapsed-start[b])*count/1000 for b, elapsed in end.items()}
    whole = values["whole graph"]
    rest = {b: whole[b]-elapsed for b, elapsed in local.items()}
    return list(zip(*(paired(row, a, z) for row in (local, rest, whole)), strict=True))


def effects(ranks, n, gates, paired, names, sign):
    from spec_delivery import regroup
    gaps = with_gaps(ranks, n)
    if sign:
        ranks, gaps = regroup(ranks, n, sign), regroup(gaps, n, sign)
    if names in OPENING_STUDIES:
        measure = opening_times
        parts = ("latent sum", "paired projection", "output gather", "after delivery",
                 "low gather", "attention", "attention sum", "input projection", "input gather",
                 "next expert", "to low gather", "to attention sum", "through next expert")
        width_columns, exchanges = (3, 10, 11, 12), range(5)
        if names == DRAIN:
            measure = drain_times
            parts = ("preceding expert", *parts[:9], *parts[10:12], "through input gather")
            width_columns = (0, 10, 11, 12)
        if names == INDEXED:
            if tuple(gates) != INDEXED_SITES or any(y-x <= 5 for x, y in zip(gates, gates[1:])):
                raise ValueError("missing or overlapping indexed windows")
            measure = indexed_times
            parts = ("preceding expert", *parts)
            width_columns = (0, 11, 12, 13)
    else:
        measure = times
        parts = ("attention output", "reduction", "after delivery", "input gather",
                 "next expert", "to input gather", "through next expert")
        width_columns, exchanges = (2, 5, 6), (3, 4)
    covered = {m+j for m in gates for j in exchanges}
    if len(covered) != len(gates)*len(exchanges):
        raise ValueError("overlapping analysis windows")
    outside = sorted(set(range(239)) - covered)
    values, widths, sites = defaultdict(dict), defaultdict(dict), {}
    reader_sites = defaultdict(dict)
    projection_sites = defaultdict(dict)
    for b in range(2, len(SEQUENCE)):
        clocks = [rank[i][1] for rank in ranks for i in range(b*n, (b+1)*n)]
        samples = [measure(t, m) for t in clocks for m in gates]
        if names in OPENING_STUDIES:
            sites[b] = opening_sites(clocks, gates, drain=names == DRAIN, indexed=names == INDEXED)
        if names in PROJECTION_STUDIES:
            for m in gates:
                # Output gather exit through low gather entry. The whole
                # interval is retained separately to catch displaced work.
                projection_sites[m][b] = mean(t[2*m+5]-t[2*m+4] for t in clocks)/1000
        for key, seq in zip(parts, zip(*samples), strict=True):
            values[key][b] = mean(seq)/1000
        total = mean(t[-1]-t[0] for t in clocks)/1e6
        values["outside windows"][b] = total-values[parts[-1]][b]*len(gates)/1000
        # Include the complete other exchanges even when a window
        # ends at their entry.
        other = mean(sum(t[2*i+2]-t[2*i+1] for i in outside) for t in clocks)/1e6
        values["other exchanges"][b] = other
        values["other intervals"][b] = values["outside windows"][b]-other
        values["whole graph"][b] = total
        gap = mean(rank[i] for rank in gaps for i in range(b*n, (b+1)*n))/1e6
        values["including gaps"][b] = total+gap
        # Use the observed scalar graph ID instead of
        # inferring width from the acceptance count.
        by_graph = defaultdict(list)
        for rank in ranks:
            for i in range(b*n, (b+1)*n):
                (g, arm, _, _), ts = rank[i]
                if arm != SEQUENCE[b]:
                    raise ValueError("unpaired step schedule")
                by_graph[g].append(ts)
        for g, steps in by_graph.items():
            projected = [measure(t, m) for t in steps for m in gates]
            widths[g][b] = tuple(mean(x)/1000 for x in zip(*projected))
            if names == DIRECT:
                for m in gates:
                    # Preserve the actual width distribution. Each sweep
                    # still has one observation per rank and position.
                    reader_sites[g, m, len(steps)][b] = sum(t[2*m+11]-t[2*m+7] for t in steps)
    print("Mean per site in us. All columns from outside windows onward in ms. Negative changes are faster.")
    print("Schedule", *values)
    for arm, name in enumerate(names):
        print(name, *(f"{mean(v for b,v in row.items() if SEQUENCE[b]==arm):.3f}"
                      for row in values.values()))
    factorial = names in (FEED, OPENING, ENDPOINTS, RELAY, COMPACT, BALANCE)
    pairs = ((0, 1), (1, 3) if factorial else (1, 2), (2, 3), (0, 2), (0, 3))
    if names == FORK or (names in PARALLEL_STUDIES and not factorial):
        pairs += ((1, 3),)
    for a, z in pairs:
        for key, row in values.items():
            d = paired(row, a, z)
            print(names[z], "minus", names[a], key, f"{mean(d):+.3f}", "by sweep",
                  *(f"{v:+.3f}" for v in d))
    if factorial:
        for key, row in values.items():
            d = [both-single for both, single in zip(paired(row, 1, 3), paired(row, 0, 2))]
            print("Joint change beyond individual effects", key, f"{mean(d):+.3f}",
                  "by sweep", *(f"{v:+.3f}" for v in d))
    print(f"By scalar graph ID vs {names[0].lower()} in us,", ", ".join(parts[j] for j in width_columns))
    for g, row in sorted(widths.items()):
        if len(row) != len(SEQUENCE)-2:
            raise ValueError("inconsistent scalar graph coverage")
        for a in (1, 2, 3):
            shifts = [mean(paired({b: v[j] for b, v in row.items()}, 0, a)) for j in width_columns]
            print(g, names[a], *(f"{v:+.3f}" for v in shifts))
    if sites:
        print(f"Site, change vs {names[0].lower()} in us to attention sum and {parts[-1]} for", *names[1:])
        for m in gates:
            changes = [mean(paired({b: v[m][j] for b, v in sites.items()}, 0, a))
                       for a in (1, 2, 3) for j in (0, 1)]
            print("Site", m, *(f"{v:+.3f}" for v in changes))
    if projection_sites:
        print("ProjectionSweeps by site and arm vs control, us after output delivery then"
              " through next expert, one value per paired sweep in each group")
        for m, low in projection_sites.items():
            through = {b: v[m][1] for b, v in sites.items()}
            for a in (1, 2, 3):
                print("ProjectionSweeps", m, names[a],
                      *(f"{v:+.3f}" for row in (low, through) for v in paired(row, 0, a)))
    if names == INDEXED:
        print("IndexedCost per sweep in ms/step. Preceding expert, transition, following expert,"
              " sum of all three, rest of graph, whole graph.")
        for a, z in pairs:
            costs = [paired(values[key], a, z) for key in
                     ("preceding expert", "through next expert", "next expert",
                      "outside windows", "whole graph")]
            for sweep, (before, window, after, rest, graph) in enumerate(zip(*costs, strict=True), 1):
                ms = (x*len(gates)/1000 for x in (before, window-before-after, after, window))
                print("IndexedCost", names[z], names[a], sweep,
                      *(f"{x:+.5f}" for x in (*ms, rest, graph)))
    if names in (SHARING, DIRECT):
        if reader_sites:
            print("ReaderSite graph, site, observations per sweep, AtSelect minus Drain"
                  " per sweep in summed ns from attention sum entry to next latent entry")
            for key, row in sorted(reader_sites.items()):
                if len(row) != len(SEQUENCE)-2:
                    raise ValueError("unpaired reader site")
                print("ReaderSite", *key, *paired(row, 0, 3))
        print("ReaderCost per sweep in ms/step, from attention sum through next expert"
              " at every changed site, rest of graph, whole graph")
        for a, z in pairs:
            for sweep, deltas in enumerate(reader_delta(values, len(gates), paired, a, z), 1):
                print("ReaderCost", names[z], names[a], sweep, *(f"{v:+.5f}" for v in deltas))
        # All placements follow the attention sum. Include the launch
        # delay before gather entry and all work through the next expert.
        print("ReaderSweeps by graph, arm, reference and sweep in us per site from"
              " attention sum entry through next expert")
        for g, row in sorted(widths.items()):
            elapsed = {b: v[parts.index("through next expert")]-v[parts.index("to attention sum")]
                       for b, v in row.items()}
            for a, z in pairs:
                delta = paired(elapsed, a, z)
                print("ReaderSweeps", g, names[z], names[a], f"{mean(delta):+.3f}",
                      *(f"{v:+.3f}" for v in delta))
    elif names in ORACLES:
        # The mixer follows the attention sum. Keep that exchange in the
        # window, but remove variation in attention before the changed edge.
        # AtOutput can overlap the sum's entry, so use the full window there.
        print("MixerSweeps by graph, reference and sweep in us per site. Changes from"
              " attention sum entry through next expert for AtMixer")
        for g, row in sorted(widths.items()):
            elapsed = {b: v[parts.index("through next expert")]-v[parts.index("to attention sum")]
                       for b, v in row.items()}
            for control in (0, 1):
                delta = paired(elapsed, control, 2)
                print("MixerSweeps", g, names[control], f"{mean(delta):+.3f}",
                      *(f"{v:+.3f}" for v in delta))


def row_clocks(lines, rank, steps, widths, gates, names=ARMS):
    """Return the row clocks per graph. Sender completion need not precede remote arrival."""
    result = {}
    for line in lines:
        if not line.startswith("FOLD_ROW "):
            continue
        owner, i, arm, site, r, *ticks = map(int, line.split()[1:])
        if (owner != rank or i not in steps or not 0 <= site < len(gates) or
                (i, site, r) in result or len(ticks) != 6):
            raise ValueError("unexpected row clock")
        (g, want, _, _), t = steps[i]
        stage, first, last, prefix, norm, finish = ticks
        entry = t[2*gates[site]+7]-t[0]
        done = t[2*gates[site]+8]-t[0]
        next_entry = t[2*gates[site]+9]-t[0]
        if (not arm or arm != want or not 0 <= r < widths[g] or
                not 0 < entry < done < next_entry):
            raise ValueError("inconsistent row clocks")
        kind = 3 if names == PUBLISH else arm
        if names in (SPLIT, PREPARED):
            start, loaded, ready, scaled, join, end = ticks
            if not (entry <= start <= loaded <= ready <= scaled <= join <= end <= next_entry
                    and done <= ready):
                raise ValueError("inconsistent split clocks")
        elif (not 0 < stage <= done or not 0 < first <= last <= done or
              (kind == 1 and (norm or finish)) or
              (kind >= 2 and not last <= norm <= finish <= next_entry) or
              (kind == 3 and not first <= prefix <= norm) or (kind != 3 and prefix)):
            raise ValueError("inconsistent receive clocks")
        result[i, site, r] = ticks
    want = sum(len(gates)*widths[g] for (g, arm, _, _), _ in steps.values() if arm)
    if len(result) != want:
        raise ValueError("missing row clock")
    return result


def clocks(root, reference, wire):
    from spec_interval import identity, live, load, schedule
    if not identity(root) or not identity(wire):
        raise ValueError("missing rank snapshots")
    expected, entries, _ = load(wire, reference, wire=True)
    gates, _, ranks, _, logs = live(root, reference, expected, entries, False, clock_only=True)
    names = schedule(logs)
    if names not in (ARMS, SPLIT, PREPARED, PUBLISH) or len(gates) != 28:
        raise ValueError("expected live fold clocks at all sites")
    per_row, spans, notices = defaultdict(list), defaultdict(list), defaultdict(list)
    for rank, (steps, lines) in enumerate(zip(ranks, logs, strict=True)):
        widths = {int(s.split()[2]): int(s.split()[4]) for s in lines if s.startswith("SPEC_SHAPE ")}
        rows = row_clocks(lines, rank, steps, widths, gates, names)
        for i, ((g, arm, _, _), ts) in steps.items():
            if not arm:
                continue
            for site, m in enumerate(gates):
                entry, done, next_entry = (ts[2*m+k]-ts[0] for k in (7, 8, 9))
                clocks = [rows[i, site, j] for j in range(widths[g])]
                if names in (SPLIT, PREPARED):
                    # The last block to claim each row supplies all six
                    # timestamps. Select the one finishing last in this grid.
                    start, loaded, ready, scaled, join, end = max(clocks, key=lambda v: v[-1])
                    spans[arm].append(tuple(x/1000 for x in
                        (start-entry, loaded-start, done-loaded, ready-done, scaled-ready,
                         join-scaled, end-join, end-done, next_entry-end)))
                    continue
                for r, (stage, first, last, prefix, norm, finish) in enumerate(clocks):
                    if norm:
                        # 248 BF16 values per chunk, eight chunks per record.
                        records = (widths[g]*3072 + 8*248-1)//(8*248)
                        count = len(range(r, records, widths[g]))
                        notices[arm, count].append(((norm-last)/1000, (finish-last)/1000))
                    per_row[arm].append(((last-first)/1000, (last-prefix)/1000 if prefix else 0,
                                         100*(0 < prefix < last), (norm-last)/1000 if norm else 0,
                                         (finish-norm)/1000 if finish else 0))
                last = max(c[2] for c in clocks)
                finish = max(c[5] for c in clocks) or done
                stage = max(c[0] for c in clocks)
                spans[arm].append(tuple(x/1000 for x in (stage-entry, last-stage, done-last,
                                                        finish-last, next_entry-finish, next_entry-entry)))
    if names in (SPLIT, PREPARED):
        print("Last row us, entry to start, load issue, lead over delivery, wait exit after delivery,"
              " scale, mix and join, output, delivery to output, output to next")
        for a in (1, 2, 3):
            print(names[a], len(spans[a]), *(f"{mean(v):.3f}" for v in zip(*spans[a])))
        return
    print("Per row us, first to last chunk, prefix lead, percent early, last to norm, norm to output")
    for a in (1, 2, 3):
        print(names[a], len(per_row[a]), *(f"{mean(v):.3f}" for v in zip(*per_row[a])))
    print("Per row by record count, samples, proof to norm and proof to output in us")
    for (a, count), rows in sorted(notices.items()):
        print(names[a], count, len(rows), *(f"{mean(v):.3f}" for v in zip(*rows)))
    print("Per interval us, stage, receive tail, proof to done, proof to output, output to next, total")
    for a in (1, 2, 3):
        print(names[a], len(spans[a]), *(f"{mean(v):.3f}" for v in zip(*spans[a])))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "wire"):
        parser.add_argument(key, type=Path)
    clocks(**vars(parser.parse_args()))
