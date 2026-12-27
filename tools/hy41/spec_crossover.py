#!/usr/bin/env python3
"""Separate DFly accuracy on a fixed history from changes to the generated text.

Give hy41_spec_positions two identical greedy requests with prefix caching
off. Use 'tokens' on the logs to set DGPP_HY41_REPLAY on all ranks of a
fresh process in the other format. Send the same request there. The replay
observes the real target decision but feeds the recorded token at every
step. For a separate cost control use 'passes' to set DGPP_HY41_REPLAY_PASSES
on both deployments. This also fixes the rejected proposals, the number of
rows checked and the number committed at every cursor. Check prompt hashes
separately. Never time the forced runs as service.
"""

import argparse
from pathlib import Path
import re

from replay_report import last_session
from spec_positions import Forecast, check_forecasts, parse


def checked_logs(root):
    streams = [(root / f"serve_rank{rank}.ops").read_bytes() for rank in range(4)]
    if not streams[0] or len(set(streams)) != 1:
        raise ValueError("operation streams differ")
    for rank in range(4):
        yield rank, last_session(root / f"serve_r{rank}.log").splitlines()


def trace(root):
    previous = None
    for rank, lines in checked_logs(root):
        if rank == 0:
            # The original position recorder logged the first token only
            # in the scheduler's admission record.
            admitted = [int(x) for line in lines if "admitted to slot" in line
                        for x in re.findall(r"first token (\d+)", line)]
        anchors, feeds = {}, {}
        for line in lines:
            if not line.startswith(("SPEC_ANCHOR ", "SPEC_REPLAY ")):
                continue
            label, owner, *fields = line.split()
            mapping = anchors if label == "SPEC_ANCHOR" else feeds
            key = tuple(map(int, fields[:-1]))
            if (int(owner) != rank or len(key) != (1 if mapping is anchors else 2)
                    or min(key) < 0 or key in mapping or int(fields[-1]) < 0):
                raise ValueError("invalid replay metadata")
            mapping[key] = int(fields[-1])
        current = parse(lines, rank), anchors, feeds
        if previous is not None and current != previous:
            raise ValueError("ranks disagree on predictions, picks or replay tokens")
        previous = current
    records, anchors, feeds = previous
    if not anchors:
        anchors = {(i,): t for i, t in enumerate(admitted)}
    return records, anchors, feeds


def request(records, req, scalar):
    path = [records[req, step] for step in range(sum(i == req for i, _ in records))]
    if not path:
        raise ValueError("missing position trace")
    remaining = path[0].remaining
    for p in path:
        if p.remaining != remaining or (scalar and p.rows != 1):
            raise ValueError("wrong verification width or cursor")
        remaining -= len(p.emitted)
    if remaining:
        raise ValueError("expected a complete, length-limited continuation")
    check_forecasts(path)
    return path


def schedule(full, tokens, initial_rows):
    """Predict the pass boundaries with the supplied tokens as target picks.

    The offset and recent throughput of a one-row trace are conditional on
    a different schedule. Recompute them from the simulated passes.
    """
    if not tokens or len(full) != len(tokens) or not 1 <= initial_rows <= min(4, len(tokens)):
        raise ValueError("invalid history or initial width")
    state, path, cursor = Forecast(), [], 0
    while cursor < len(tokens):
        p = full[cursor]
        if p.remaining != len(tokens)-cursor or p.rows != 1:
            raise ValueError("expected a one-row observation at this cursor")
        depth = state.choose(p) if cursor else initial_rows-1
        accepted = 0
        while accepted < depth and p.ids[accepted] == tokens[cursor+accepted]:
            accepted += 1
        path.append((cursor, depth+1, accepted))
        state.observe(p, tokens[cursor:cursor+accepted+1])
        cursor += accepted+1
    return path


def native(root):
    records, anchors, feeds = trace(root)
    live, full = request(records, 0, False), request(records, 1, True)
    tokens = tuple(p.emitted[0] for p in full)
    if (feeds or (0,) not in anchors or anchors[0,] != anchors.get((1,))
            or tokens != tuple(t for p in live for t in p.emitted)):
        raise ValueError("expected paired natural continuations")
    expected = [(len(tokens)-p.remaining, p.rows, len(p.emitted)-1) for p in live]
    if schedule(full, tokens, live[0].rows) != expected:
        raise ValueError("native schedule did not reproduce the measured path")
    return anchors[0,], tokens, full, live


def forced_history(root, anchor, tokens):
    records, anchors, feeds = trace(root)
    forced = request(records, 0, True)
    if (anchors != {(0,): anchor} or len(forced) != len(tokens)
            or feeds != {(0, i): token for i, token in enumerate(tokens)}):
        raise ValueError("forced history differs from the natural continuation")
    return forced


def packed_program(anchor, live):
    """Each pass carries width, advance, three proposals and the target bonus."""
    values = [anchor]
    for p in live:
        values.extend((p.rows, len(p.emitted), *p.ids, p.emitted[-1]))
    return " ".join(map(str, values))


def packed_trace(root):
    """Verify all four ranks observed and committed the same passes."""
    previous = None
    for rank, lines in checked_logs(root):
        runs = []
        for line in lines:
            if not line.startswith(("SPEC_ANCHOR ", "SPEC_PACKED ")):
                continue
            label, *fields = line.split()
            owner, req, *data = map(int, fields)
            if owner != rank or any(v < 0 for v in data):
                raise ValueError("invalid rank or token in replay trace")
            if label == "SPEC_ANCHOR":
                if req != len(runs) or len(data) != 1:
                    raise ValueError("missing or duplicate replay anchor")
                runs.append((data[0], []))
            elif (not runs or req != len(runs)-1 or len(data) != 9
                  or data[0] != len(runs[-1][1])):
                raise ValueError("incomplete replay trace")
            else:
                runs[-1][1].append(tuple(data[1:]))
        if not runs or any(not steps for _, steps in runs) or (previous is not None and previous != runs):
            raise ValueError("no replay or ranks disagree on the observed passes")
        previous = runs
    return previous


def verify_packed(observed, natural, reference):
    """Check a fixed schedule and compare real predictions to a scalar run."""
    anchor, tokens, _, live = natural
    if observed[0] != anchor or len(observed[1]) != len(live) or len(tokens) != len(reference):
        raise ValueError("wrong anchor, pass count or reference length")
    draft_changes, pick_changes = 0, 0
    for p, values in zip(live, observed[1]):
        rows, d1, d2, d3, actual, pick, advance, bonus = values
        if not 1 <= actual <= rows:
            raise ValueError("invalid original verdict")
        if (rows, advance, bonus) != (p.rows, len(p.emitted), p.emitted[-1]):
            raise ValueError("replayed schedule differs from its source")
        draft_changes += (d1, d2, d3) != tuple(reference[len(tokens)-p.remaining].ids)
        pick_changes += (actual, pick) != (advance, bonus)
    return draft_changes, pick_changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tokens").add_argument("natural", type=Path)
    sub.add_parser("passes").add_argument("roots", type=Path, nargs="+",
                                          help="cycle through these histories in order")
    verify = sub.add_parser("verify-passes")
    verify.add_argument("replay", type=Path)
    verify.add_argument("roots", type=Path, nargs="+", help="same order as for 'passes'")
    verify.add_argument("--scalar", type=Path, nargs="+",
                        help="corresponding one-row runs in the tested format, in the same order")
    compare = sub.add_parser("compare")
    compare.add_argument("natural", type=Path)
    compare.add_argument("forced", type=Path)
    args = parser.parse_args()
    if args.command == "verify-passes":
        if args.scalar and len(args.scalar) != len(args.roots):
            parser.error("expected one scalar reference per source history")
        sources = [native(root) for root in args.roots]
        references = [source[2] if root == ref else forced_history(ref, source[0], source[1])
                      for root, ref, source in zip(args.roots, args.scalar or args.roots, sources)]
        runs = packed_trace(args.replay)
        if len(runs) % len(sources):
            raise ValueError("incomplete replay cycle")
        for i, run in enumerate(runs):
            j = i % len(sources)
            drafts, picks = verify_packed(run, sources[j], references[j])
            print("request", i, "passes", len(run[1]), "changed draft triples", drafts,
                  "changed target picks", picks)
        return
    if args.command == "passes":
        programs = []
        for root in args.roots:
            anchor, _, _, live = native(root)
            programs.append(packed_program(anchor, live))
        print(";".join(programs))
        return
    anchor, tokens, natural, live = native(args.natural)
    if args.command == "tokens":
        print(anchor, *tokens)
        return
    forced = forced_history(args.forced, anchor, tokens)
    print("positions", len(tokens))
    print("target changes", sum(p.emitted != q.emitted for p, q in zip(natural, forced)))
    for name, path in (("natural", natural), ("forced", forced)):
        print(name, "draft one matches own target", sum(p.ids[0] == p.emitted[0] for p in path),
              "matches fixed token", sum(p.ids[0] == t for p, t in zip(path, tokens)),
              "simulated passes", len(schedule(path, tokens, live[0].rows)))


if __name__ == "__main__":
    main()
