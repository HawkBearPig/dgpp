"""Check cross-rank forward results or a fixed verification replay."""
import argparse
import math
from pathlib import Path
import re
from statistics import median


def check_forward(directory, world):
    digests, ids, logits = [], [], []
    for r in range(world):
        txt = (Path(directory) / f"w{world}_r{r}.log").read_text()
        digests.append(re.findall(r"digest ([0-9a-f]{16})", txt))
        m_ids = re.search(r"argmax ids: (.*)", txt)
        m_lg = re.search(r"argmax logits: (.*)", txt)
        if not m_ids or not m_lg:
            print("rank", r, "has no argmax lines")
            return 1
        ids.append([int(v) for v in m_ids.group(1).split(",")])
        logits.append([float(v) for v in m_lg.group(1).split(",")])
    same = all(d == digests[0] for d in digests) and len(digests[0]) > 0
    print("cross-rank digests identical:", same, f"({len(digests[0])} digests)")
    merged = []
    for t in range(len(ids[0])):
        best = max(range(world), key=lambda r: (logits[r][t], -ids[r][t]))
        merged.append(ids[best][t])
    print("merged argmax ids:", ",".join(str(v) for v in merged))
    return 0 if same else 1


def check_replay(directory, world, options):
    """Check the work against the command, then compare all emitted IDs across ranks."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--graph-steps", type=int, required=True)
    parser.add_argument("--requests", default="1")
    parser.add_argument("--verify-replay", required=True)
    args, _ = parser.parse_known_args(options)
    depths = list(map(int, args.verify_replay.split(",")))
    counts = list(map(int, args.requests.split(",")))
    step = re.compile(r"verify replay live (\d+) pass (\d+) depth (\d+) rows (\d+) committed (\d+) ms (\S+)")
    tokens = re.compile(r"graph tokens(?: of request (\d+))?:((?: \d+)+)")
    times = {}
    reference = None
    if world < 2 or args.graph_steps <= 0 or min(counts) < 1 or min(depths) < 0:
        return 1
    for rank in range(world):
        lines = (Path(directory) / f"w{world}_r{rank}.log").read_text().splitlines()
        records = iter(line for line in lines if line.startswith(("verify replay", "graph tokens")))
        work = []
        for live in counts:
            total = live  # the prefill token of each request
            for i in range(args.graph_steps):
                match = step.fullmatch(next(records, ""))
                depth = depths[i % len(depths)]
                if not match or tuple(map(int, match.groups()[:3])) != (live, i, depth):
                    print(f"rank {rank} missing or unexpected replay at {live} live, pass {i}")
                    return 1
                rows, committed = map(int, match.group(4, 5))
                ms = float(match[6])
                if (rows < live * (1 + depth) or rows % (1 + depth) or
                        not live <= committed <= live * (1 + depth) or not math.isfinite(ms) or ms <= 0):
                    print(f"rank {rank} invalid replay at {live} live, pass {i}")
                    return 1
                work.append((rows, committed))
                total += committed
                if rank == 0:
                    times.setdefault((live, depth, rows), []).append(ms)
            for req in range(live):
                match = tokens.fullmatch(next(records, ""))
                if not match or int(match[1] or 0) != req:
                    print(f"rank {rank} missing tokens for request {req}")
                    return 1
                ids = tuple(map(int, match[2].split()))
                total -= len(ids)
                work.append(ids)
            if total:
                print(f"rank {rank} token count differs from the committed total")
                return 1
        if next(records, None) is not None or (reference is not None and work != reference):
            print(f"rank {rank} unexpected replay work or tokens")
            return 1
        reference = work
    for (live, depth, rows), samples in times.items():
        print(f"{live} live, depth {depth}, {rows} rows, {len(samples)} passes, "
              f"rank 0 median {median(samples):.4f} ms")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("world", type=int)
    parser.add_argument("--replay", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.replay is not None:
        return check_replay(args.directory, args.world, args.replay)
    return check_forward(args.directory, args.world)


if __name__ == "__main__":
    raise SystemExit(main())
