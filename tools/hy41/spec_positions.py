#!/usr/bin/env python3
"""Measure DFly proposals at every output position alongside ordinary verification."""

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import mean, median

from replay_report import last_session, signature
from spec_policy import CLASSES, collect
from spec_report import phases, summary


def cases(nvfp4=False):
    if nvfp4:
        return [(kind, i, 96 if i < 8 else 128) for i in range(16)
                for kind in ("prose", "code", "json", "math", "chat")]
    return ([(kind, i, 64) for i in (*range(4, 12), *range(4), *range(12, 16))
             for kind in CLASSES] + [("code", 0, 256), ("json", 0, 256)])


def run(args):
    collect(args, cases(args.nvfp4), 2)


@dataclass(frozen=True)
class Step:
    remaining: int
    selected: int
    rows: int
    ids: tuple
    confidence: tuple
    gaps: tuple
    emitted: tuple
    evidence: tuple = ()


def parse(lines, rank):
    records = {}
    scores = {}
    for line in lines:
        if line.startswith("SPEC_EVIDENCE "):
            _, owner, req, step, *values = line.split()
            key = int(req), int(step)
            v = tuple(map(float.fromhex, values))
            if (int(owner) != rank or key in scores or key in records or key[1] <= 0
                    or len(v) != 10 or not all(map(math.isfinite, v)) or min(v[1::3]) < 0):
                raise ValueError("invalid or duplicate draft evidence")
            scores[key] = v
            continue
        if not line.startswith("SPEC_POSITION "):
            continue
        _, owner, req, step, left, choice, rows, elapsed, *values = line.split()
        req, step, left, rows, choice = map(int, (req, step, left, rows, choice))
        if (int(owner) != rank or (req, step) in records or int(elapsed) <= 0 or len(values) != 13
                or req < 0 or step < 0 or left < 1 or not 1 <= rows <= 4 or not -1 <= choice <= 3):
            raise ValueError("invalid or duplicate position")
        ids = tuple(map(int, values[:3]))
        conf = tuple(map(float.fromhex, values[3:6]))
        gaps = tuple(map(float.fromhex, values[6:9]))
        tokens = tuple(map(int, values[9:]))
        emitted = tuple(t for t in tokens if t >= 0)
        if (min(ids) < 0 or not all(map(math.isfinite, conf + gaps))
                or (gaps != (-1.,)*3 if step == 0 else min(gaps) < 0)
                or not 1 <= len(emitted) <= rows or tokens != emitted + (-1,)*(4-len(emitted))
                or emitted[:-1] != ids[:len(emitted)-1]
                or (len(emitted) < rows and emitted[-1] == ids[len(emitted)-1])):
            raise ValueError("invalid proposals, gaps or greedy verdict")
        records[req, step] = Step(left, choice, rows, ids, conf, gaps, emitted,
                                  scores.pop((req, step), ()))
    if scores:
        raise ValueError("unmatched draft evidence")
    if not records:
        raise ValueError("no scalar positions")
    return records


def reconcile(case, phase, path, forced, *, check_choice=True):
    kind, idx, limit = case
    _, _, _, _, n, live, tokens, attempts, accepts = summary([phase])
    if ((phase["class"], phase["index"], phase["concurrency"]) != (kind, idx, 1)
            or len(phase["requests"]) != 1 or phase["requests"][0]["usage"]["completion_tokens"] != limit
            or live != n or n != len(path) or tokens != limit-1):
        raise ValueError(f"unexpected request or budget at {case}")
    seq = []
    for p in path:
        if (p.remaining != tokens - len(seq) or (forced and p.rows != 1)
                or (check_choice and not forced and p.selected >= 0 and p.selected + 1 != p.rows)):
            raise ValueError(f"unexpected schedule at {case}")
        seq.extend(p.emitted)
    if (len(seq) < tokens or attempts != tuple(sum(p.rows > i for p in path) for i in (1, 2, 3))
            or accepts != tuple(sum(len(p.emitted) > i for p in path) for i in (1, 2, 3))):
        raise ValueError(f"wrong committed or accepted counts at {case}")
    return tuple(seq[:tokens])


def load(root, nvfp4=False):
    streams = [(root / f"serve_rank{r}.ops").read_bytes() for r in range(4)]
    if not streams[0] or len(set(streams)) != 1:
        raise ValueError("operation streams differ")
    records = None
    for rank in range(4):
        current = parse(last_session(root / f"serve_r{rank}.log").splitlines(), rank)
        if records is not None and current != records:
            raise ValueError("ranks disagree on positions, proposals, scores or verdicts")
        records = current
    replies = phases(root / "positions.json")
    corpus = cases(nvfp4)
    if len(replies) != 2 * len(corpus):
        raise ValueError("incomplete sweep")
    data = []
    for i, case in enumerate(corpus):
        a, b = replies[2*i:2*i+2]
        ordinary, forced = [[records.pop((r, step)) for step in range(p["engine"]["decode_steps"])]
                            for r, p in ((2*i, a), (2*i+1, b))]
        x, y = reconcile(case, a, ordinary, False), reconcile(case, b, forced, True)
        if x != y or signature(a)[3:] != signature(b)[3:]:
            raise ValueError(f"prompt or committed output changed at {case}")
        if nvfp4:
            for path in (ordinary, forced):
                check_forecasts(path)
        data.append((case, ordinary, forced, x))
    if records:
        raise ValueError("unmatched positions")
    return data


NVFP4_COSTS = (22.74, 24.33, 26.43, 28.68)


def probability(p, j, offset=0.):
    margin, odds, base = p.evidence[1+3*j:4+3*j]
    logit = .376*p.confidence[j] - .222*margin + .531*odds + .074*base - 1.076 + offset
    return 1. / (1. + math.exp(-logit))


def prediction_errors(group):
    """Compare the two fixed predictors on identical conditional events."""
    errors = []
    for _, _, full, tokens in group:
        for p, matches in zip(full[1:], advances(full, tokens)[1:]):
            for j in range(min(matches+1, p.remaining-1, 3)):
                hit = j < matches
                logit = .469*p.confidence[j] + .127*p.gaps[j] - 1.708
                previous = 1. / (1. + math.exp(-logit))
                errors.append(((previous-hit)**2, (probability(p, j)-hit)**2))
    if not errors:
        raise ValueError("no comparable draft predictions")
    return len(errors), *map(mean, zip(*errors))


@dataclass
class Forecast:
    """Replay the NVFP4 policy using only labels visible up to this pass."""
    offset: float = 0.
    tokens: float = 0.
    rounds: float = 0.

    def choose(self, p):
        price = (self.tokens+4.) / (self.rounds+2.) / NVFP4_COSTS[0]
        reward, survival, depth, best = 1., 1., 0, 0.
        for j in range(min(3, p.remaining - 1)):
            survival *= probability(p, j, self.offset)
            reward += survival
            gain = reward - 1. - price*(NVFP4_COSTS[j+1] - NVFP4_COSTS[0])
            if gain > best:
                best, depth = gain, j+1
        return p.remaining-1 if p.remaining <= 4 else depth

    def observe(self, p, emitted):
        self.tokens = .94*self.tokens + len(emitted)
        self.rounds = .94*self.rounds + 1.
        if not p.evidence:
            return
        error = 0.
        for j, (proposed, target) in enumerate(zip(p.ids[:p.remaining-1], emitted)):
            error += (proposed == target) - probability(p, j, self.offset)
            if proposed != target:
                break
        self.offset = .99*self.offset + .1*error


def check_forecasts(path):
    """Rebuild the per-reply state from observable target picks, including the bonus."""
    state = Forecast()
    for step, p in enumerate(path):
        if not step or p.remaining == 1:
            if p.evidence:
                raise ValueError("unexpected initial or terminal forecast")
        elif not p.evidence or not math.isclose(p.evidence[0], state.offset, abs_tol=1e-10):
            raise ValueError("missing scores or incorrect feedback")
        elif state.choose(p) != p.selected:
            raise ValueError("incorrect verification depth")
        state.observe(p, p.emitted)


def advances(path, tokens):
    """Number of matching drafts, leaving one output for the target pick."""
    if len(path) != len(tokens):
        raise ValueError("one observation required at every cursor")
    result = []
    for i, p in enumerate(path):
        if p.remaining != len(tokens) - i or p.emitted != (tokens[i],):
            raise ValueError("missing cursor or changed target")
        matches = 0
        for x, y in zip(p.ids, tokens[i:min(i+3, len(tokens)-1)]):
            if x != y:
                break
            matches += 1
        result.append(matches)
    return result


def continuation(matches, cost, choices=None):
    """Minimum path time when choices are absent, or the time for fixed actions at every cursor."""
    if len(cost) != 4 or not all(math.isfinite(t) and t > 0 for t in cost):
        raise ValueError("need four positive graph costs")
    n = len(matches)
    if choices is not None and len(choices) != n:
        raise ValueError("incomplete policy")
    values, policy = [0.] * (n + 1), [0] * n
    for i in range(n-1, -1, -1):
        m = matches[i]
        if not 0 <= m <= min(3, n-i-1):
            raise ValueError("invalid matching prefix")
        depths = range(4) if choices is None else [choices[i]]
        if any(not 0 <= d <= 3 for d in depths):
            raise ValueError("invalid depth")
        values[i], policy[i] = min((cost[d] + values[i+1+min(m, d)], d) for d in depths)
    return values, policy


def graph_costs(root):
    """Estimate per-width time on the independent, fully speculative paired trace."""
    from spec_paths import paired_sweep
    samples = [[] for _ in range(4)]
    for arm in paired_sweep(root):
        for group in arm:
            for (_, path), ranks in group:
                for i, (shape, _, _) in enumerate(path):
                    ns = mean((r[i+1][1][0] if i+1 < len(path) else r[i][1][-1]) - r[i][1][0]
                              for r in ranks)
                    samples[shape[1]-1].append(ns / 1e6)
    return [median(x) for x in samples], [len(x) for x in samples]


def inspect(data, cost):
    counts = Counter()
    for case, ordinary, full, tokens in data:
        matches = advances(full, tokens)
        counts["all_positions"] += len(tokens)
        action = [ordinary[0].rows - 1] + [q.selected for q in full[1:]]
        for p in ordinary:
            i = len(tokens) - p.remaining
            q = full[i]
            counts["ordinary"] += 1
            counts["same_proposals"] += p.ids == q.ids
            scores_match = (p.gaps == q.gaps and p.confidence == q.confidence
                            and p.evidence[1:] == q.evidence[1:])
            counts["same_scores"] += scores_match
            if p.evidence:
                if p.ids != q.ids or not scores_match:
                    raise ValueError("changed proposals or distribution on a shared cursor")
                # The forced path saw a different sequence of bonuses.
                # Its offset and therefore its depth can differ. Both
                # histories have already been replayed independently.
                action[i] = p.selected
            counts["skipped_matches"] += max(0, matches[i] - (p.rows-1))
            counts["rejected_rows"] += p.rows - len(p.emitted)
            counts["same_policy"] += p.selected == q.selected
            counts["same_advance"] += (min(len(p.emitted), p.remaining)
                                        == 1 + min(matches[i], p.rows - 1))
        current, _ = continuation(matches, cost, action)
        best, policy = continuation(matches, cost)
        baseline = sum(cost[p.rows-1] for p in ordinary)
        counts["matched_path"] += all(p.rows - 1 == action[len(tokens) - p.remaining]
                                      and min(len(p.emitted), p.remaining)
                                      == 1 + min(matches[len(tokens) - p.remaining], p.rows-1)
                                      for p in ordinary)
        counts["recorded_width_ms"] += baseline
        counts["simulated_ms"] += current[0]
        counts["oracle_ms"] += best[0]
        if case[2] > 128:
            print(case, "recorded widths, simulated, oracle (ms)",
                  *(round(x, 2) for x in (baseline, current[0], best[0])))
            print("Offset  Depth  Match  Best  Excess continuation ms")
            for p in ordinary:
                i = len(tokens) - p.remaining
                regret = cost[p.rows-1] + best[i+min(len(p.emitted), p.remaining)] - best[i]
                if regret > cost[0] / 2:
                    print(f"{i:6} {p.rows-1:6} {matches[i]:6} {policy[i]:5} {regret:9.3f}")
    return counts


def analyze(args):
    data = load(args.root, args.nvfp4)
    if args.nvfp4:
        if args.calibration:
            raise ValueError("NVFP4 replay uses the policy's measured costs")
        print("NVFP4 policy costs (ms)", NVFP4_COSTS)
        for label, group in (("calibration", data[:40]), ("comparison", data[40:])):
            counts = inspect(group, NVFP4_COSTS)
            if (counts["matched_path"] != len(group) or
                    any(counts[k] != counts["ordinary"]
                        for k in ("same_proposals", "same_scores", "same_advance"))):
                raise ValueError("failed to reproduce the ordinary verification path")
            print(label)
            print("Conditional events and Brier scores (previous, new)", *prediction_errors(group))
            for k, v in counts.items():
                print(k, v)
        return
    if not args.calibration:
        raise ValueError("provide the calibration trace")
    costs, sizes = graph_costs(args.calibration)
    print("Graph medians (ms)", costs, "observations", sizes)
    for k, v in inspect(data, costs).items():
        print(k, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    measure = sub.add_parser("run")
    measure.add_argument("host")
    measure.add_argument("port", type=int)
    measure.add_argument("output", type=Path)
    measure.add_argument("--nvfp4", action="store_true")
    measure.set_defaults(func=run)
    check = sub.add_parser("analyze")
    check.add_argument("root", type=Path)
    check.add_argument("calibration", nargs="?", type=Path, help="independent ordinary hy41_spec_pair trace")
    check.add_argument("--nvfp4", action="store_true")
    check.set_defaults(func=analyze)
    args = parser.parse_args()
    args.func(args)
