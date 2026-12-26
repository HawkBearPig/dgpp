"""Synthetic producer placements and balanced gather/reader interactions."""

import unittest

from spec_report import parse as parse_graph
from spec_wave import ARMS, WINDOWS, Placement, effects, paired, parse, placements, use_bins, check_use, segment_controls, Plan
from test_spec_report import layout, step


def flatten(items):
    return " ".join(str(v) for pair in items for v in pair)


def records(rank=0, offset=0, arm=2):
    groups = [(0, 16), (1, 32), (1, 48), (2, 64)] + [(239, 80)]*(WINDOWS-4)
    windows = [(1, 9), (11, 20), (19, 30), (51, 55)] + [(4771, 4780)]*(WINDOWS-4)
    pairs = [(a+offset, b+offset) for a, b in windows]
    lines = [f"SPEC_WAVE {rank} 1 1 137 382 176 {sum(size for _, size in groups)} 1",
             f"WAVE_PLAN {rank} 1 {flatten(groups)}",
             f"WAVE_STEP {rank} 0 {arm} {flatten(pairs)}"]
    graphs = {1: (1, 1, layout(1, 1))}
    steps = {0: ((1, arm, 62, 63), [offset+i*10 for i in range(480)])}
    return lines, graphs, steps


class WaveTest(unittest.TestCase):
    def test_validate_first_use(self):
        lines, graphs, steps = records()
        plans, samples = parse(lines, 0, graphs, steps)
        with self.assertRaises(ValueError):
            use_bins([lines], plans)
        tag = "WAVE_USE 0 1" + " 0"*WINDOWS
        uses = use_bins([[tag]], plans)
        with self.assertRaises(ValueError):
            check_use(plans, [steps], [samples], uses)
        for bad in ([tag, tag], [tag + " 0"], [tag.replace(" 0 1", " 1 1")]):
            with self.assertRaises(ValueError):
                use_bins([bad], plans)

    def test_scalar_graph_with_wave_marker(self):
        lines, _, _ = records()
        header = "SPEC_SHAPE 0 1 1 1 " + " ".join(map(str, layout(1, 1)))
        graphs, steps = parse_graph([header, lines[0], step(end=63, arm=3)], 0)
        self.assertEqual((graphs[1][:2], steps[0][0][:2]), ((1, 1), (1, 3)))

    def test_segment_residency(self):
        from spec_report import intervals

        _, graphs, _ = records()
        labels = intervals(*graphs[1])
        ready = [0]+[(i+1)//2 for i, name in enumerate(labels) if name == "LatentSum"]
        self.assertEqual(len(ready), 42)
        ready += [239]*(WINDOWS-len(ready))
        plan = Plan(1, 1, 16*WINDOWS, tuple((v, 16) for v in ready))
        ticks = [i*10 for i in range(480)]
        marks = tuple((max(0, 2*v-1)*10+1, max(0, 2*v-1)*10+2) for v in ready)
        rank = {a: ((1, a, 62, 63), ticks) for a in (1, 2, 3)}
        samples = [{2: marks, 3: marks}]
        idle = "WAVE_IDLE 0 1 1 " + flatten(marks)
        log = ["WAVE_SEGMENTS 0 1 42", idle]
        result = segment_controls([log], graphs, {1: plan}, [rank], samples)
        self.assertEqual(result, {1: .00041, 2: .00041, 3: 0})
        for bad in ([idle], log[:1], log+[idle], ["WAVE_SEGMENTS 0 1 41", idle]):
            with self.assertRaises(ValueError):
                segment_controls([bad], graphs, {1: plan}, [rank], samples)

    def test_marker_coverage(self):
        lines, graphs, steps = records()
        plans, samples = parse(lines, 0, graphs, steps)
        self.assertEqual(plans[1].lead, 1)
        self.assertEqual(len(samples[0]), 176)
        a, b, c = lines
        for bad in (lines[:-1], lines[1:], lines + lines, [a, c], [a, b, c, c],
                    [a.replace("382", "300"), b, c], [a.replace("137", "136"), b, c],
                    [a, b.replace("0 16 ", "0 32 "), c],
                    [a, b.replace("1 32 ", "2 32 "), c],
                    [a, b.replace("239 80", "240 80"), c],
                    [a, b.rsplit(" ", 1)[0], c], [a, b, c.rsplit(" ", 1)[0]],
                    [a, b, c.replace("0 2 1 9", "0 3 1 9")]):
            with self.assertRaises(ValueError):
                parse(bad, 0, graphs, steps)
        with self.assertRaises(ValueError):
            parse(lines, 1, graphs, steps)
        lines, graphs, steps = records(arm=1)
        with self.assertRaises(ValueError):
            parse(lines, 0, graphs, steps)
        _, samples = parse(lines[:-1], 0, graphs, steps)
        self.assertFalse(samples)

    def test_local_envelope_order(self):
        lines, graphs, steps = records()
        for source, replacement in (("11 20", "9 20"), ("11 20", "11 11"),
                                    ("19 30", "10 30"), ("19 30", "18 19"),
                                    ("4771 4780", "4771 4791")):
            with self.assertRaises(ValueError):
                parse([*lines[:-1], lines[-1].replace(source, replacement)], 0, graphs, steps)

    def test_trigger_boundaries_overlap_and_last_exchange(self):
        ranks, samples = [], []
        for r in range(4):
            lines, graphs, steps = records(r, 10**17*r, 2+r%2)
            plans, timed = parse(lines, r, graphs, steps)
            ranks.append(steps)
            samples.append(timed)
        counts, totals, stages = placements(plans, graphs, ranks, samples)
        self.assertEqual(counts, {2: 2, 3: 2})
        for arm in (2, 3):
            v = totals[arm]
            self.assertEqual((v.groups, v.triggered, v.entry), (352, 350, 32))
            self.assertEqual((v.next_count, v.next_volume), (6, 2*(32+48+64)))
            self.assertEqual(v.volume, 2*plans[1].size)
            self.assertEqual(v.by_done, 2*(32+172*80))
            self.assertEqual(v.by_next, 2*(32+48))
            self.assertEqual((v.late_count, v.late, v.max_late), (2, 128, 1))
            self.assertEqual(stages[arm, "First"].delay, 2*(1+9))
            self.assertEqual(stages[arm, "AttnSum"].late, 128)
        # A group starting exactly on the next entry and finishing later
        # overlaps that interval. It is neither late nor finished by entry.
        v = Placement()
        v.add([0, 10, 20, 30, 40], 1, 16, 30, 32)
        self.assertEqual((v.by_done, v.by_next, v.late), (0, 0, 0))

    def test_interaction_sign_and_pairing(self):
        costs = (20, 18, 19, 14)
        self.assertEqual(effects(costs), (1, 4, 2, 5, 6, 3))
        self.assertEqual(effects((20, 18, 19, 18))[-1], -1)
        values = {b: costs[ARMS[b]] + (b-2)//4*100 for b in range(2, 18)}
        self.assertEqual(paired(values), [(x,)*4 for x in effects(costs)])
        self.assertEqual(paired({b: v for b, v in values.items() if b >= 14})[-1], (3,))
        for bad in ({}, {1: 1}, {2: 1}, {**values, 18: 1}):
            with self.assertRaises(ValueError):
                paired(bad)


if __name__ == "__main__":
    unittest.main()
