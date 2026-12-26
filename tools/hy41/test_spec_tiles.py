"""Guard the live graph, the pressure control and the interpretation of block clocks."""

import unittest

from spec_interval import GATE, OWN, PARTS, TILES, schedule
from spec_tiles import BLOCKS, THREADS, clock_values, clocks, resources


def records(mode, audit):
    lines = []
    for g in range(4):
        lines.extend((f"SPEC_SHAPE 0 {g} 1 {g+1}", f"SPEC_EARLY_DOWN 0 {g} 41",
                      f"INTERVAL_TILES 0 {g} {mode} 0"))
        for a in range(0 if audit else 1, 4):
            blocks = (1, *BLOCKS)
            threads = (256 if a & 1 and mode < 2 else 512, *THREADS)
            for k in range(6):
                shared, limit = 0, 3
                if mode == 2 and k == 2:
                    shared = (0, 49152, 32768, 49152)[a]
                    limit = 2 if a & 1 else 3
                lines.append(f"TILE_RESOURCE 0 {g} {a} {k} {blocks[k]} {threads[k]} "
                             f"150 {shared} 0 {limit}")
    return lines


class TileTest(unittest.TestCase):
    def test_live_coverage(self):
        for mode, names in enumerate((TILES, OWN, GATE, PARTS)):
            for audit in (True, False):
                lines = records(mode, audit)
                self.assertEqual(schedule([lines]), names)
                self.assertEqual(resources(lines, 0, audit, False)[1], names)
                for bad in (lines[1:], lines[:-1], lines + lines[:2], lines + ["TILE_CLOCK 0"],
                            [s.replace(" 41", " 0") for s in lines]):
                    with self.assertRaises(ValueError):
                        resources(bad, 0, audit, False)
        for bad in ("0 0 0 1", "0 0 4 0", "0 1 0 0"):
            lines = records(0, False)
            lines[2] = f"INTERVAL_TILES {bad}"
            with self.assertRaises(ValueError):
                schedule([lines])

    def test_only_padding_may_change(self):
        for src, dst in (("49152 0 2", "49152 0 3"), ("32768 0 3", "32768 4 3"),
                         ("150 49152", "151 49152"), ("1 512", "1 256")):
            lines = [s.replace(src, dst) for s in records(2, True)]
            with self.assertRaises(ValueError):
                resources(lines, 0, True, False)

    def test_delivery_and_activity(self):
        ticks = [1000+100*i for i in range(480)]
        early = [20200, 20350, 20450, 20500, 10]
        late = [20500, 20550, 20560, 20600, 0]
        # Relative entry/delivery of gather 101 are 20300 and 20400.
        values = clock_values(ticks, 1, early * 20 + late * 30)
        self.assertEqual(values[:3], (20, 20, 0))
        self.assertEqual(values[5:], (-0.1, 0.3))
        for bad in (early[:-1], [20200, 20350, 20360, 20500, 0],
                    [20200, 20350, 20450, 20500, 51]):
            with self.assertRaises(ValueError):
                clock_values(ticks, 1, bad * 50)
        # Gate does not consume the low gather. Two cohorts on opposite
        # sides of the exchange must not be counted as overlapping it.
        self.assertEqual(clock_values(ticks, 2, early * 64 +
                                      [20800, 20801, 20802, 20803, 0] * 64)[2], 0)
        with self.assertRaises(ValueError):
            clocks([[]], [{0: ((0, 2, 62, 65), ticks)}])
