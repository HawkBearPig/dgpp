import unittest

from spec_occupancy import resources


class OccupancyTest(unittest.TestCase):
    def test_reserved_bytes_and_capacity_match(self):
        graphs = {5: (1, 3, [])}
        rows = [f"SPEC_RESIDENCE 2 5 3 {i} 48 96 64 {tail}" for i, tail in enumerate(
            ("157 128 0 6", "157 128 24448 4", "157 128 49024 2", "168 49152 0 2"))]
        self.assertEqual(resources(rows, 2, graphs)[0][-1], 6)
        for bad in (rows[1:], rows + rows, rows[:2] + [rows[2].replace("49024", "48024")] + rows[3:],
                    rows[:-1] + [rows[3][:-1] + "3"]):
            with self.assertRaises(ValueError):
                resources(bad, 2, graphs)


if __name__ == "__main__":
    unittest.main()
