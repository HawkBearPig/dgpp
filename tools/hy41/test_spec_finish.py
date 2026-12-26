import unittest

from spec_finish import distribution, render


class FinishTest(unittest.TestCase):
    def test_last_block_and_signed_start(self):
        blocks = [{(0, arm, j): [0]*7 + [int(j == arm*24), 1]
                   for arm in range(4) for j in range(96)}]
        self.assertEqual(distribution(blocks, 1), [0., 100., 0., 0.])
        means = [(-10, 4, 7, 5, 2, 8), (1, 4, 0, 5, 2, 12),
                 (-7, 5, 4, 2, 2, 6), (2, 7, 0, 2, 2, 13)]
        page = render([("Hybrid", means, blocks)])
        self.assertIn("2.00 µs earlier", page)
        self.assertIn("1.00 µs later", page)
        self.assertIn("-10.00", page)
        means[0] = (-10, 4, 7, 5, 2, 9)
        with self.assertRaises(ValueError):
            render([("Hybrid", means, blocks)])
