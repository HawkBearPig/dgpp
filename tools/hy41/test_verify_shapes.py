import unittest

from verify_shapes import parse


LOG = """rank 0: graph variant 1 shape: 100 nodes, 125 edges: kernel 100
rank 0: graph variant 2 shape: 100 nodes, 125 edges: kernel 100
rank 0: serving row-batched graph IDs 1/2 captured for 4 slots and 0 verify rows shared by request
rank 0: graph variant 3 shape: 110 nodes, 140 edges: kernel 110
rank 0: serving row-batched graph IDs 3 captured for 8 slots and 16 verify rows shared by request
rank 0: per-request verify depth summary — batched replays per total of verify rows: 4-slot batch [], 8-slot batch [16:7]
"""


class VerifyShapesTest(unittest.TestCase):
    def test_unused_shape_and_shared_draft_rows(self):
        graphs, counts = parse(LOG, 0)
        self.assertEqual(graphs, {(4, 0): 100, (8, 16): 110})
        self.assertEqual(counts, {(4, 0): 0, (8, 16): 7})

    def test_incomplete_or_inconsistent_session(self):
        for old, new in (("IDs 1/2", "IDs 1/4"), ("16:7", "15:7"),
                         ("16:7", "16:7 16:6"), ("4-slot batch [], ", ""),
                         ("graph variant 2 shape: 100 nodes, 125 edges: kernel 100",
                          "graph variant 2 shape: 99 nodes, 124 edges: kernel 99")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse(LOG.replace(old, new), 0)
        with self.assertRaises(ValueError):
            parse(LOG, 1)
        with self.assertRaises(ValueError):
            parse(LOG.split("per-request")[0], 0)
