import unittest

import torch
from projection_codec import compress, decode_planes, quant


class ProjectionCodecTest(unittest.TestCase):
    def test_roundtrip(self):
        x = torch.randn(7, 256, dtype=torch.bfloat16)
        x[0].zero_()
        for b in (6, 7, 8):
            for rot in (True, False):
                p, s = compress(x, b, rot)
                self.assertEqual(p.nbytes + s.nbytes, 14 * (b * 16 + 2))
                self.assertTrue(torch.equal(quant(x, b, rot), decode_planes(p, s, rot)))
