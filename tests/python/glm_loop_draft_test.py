"""Checks for the offline proposal study. Run in the tools environment."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

try:
    import torch
    import safetensors
except ImportError:
    torch = None
else:
    from glm_loop_draft import block_fp8, conv, depth_study, select
    from glm_loop_head import shortlist


@unittest.skipIf(torch is None, "requires torch and safetensors")
class DraftStudyTest(unittest.TestCase):
    def test_shortlist(self):
        # Late punctuation and digits must survive an exhausted merge budget.
        words = ["a" * i for i in range(1, 521)] + ["127", "```", "ĠÃĹ"]
        tok = {"model": {"type": "BPE", "vocab": dict(zip(words, range(len(words)))),
                         "merges": [[t[:1], t[1:]] for t in words[1:]]},
               "added_tokens": [{"id": 1000}], "decoder": {"type": "ByteLevel"}}
        rows = shortlist(tok, 512).tolist()
        self.assertEqual(len(rows), 512)
        self.assertEqual(rows, sorted(set(rows)))
        self.assertTrue({0, 520, 521, 522, 1000}.issubset(rows))

    def test_conv_boundary(self):
        x = torch.arange(6).view(2, 3, 1).float()
        taps = torch.ones(2, 3, 2, 1)
        self.assertEqual(conv(x, taps).flatten().tolist(), [0, 1, 3, 3, 7, 9])

    def test_selector_walk(self):
        weights = {"candidate_selector.hidden_projection.weight": torch.ones(1, 1),
                   "candidate_selector.predecessor_codebook": torch.tensor([[1.], [-1.]]),
                   "candidate_selector.successor_codebook": torch.tensor([[0.], [1.]])}
        ids = torch.tensor([0, 1]).expand(1, 7, 2)
        choice = select(torch.zeros_like(ids), ids, torch.ones(1, 7, 1), torch.tensor([0]), weights)
        self.assertEqual(choice.tolist(), [[1, 0, 1, 0, 1, 0, 1]])
        tokens, mass = select(torch.zeros_like(ids), ids, torch.ones(1, 7, 1),
                              torch.tensor([0]), weights, confidence=True)
        self.assertTrue(torch.equal(choice, tokens))
        torch.testing.assert_close(mass, torch.ones(1, 7).sigmoid())

    def test_graph_choice_and_prefix(self):
        mass = torch.tensor([[1.] * 7, [.5] * 7, [1., 1., .8, .25, 1., 1., 1.]])
        matched = torch.ones(3, 7, dtype=torch.bool)
        matched[0, 2] = False  # matching suffix after a rejection earns nothing
        depth, committed = depth_study(mass, matched, .5)
        self.assertEqual(depth.tolist(), [7, 1, 3])
        self.assertEqual(committed.tolist(), [3, 2, 4])

    def test_block_scale(self):
        x = torch.zeros(128, 256)
        x[0, 0] = 3
        self.assertTrue(torch.equal(block_fp8(x), x))


if __name__ == "__main__":
    unittest.main()
