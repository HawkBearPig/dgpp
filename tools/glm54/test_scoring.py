"""Offline checks for matched forward batches and role selection."""

import hashlib
import unittest

import torch
from batch_layout import check_observation, select_panel, validate_batch
from segments import masks, role_masks
from thinking_coverage import assistant_calls


class ScoringTest(unittest.TestCase):
    def test_tool_syntax(self):
        ids = [
            154826,
            154843,
            154828,
            154841,
            321,
            154842,
            154843,
            154829,
            154843,
            154828,
            154841,
            154842,
            154843,
        ]
        self.assertEqual(list(assistant_calls(ids)), ["thinking", "empty"])

    def test_layout(self):
        ids = torch.arange(6)
        rows = [("a", ids[:2]), ("b", ids[2:])]
        validate_batch({"ids": ids, "lengths": torch.tensor([2, 4])}, rows)
        for saved in [
            {"ids": ids},
            {"ids": ids, "lengths": torch.tensor([3, 3])},
            {"ids": ids.flip(0), "lengths": torch.tensor([2, 4])},
        ]:
            with self.assertRaises(ValueError):
                validate_batch(saved, rows)

    def test_observation_diagnostic(self):
        for kl in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                check_observation({"all": {"tokens": 1, "kl": [kl]}})
        check_observation({"all": {"tokens": 1, "kl": [4.03]}})
        with self.assertRaises(ValueError):
            check_observation({"all": {"tokens": 0, "kl": [0.0]}})

    def test_membership(self):
        ids = torch.tensor([154829, 123, 154828, 456])
        data = {"dev": [("a", ids)], "labels": {"dev": [masks(ids)]}}
        rich = {"dev": data["dev"], "labels": {"dev": [role_masks(ids)]}}
        manifest = {
            "dev": {
                "indices": [0],
                "sha256": [
                    hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
                ],
            }
        }
        _rows, labels = select_panel(data, rich, manifest, "dev")
        self.assertEqual(labels[0].tolist(), [8, 7, 8, 1])
        ids[1] = 42
        with self.assertRaises(ValueError):
            select_panel(data, rich, manifest, "dev")

    def test_roles(self):
        ids = torch.tensor(
            [
                1,
                154826,
                2,
                154827,
                3,
                154829,
                4,
                5,
                154828,
                154841,
                6,
                154842,
                7,
                154843,
                8,
                154844,
                154820,
                9,
            ]
        )
        rich = role_masks(ids)
        self.assertEqual(
            rich.tolist(), [4, 8, 5, 8, 6, 8, 7, 7, 8, 2, 2, 2, 1, 3, 3, 3, 8, 4]
        )
        self.assertTrue(torch.equal(masks(ids), rich.masked_fill(rich > 3, 0)))


if __name__ == "__main__":
    unittest.main()
