"""Verify deterministic answer keys and format grading."""

import unittest

from live_tasks import check, tasks


class LiveTaskTest(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(len({k: v for k, _, v in tasks()}), 12)
        expected = {
            "arithmetic": 37 * 24 - 19,
            "time": "15:25",
            "stock-a": 28 - 4,
            "stock-b": 11 - 4,
            "trace": sum(i * i for i in range(1, 8) if i % 3),
            "double": list(range(2, 111, 2)),
            "countdown": list(reversed(range(1, 66))),
            "sequence": [i for i in range(110) if i % 2],
        }
        for name, value in expected.items():
            self.assertTrue(check(name, str(value)))
        self.assertFalse(check("stock-a", "28"))
        self.assertFalse(check("trace", "91"))
        self.assertFalse(check("arithmetic", "888 - 19 = **869**"))
        self.assertTrue(check("filter", "```json\n[4,8,12,2]\n```"))
        self.assertFalse(check("double", "[1,1,2,2,3,3]"))


if __name__ == "__main__":
    unittest.main()
