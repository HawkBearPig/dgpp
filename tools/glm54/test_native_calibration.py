"""Offline regression checks for GLM tool turns and incomplete source edges."""

import unittest
from collections import Counter

import torch
from native_calibration import parse
from preflight import audit


class CalibrationTest(unittest.TestCase):
    def test_multitool(self):
        text = (
            "System<ctrl0>test<ctrl100>\nUser<ctrl0>run"
            "<ctrl100>\nAssistant<ctrl0><ctrl1>plan<ctrl2>"
            '<ctrl3>{"name":"read","arguments":{"line":2}}<ctrl4>'
            '<ctrl3>{"name":"read","arguments":{"line":3}}<ctrl4>'
            "<ctrl100>\nCodeExecutor<ctrl0>abc<ctrl100>\nCodeExecutor<ctrl0>def<ctrl100>"
        )
        messages, _, tail = parse(text, Counter())
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "tool", "tool"],
        )
        self.assertEqual(messages[2]["reasoning_content"], "plan")
        self.assertEqual(
            [c["function"]["arguments"]["line"] for c in messages[2]["tool_calls"]],
            [2, 3],
        )
        self.assertEqual([m["content"] for m in messages[-2:]], ["abc", "def"])
        self.assertEqual(tail, "")

    def test_partial_response(self):
        _, _, tail = parse(
            "System<ctrl0>x<ctrl100>\nCodeExecutor<ctrl0>partial", Counter()
        )
        self.assertEqual(tail, "</tool_response>")

    def test_partial_reasoning(self):
        _, _, tail = parse(
            "System<ctrl0>x<ctrl100>\nAssistant<ctrl0><ctrl1>partial", Counter()
        )
        self.assertEqual(tail, "</think>")

    def test_partial_call(self):
        stats = Counter()
        messages, _, _ = parse(
            'System<ctrl0>x<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2><ctrl3>{"name":',
            stats,
        )
        self.assertNotIn("tool_calls", messages[-1])
        self.assertEqual(stats["partial_call_dropped"], 1)

    def test_invalid_interior_call(self):
        with self.assertRaises(ValueError):
            parse(
                "System<ctrl0>x<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2><ctrl3>bad<ctrl100>",
                Counter(),
            )

    def test_bad_prefix(self):
        for tok, errors in ((154845, 0), (42, 1)):
            result = audit([torch.tensor([154829, tok, 17, 154846, 154828, 154841])])
            self.assertEqual(result["observation_wrong_prefix"], errors)
            self.assertEqual(result["assistant_wrong_prefix"], 0)


if __name__ == "__main__":
    unittest.main()
