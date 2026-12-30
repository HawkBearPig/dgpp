"""Fixed diagnostic set. Score checkable outputs separately from natural continuations."""

import json


def tasks():
    tests = [
        ("arithmetic", "What is 37 times 24 minus 19? Return only the integer.", 869),
        (
            "logic",
            "Eva is taller than Nia. Nia is taller than Uma. Who is shortest? Reply with only the name.",
            "Uma",
        ),
        (
            "time",
            "A train leaves at 13:48 and takes 97 minutes. Give the arrival time in 24-hour HH:MM format only.",
            "15:25",
        ),
        (
            "filter",
            "Return a JSON array containing just the even numbers from [13, 4, 17, 8, 12, 5, 2] in their original order.",
            [4, 8, 12, 2],
        ),
        (
            "stock-a",
            "The inventory lookup returned apples=15, pears=28, plums=3. We ship 4 pears. How many pears remain? Reply only with a number.",
            24,
        ),
        (
            "stock-b",
            "The inventory lookup returned apples=15, pears=11, plums=3. We ship 4 pears. How many pears remain? Reply only with a number.",
            7,
        ),
        (
            "sorting",
            "Sort the strings lime, plum, fig, apple by increasing length, breaking ties alphabetically. Output only a JSON array.",
            ["fig", "lime", "plum", "apple"],
        ),
        (
            "trace",
            "What does this Python code print? Give only the number.\ns = 0\nfor i in range(1, 8):\n    if i % 3:\n        s += i * i\nprint(s)",
            95,
        ),
        (
            "squares",
            "Return a single JSON array of the squares of the integers from 1 to 50 in ascending order. Include all 50 values, with no explanation.",
            [n * n for n in range(1, 51)],
        ),
        (
            "countdown",
            "Return a single JSON array of all integers from 65 down to 1 inclusive, in descending order. No explanation.",
            list(range(65, 0, -1)),
        ),
        (
            "double",
            "Give a single JSON array of twice each integer from 1 to 55 inclusive, in order. No explanation.",
            list(range(2, 111, 2)),
        ),
        (
            "sequence",
            "Give a single JSON array of all odd integers from 1 to 109 inclusive, smallest first. No explanation.",
            list(range(1, 110, 2)),
        ),
    ]
    return tests


def check(name, text):
    expected = {k: v for k, _, v in tasks()}[name]
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value.split("\n", 1)[-1][:-3].strip()
    if isinstance(expected, str):
        return value.strip('."') == expected
    try:
        return json.loads(value) == expected
    except ValueError:
        return False
