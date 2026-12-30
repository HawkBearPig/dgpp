"""Audit existing GLM development summaries without re-running the model."""

import json
from collections import Counter, defaultdict

import torch
from batch_layout import clean_panel


def modes(ids):
    # Classify within the actual forward context. An earlier cropped-out
    # thought cannot establish that the pack conditioned on it.
    state = "unknown"
    for i, t in enumerate(ids):
        if t in (154820, 154826, 154827, 154828, 154829):
            state = "unknown"
        elif t == 154841:
            state = (
                "empty"
                if ids[i + 1 : i + 2] == [154842]
                else "thinking"
                if i + 1 < len(ids)
                else "unknown"
            )
        yield state


def assistant_calls(ids):
    active = False
    for token, mode in zip(ids, modes(ids), strict=True):
        if token in (154820, 154826, 154827, 154828, 154829):
            active = token == 154828
        elif active and token == 154843:
            yield mode


def main():
    rows, labels = clean_panel("dev")
    matched = torch.load("audit/matched.pt", weights_only=True)
    stats = defaultdict(dict)

    def collect(key, i, ids, mask):
        c = Counter(
            m
            for j, (m, v) in enumerate(
                zip(modes(ids.tolist()), mask.tolist(), strict=True)
            )
            if j and v
        )
        if c:
            stats[key][i] = dict(c)

    for i, s in enumerate(matched):
        collect("intact-answer", i, s["ids"], s["assistant"])
    for i, ((kind, ids), l) in enumerate(zip(rows, labels, strict=True), len(matched)):
        collect("calls", i, ids, l == 3)
        collect("assistant", i, ids, l <= 3)
        if kind == "swe":
            collect("swe", i, ids, l <= 3)
    d = torch.load("audit/native-v2.pt", weights_only=True)
    calibration = {}
    for k in ("short", "long"):
        c = Counter()
        for i, row in enumerate(d[k]):
            if k == "short" and i in d["random_short"]:
                continue
            ids = row.tolist()
            c.update(assistant_calls(ids))
        calibration[k] = dict(c)
    print(json.dumps({"targets": stats, "native_call_openers": calibration}))


if __name__ == "__main__":
    main()
