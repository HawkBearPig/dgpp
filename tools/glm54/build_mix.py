"""Fixed-budget calibration split. Keep the archived evaluation windows unchanged."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from preflight import audit
from thinking_coverage import assistant_calls, modes

ROOT = Path("mix7")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def shingles(t):
    raw = t.int().numpy().tobytes()
    return {hash(raw[i : i + 192]) for i in range(0, len(raw) - 191, 4)}


def main():
    torch.set_num_threads(1)
    rng = random.Random(54)
    old = Path("audit/native-v2.pt")
    manifest = json.loads(Path("audit/common-v2.json").read_text())
    assert sha(old) == manifest["calibration_sha256"]
    d = torch.load(old, weights_only=True)
    panels = torch.load("panels.pt", weights_only=True)
    excluded = set()
    for s in ["dev", "test"]:
        for i in manifest[s]["indices"]:
            excluded.update(shingles(panels[s][i][1]))
    for sample in torch.load("audit/matched.pt", weights_only=True):
        ids = sample["ids"]
        excluded.update(shingles(ids[ids.tolist().index(154827) :]))
    rows = []
    sources = {}
    report = {}
    subset = []
    for src, pct in [("ergo", 70), ("agent", 15), ("swe", 10), ("terminal", 5)]:
        if src == "ergo":
            pool = [
                (i, "random" if i in d["random_short"] else "native", t)
                for i, t in enumerate(d["short"] + d["long"])
            ]
        else:
            f = ROOT / (src + ".pt")
            sources[src] = sha(f)
            pool = torch.load(f, weights_only=True)
        rng.shuffle(pool)
        used = 0
        lost = 0
        second = 0
        count = 0
        for i, key, t in pool:
            if used + len(t) > 5559474 * pct // 100:
                continue
            if src != "ergo" and not excluded.isdisjoint(shingles(t)):
                lost += 1
                continue
            if second + len(t) <= 820000 * pct // 100:
                subset.append(len(rows))
                second += len(t)
            rows.append((src, i, key, t))
            used += len(t)
            count += 1
        report[src] = {
            "tokens": used,
            "rows": count,
            "excluded": lost,
            "second": second,
        }
        print(src, report[src], flush=True)
    assert all(
        v["tokens"] >= 5559474 * p / 100 - 10000
        and v["second"] >= 820000 * p / 100 - 10000
        for v, p in zip(report.values(), [70, 15, 10, 5], strict=True)
    )
    selected = [t for _, _, key, t in rows if key != "random"]
    info = audit(selected)
    assert not info["assistant_wrong_prefix"] and not info["observation_wrong_prefix"]
    calls = Counter()
    for t in selected:
        ids = t.tolist()
        calls.update(m for z, m in zip(ids, modes(ids), strict=True) if z == 154843)
    metadata = {
        "native": sha(old),
        "pools": sources,
        "sources": report,
        "audit": info,
        "calls": dict(calls),
    }
    print(metadata, flush=True)
    torch.save({"rows": rows, "subset": subset, "metadata": metadata}, ROOT / "cal.pt")
    # Preserve the archived input digest. The in-band "calls" field includes
    # syntax examples in tool schemas. Use the role-filtered count for comparisons.
    metadata["assistant_calls"] = dict(
        Counter(m for t in selected for m in assistant_calls(t.tolist()))
    )
    metadata["digest"] = sha(ROOT / "cal.pt")
    (ROOT / "inventory.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
