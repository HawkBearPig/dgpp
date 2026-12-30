"""Matched proxy for published window shapes. No publisher reply tokens are distributed."""

import hashlib
import json
import random
from pathlib import Path

import torch
from batch_layout import clean_panel
from stream import run
from transformers import AutoTokenizer

ROOT = Path("audit/xytest")


def panels():
    import duckdb

    wiki = Path("audit/wiki.parquet")
    lines = duckdb.sql("select text from read_parquet('audit/wiki.parquet')").fetchall()
    tok = AutoTokenizer.from_pretrained("bf16", local_files_only=True)
    text = tok.encode("\n\n".join(x[0] for x in lines), add_special_tokens=False)
    rows = [("wiki", torch.tensor(text[i : i + 512])) for i in range(0, 80 * 512, 512)]
    assert all(len(x) == 512 for _, x in rows)
    dev, labels = clean_panel("dev")
    rng = random.Random(54)
    pool = []
    for (k, t), label in zip(dev, labels, strict=True):
        # Disjoint 1024-token windows ending in 512 consecutive assistant targets.
        valid = (label <= 3).int().cumsum(0)
        starts = (valid[1023:] - valid[511:-512] == 512).nonzero().flatten().tolist()
        while starts:
            a = rng.choice(starts)
            pool.append((k, t[a : a + 1024].clone()))
            assert (label[a + 512 : a + 1024] <= 3).all()
            starts = [b for b in starts if abs(b - a) >= 1024]
    rows += rng.sample(pool, 43)
    manifest = {
        "wiki_sha256": hashlib.sha256(wiki.read_bytes()).hexdigest(),
        "rows": [
            (k, len(t), hashlib.sha256(t.numpy().tobytes()).hexdigest())
            for k, t in rows
        ],
    }
    (ROOT / "reverse.json").write_text(json.dumps(manifest, indent=2))
    torch.save(rows, ROOT / "reverse.pt")
    print("rows", len(rows), "pool", len(pool), flush=True)
    return rows


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(panels(), ROOT / "teacher", resident=True)
