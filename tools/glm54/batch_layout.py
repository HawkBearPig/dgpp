"""Reject comparisons against references generated in a different forward batch."""

import hashlib
import json
import math
from pathlib import Path

import torch


def validate_batch(saved, rows):
    lengths = torch.tensor([len(t) for _, t in rows])
    if "lengths" not in saved or not torch.equal(saved["lengths"].cpu(), lengths):
        raise ValueError(
            "Unknown or mismatched batch layout. Recompute the entire reference."
        )
    if not torch.equal(saved["ids"].cpu(), torch.cat([t.cpu() for _, t in rows])):
        raise ValueError("Batch token IDs or order differ.")


def select_panel(archive, roles, manifest, split):
    selected = manifest[split]
    rows, labels = [], []
    if not selected["indices"] or len(set(selected["indices"])) != len(
        selected["indices"]
    ):
        raise ValueError("Empty or duplicate panel indices")
    for i, checksum in zip(selected["indices"], selected["sha256"], strict=True):
        kind, ids = archive[split][i]
        other, tokens = roles[split][i]
        label = roles["labels"][split][i]
        if (
            kind != other
            or not torch.equal(ids, tokens)
            or hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
            != checksum
        ):
            raise ValueError(f"Panel membership mismatch at {split} {i}")
        if (
            label.min() < 1
            or label.max() > 8
            or not torch.equal(
                archive["labels"][split][i], label.masked_fill(label > 3, 0)
            )
        ):
            raise ValueError(f"Role mismatch at {split} {i}")
        rows.append((kind, ids))
        labels.append(label)
    return rows, labels


def clean_panel(split):
    manifest = json.loads(Path("audit/common-v2.json").read_text())
    with Path("audit/native-v2.pt").open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != manifest["calibration_sha256"]
        ):
            raise ValueError("Calibration changed. Recheck overlap.")
    return select_panel(
        torch.load("panels.pt", weights_only=True),
        torch.load("audit/roles.pt", weights_only=True),
        manifest,
        split,
    )


def check_observation(report):
    stats = report["all"]
    kl = stats["kl"][0]
    if stats["tokens"] <= 0 or not math.isfinite(kl):
        raise ValueError(f"Invalid observation diagnostic ({kl} nats)")
